"""Lazily materialize the concrete bins of a histogram packing, one at a time.

``stream_packed_bins`` takes a histogram blueprint — the ``{layout: count}``
templates and per-length index pools produced by the histogram packers — and
yields its bins for a single epoch, drawing dataset indices from the pools
without replacement so every sequence appears exactly once. All randomness
flows through numpy's ``default_rng(seed)``, and the inputs are read in sorted
order rather than dict order, so a given seed reproduces the same epoch on
every platform — the reason this stays in Python rather than the C++ core:
``std::shuffle`` and the ``std::`` distributions are not portably
reproducible. NumPy freezes
its bit generators but not the output of ``Generator`` methods across
releases (NEP 19); tests/test_stream.py pins a golden epoch so CI notices if
an upgrade ever changes it.

Most callers reach this through ``PackingPlan.iter_bins``, which carries the
two mappings around as one object; this module works on the raw data and knows
nothing about the plan type.

This is an independent re-implementation; it deliberately shares no naming or
structure with any reference packer's epoch materializer.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

BinLayout = Tuple[int, ...]


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    """Build the epoch's random generator, rejecting a bad seed right away.

    `np.random.default_rng` takes ``True`` as the seed ``1``; a bool seed is
    almost always a mistake, such as passing a shuffle flag, so it is
    refused here. Other bad seeds fail inside ``default_rng`` itself.

    Args:
        seed (int | None): A non-negative seed, or None for fresh entropy.

    Returns:
        np.random.Generator: The generator for one epoch's draws.

    Raises:
        TypeError: If ``seed`` is a bool or not an integer.
        ValueError: If ``seed`` is negative.

    Example:
        >>> type(_make_rng(0)).__name__
        'Generator'
        >>> _make_rng(True)
        Traceback (most recent call last):
        ...
        TypeError: seed must be an int or None, got bool
    """
    if isinstance(seed, bool):
        raise TypeError("seed must be an int or None, got bool")
    return np.random.default_rng(seed)


def stream_packed_bins(
    templates: Mapping[BinLayout, int],
    index_pools: Mapping[int, Sequence[int]],
    seed: Optional[int] = None,
    interleave: bool = False,
) -> Iterator[List[int]]:
    """Yield one concrete bin at a time for a single epoch of a blueprint.

    Args:
        templates (Mapping[tuple[int, ...], int]): Bin layouts to emit,
            mapped to how many bins use each; a layout is a tuple of the
            sequence lengths sharing a bin.
        index_pools (Mapping[int, Sequence[int]]): For each length, the
            dataset indices that have it.
        seed (int | None): Seed for both the per-length draw order and the
            layout emission order. The same seed reproduces the same epoch
            exactly, whatever order the two mappings list their entries in.
        interleave (bool): When ``False`` (default) every bin of one layout is emitted
            back-to-back in a seed-shuffled layout order — cheap, only
            ``O(distinct layouts)`` of state. When ``True`` the individual bins
            are shuffled together so consecutive bins tend to differ in shape,
            at the cost of ``O(total bins)`` of state.

    Returns:
        Iterator[list[int]]: Each bin as a list of dataset indices, produced
        lazily as the iterator is consumed.

    Raises:
        TypeError: When called, if ``seed`` is a bool or not an integer.
        ValueError: When called, before any bin is produced: if ``seed`` is
            negative, if any template count is not a positive integer (a
            layout no bin uses cannot come from packing a dataset), if a
            layout is empty or contains a non-positive length, if
            templates and index pools disagree on how many sequences of each
            length exist, if any pool is empty or not a 1D sequence of
            non-negative integers, or if a dataset index appears more than
            once across the pools.

    Example:
        >>> bins = stream_packed_bins(
        ...     templates={(6, 4): 1, (5, 5): 1},
        ...     index_pools={6: [0], 4: [1], 5: [2, 3]},
        ...     seed=0,
        ... )
        >>> list(bins)
        [[2, 3], [0, 1]]
    """
    # Validated and snapshotted here rather than in the generator, whose body
    # would only run on the first next(): a bad blueprint fails at the call,
    # and later edits to the caller's dicts cannot corrupt an active stream.
    clean_templates, sorted_pools = _prepare_blueprint(templates, index_pools)
    rng = _make_rng(seed)
    return _stream_bins(
        clean_templates, sorted_pools, rng, interleave, _already_sorted=True
    )


def _validate_pool(length: int, pool: Sequence[int]) -> np.ndarray:
    """Check one length's pool, a list of Python ints, and return it as int64.

    Bools are refused rather than read as ``0`` or ``1``, and floats rather
    than truncated.

    Args:
        length (int): The pool's sequence length, for messages.
        pool (Sequence[int]): The dataset indices with that length.

    Returns:
        np.ndarray of int64, shape (N,): The indices, in a new array.

    Raises:
        ValueError: If ``pool`` is a string, is not 1D or is ragged, holds
            anything but integers that fit in int64 (bools included), or
            holds a negative index.

    Example:
        >>> _validate_pool(5, [3, 1, 2]).tolist()
        [3, 1, 2]
        >>> _validate_pool(5, [1.5])
        Traceback (most recent call last):
        ...
        ValueError: index pool for length 5 must contain integers, got float64
    """
    if isinstance(pool, (str, bytes)):
        raise ValueError(
            f"index pool for length {length} must be a list of integers, "
            f"got {type(pool).__name__}"
        )
    try:
        arr = np.asarray(pool)
    except ValueError as exc:  # a ragged nested list
        raise ValueError(
            f"index pool for length {length} must be a 1D list of integers"
        ) from exc

    if arr.ndim != 1:
        raise ValueError(
            f"index pool for length {length} must be 1D, got {arr.ndim}D"
        )
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)

    # NumPy turns [0, True] into the ints [0, 1], so look for bools in the
    # list itself. bool cannot be subclassed, so an exact-type scan finds
    # every one, at C speed.
    if arr.dtype.kind == "b" or bool in map(type, pool):
        raise ValueError(
            f"index pool for length {length} must contain integers, got bool"
        )
    # Python ints become a signed integer dtype; floats, strings, None and
    # ints too large for int64 become something else.
    if arr.dtype.kind != "i":
        raise ValueError(
            f"index pool for length {length} must contain integers, "
            f"got {arr.dtype}"
        )
    if arr.min() < 0:
        bad = int(arr[arr < 0][0])
        raise ValueError(
            f"dataset index {bad} in pool for length {length} must be >= 0"
        )
    return arr.astype(np.int64, copy=False)


def _prepare_blueprint(
    templates: Mapping[BinLayout, int],
    index_pools: Mapping[int, Sequence[int]],
) -> Tuple[Dict[BinLayout, int], Dict[int, np.ndarray]]:
    """Validate a blueprint and snapshot it for one epoch.

    Runs every check `stream_packed_bins` documents: counts are positive
    integers; layouts are non-empty and hold positive integer lengths;
    pools are non-empty 1D arrays of non-negative integers;
    each length's demand equals its pool's size; and no dataset index
    appears twice. The returned copies do not share state with the
    caller's mappings, so editing those later cannot change an epoch that
    is in progress.

    Args:
        templates (Mapping[tuple[int, ...], int]): Bin layout to bin count.
        index_pools (Mapping[int, Sequence[int]]): Length to the dataset
            indices with that length.

    Returns:
        tuple[dict[tuple[int, ...], int], dict[int, np.ndarray]]: The
        templates as plain ints, equal layouts merged; and each pool as a
        sorted array.

    Raises:
        ValueError: For any of the problems listed above.

    Example:
        >>> templates, pools = _prepare_blueprint({(5, 5): 1}, {5: [3, 1]})
        >>> templates, pools[5].tolist()
        ({(5, 5): 1}, [1, 3])
    """
    clean_templates: Dict[BinLayout, int] = {}
    demand: Dict[int, int] = {}
    for layout, count in templates.items():
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(
                f"template count for {layout} must be an integer, "
                f"got {type(count).__name__}"
            )
        count_int = int(count)
        # A plan partitions a dataset, so every listed layout fills at
        # least one bin; a zero count means the plan was built or edited
        # by hand and has drifted from any dataset.
        if count_int < 1:
            raise ValueError(
                f"template count for {layout} must be >= 1, got {count_int}"
            )
        if isinstance(layout, (str, bytes)) or not isinstance(layout, Sequence):
            raise ValueError(
                f"template layout must be a sequence of positive integers, "
                f"got {type(layout).__name__}"
            )
        clean_layout: List[int] = []
        for length in layout:
            if isinstance(length, bool) or not isinstance(length, int):
                raise ValueError(
                    f"template layout {layout} contains non-integer length "
                    f"{length!r}"
                )
            length_int = int(length)
            if length_int < 1:
                raise ValueError(
                    f"template layout {layout} contains length {length_int}, "
                    f"must be at least 1"
                )
            clean_layout.append(length_int)
        if not clean_layout:
            raise ValueError(
                "template layout must contain at least one sequence length"
            )
        layout_key = tuple(clean_layout)
        clean_templates[layout_key] = (
            clean_templates.get(layout_key, 0) + count_int
        )
        for length_int in layout_key:
            demand[length_int] = demand.get(length_int, 0) + count_int

    sorted_pools: Dict[int, np.ndarray] = {}
    for length, pool in index_pools.items():
        if isinstance(length, bool) or not isinstance(length, int):
            raise ValueError(
                f"index pool length key must be an integer, got {length!r}"
            )
        length_int = int(length)
        if length_int < 1:
            raise ValueError(
                f"index pool length key {length_int} must be at least 1"
            )
        arr = _validate_pool(length_int, pool)
        sorted_pools[length_int] = np.sort(arr) if arr.size else arr

    for length in sorted(demand):
        needed = demand[length]
        pool_arr = sorted_pools.get(length)
        available = 0 if pool_arr is None else int(pool_arr.size)
        if available < needed:
            raise ValueError(
                f"index pool for length {length} ran dry: templates use "
                f"{needed} {_index_noun(needed)} of that length, the pool has "
                f"{available}; templates and index pools disagree on how many "
                f"sequences exist"
            )
    for length in sorted(sorted_pools):
        needed = demand.get(length, 0)
        available = int(sorted_pools[length].size)
        # Every listed pool must hold at least one sequence, matching
        # templates' positive-count rule; omit unused lengths instead.
        if available == 0:
            raise ValueError(
                f"index pool for length {length} is empty; "
                f"every listed pool must contain at least one index"
            )
        if available > needed:
            leftover = available - needed
            raise ValueError(
                f"index pool for length {length} has {leftover} leftover "
                f"{_index_noun(leftover)}: templates use {needed} "
                f"{_index_noun(needed)} of that length, the pool has "
                f"{available}; templates and index pools disagree on how many "
                f"sequences exist"
            )

    # Matching counts still let one index fill two slots, so it would be
    # emitted twice per epoch. Sorting puts any repeat next to its twin.
    entries = sorted(sorted_pools.items())
    if entries:
        flat = np.sort(np.concatenate([arr for _, arr in entries]))
        repeats = flat[1:][flat[1:] == flat[:-1]]
        if repeats.size:
            index = int(repeats[0])
            # Only on the error path, so a linear scan per pool is fine.
            lengths = [length for length, arr in entries if index in arr]
            raise ValueError(
                f"dataset index {index} appears "
                f"{int(np.sum(flat == index))} times across the index pools "
                f"(in the pools for lengths {lengths}); each sequence must "
                f"appear exactly once"
            )

    return clean_templates, {length: arr for length, arr in entries}


def _check_blueprint(
    templates: Mapping[BinLayout, int],
    index_pools: Mapping[int, Sequence[int]],
) -> None:
    """Check that templates use every pooled index exactly once.

    Each length's demand is the number of times it appears across all bins;
    it must equal the size of that length's pool. Too few indices would run
    a pool dry partway through an epoch, and too many would silently leave
    sequences out of it. No dataset index may appear twice, in one pool or
    across two, or the epoch would emit that sequence twice.

    Args:
        templates (Mapping[tuple[int, ...], int]): Bin layout to bin count.
        index_pools (Mapping[int, Sequence[int]]): Length to the dataset
            indices with that length.

    Raises:
        ValueError: If any template count is not a positive integer, a
            layout is empty or has a length below 1, a length's demand
            and pool size differ, a pool is empty or not a 1D sequence of
            non-negative integers, or a dataset index appears more than once.

    Example:
        >>> _check_blueprint({(5, 5): 1, (4,): 2}, {5: [0, 1], 4: [2, 3]})
        >>> _check_blueprint({(5,): 1}, {5: [0, 1]})
        Traceback (most recent call last):
        ...
        ValueError: index pool for length 5 has 1 leftover index: templates use 1 index of that length, the pool has 2; templates and index pools disagree on how many sequences exist
    """
    _prepare_blueprint(templates, index_pools)


def _index_noun(count: int) -> str:
    """``"index"`` for a count of 1, ``"indices"`` otherwise.

    Args:
        count (int): How many indices the message mentions.

    Returns:
        str: The noun to follow ``count``.

    Example:
        >>> _index_noun(1), _index_noun(0), _index_noun(3)
        ('index', 'indices', 'indices')
    """
    return "index" if count == 1 else "indices"


def _stream_bins(
    templates: Mapping[BinLayout, int],
    index_pools: Mapping[int, Sequence[int]],
    seed: Union[Optional[int], np.random.Generator],
    interleave: bool,
    *,
    _already_sorted: bool = False,
) -> Iterator[List[int]]:
    """Yield one epoch's bins for a blueprint `_prepare_blueprint` returned.

    Args:
        templates (Mapping[tuple[int, ...], int]): Bin layout to bin count.
        index_pools (Mapping[int, Sequence[int]]): Length to the dataset
            indices with that length; each pool's size must match its
            demand, or a pool runs dry partway through.
        seed (int | None | np.random.Generator): The epoch's generator, or
            a seed to build one from with `_make_rng`.
        interleave (bool): Shuffle individual bins instead of layouts.
        _already_sorted (bool): The pools are already sorted arrays, as
            `_prepare_blueprint` returns them, so they are not sorted again.

    Yields:
        list[int]: Each bin as a list of dataset indices.

    Example:
        >>> list(_stream_bins({(5, 5): 1}, {5: [0, 1]}, seed=0, interleave=False))
        [[0, 1]]
    """
    rng = seed if isinstance(seed, np.random.Generator) else _make_rng(seed)

    # One exhaustible, pre-shuffled stream of indices per length. Consuming it
    # with ``next()`` keeps the "already used" bookkeeping implicit inside the
    # iterator instead of in a parallel table of offsets. Pools are shuffled
    # in length order, each from its sorted indices, so the draws depend only
    # on the pools' contents: dict order varies between C++ standard
    # libraries, and a caller may list indices in any order.
    draw: Dict[int, Iterator[Any]] = {
        length: iter(
            rng.permutation(
                index_pools[length]
                if _already_sorted
                else np.sort(np.asarray(index_pools[length]))
            )
        )
        for length in sorted(index_pools)
    }

    # _prepare_blueprint matched every pool's size to its demand, so no stream
    # can run dry here.
    for layout in _emission_order(templates, rng, interleave):
        yield [int(next(draw[length])) for length in layout]


def _emission_order(
    layouts: Mapping[BinLayout, int],
    rng: np.random.Generator,
    interleave: bool,
) -> Iterator[BinLayout]:
    """Yield the layout of each bin to emit, in the order it should appear.

    Grouped (``interleave=False``): shuffle the distinct layouts, then repeat
    each ``count`` times. Interleaved: expand to one entry per bin and shuffle
    the whole run. Both orderings are produced by ``rng.permutation`` over the
    layouts in sorted order, so the sequence is a pure function of the seed
    and the layouts' contents.

    Args:
        layouts (Mapping[tuple[int, ...], int]): Bin layout to bin count.
        rng (np.random.Generator): Source of the shuffle.
        interleave (bool): Shuffle individual bins instead of layouts.

    Yields:
        tuple[int, ...]: The layout of each bin, ``sum(layouts.values())``
        in total.

    Example:
        >>> import numpy as np
        >>> layouts = {(6, 4): 2, (5, 5): 1}
        >>> list(_emission_order(layouts, np.random.default_rng(0), interleave=False))
        [(5, 5), (6, 4), (6, 4)]
        >>> list(_emission_order(layouts, np.random.default_rng(0), interleave=True))
        [(6, 4), (5, 5), (6, 4)]
    """
    distinct = sorted(layouts)

    if interleave:
        expanded = [
            layout for layout in distinct for _ in range(layouts[layout])
        ]
        for i in rng.permutation(len(expanded)):
            yield expanded[i]
    else:
        for i in rng.permutation(len(distinct)):
            layout = distinct[i]
            for _ in range(layouts[layout]):
                yield layout
