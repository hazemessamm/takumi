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

from typing import Iterator, List, Mapping, Sequence, Tuple

import numpy as np

BinLayout = Tuple[int, ...]


def stream_packed_bins(
    templates: Mapping[BinLayout, int],
    index_pools: Mapping[int, Sequence[int]],
    seed: int | None = None,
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
        ValueError: When called, before any bin is produced: if any template
            count is negative, if templates and index pools disagree on how
            many sequences of each length exist, or if a dataset index
            appears more than once across the pools.

    Example:
        >>> bins = stream_packed_bins(
        ...     templates={(6, 4): 1, (5, 5): 1},
        ...     index_pools={6: [0], 4: [1], 5: [2, 3]},
        ...     seed=0,
        ... )
        >>> list(bins)
        [[2, 3], [0, 1]]
    """
    # Checked here rather than in the generator, whose body would only run
    # on the first next(): a bad blueprint fails at the call.
    _check_blueprint(templates, index_pools)
    return _stream_bins(templates, index_pools, seed, interleave)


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
        ValueError: If any template count is negative, a length's demand and
            pool size differ, or a dataset index appears more than once.

    Example:
        >>> _check_blueprint({(5, 5): 1, (4,): 2}, {5: [0, 1], 4: [2, 3]})
        >>> _check_blueprint({(5,): 1}, {5: [0, 1]})
        Traceback (most recent call last):
        ...
        ValueError: index pool for length 5 has 1 leftover index: templates use 1 index of that length, the pool has 2; templates and index pools disagree on how many sequences exist
    """
    demand: dict[int, int] = {}
    for layout, count in templates.items():
        if count < 0:
            raise ValueError(
                f"template count for {layout} must be >= 0, got {count}"
            )
        if count == 0:
            continue
        for length in layout:
            demand[length] = demand.get(length, 0) + count

    for length in sorted(demand):
        needed = demand[length]
        available = len(index_pools.get(length, ()))
        if available < needed:
            raise ValueError(
                f"index pool for length {length} ran dry: templates use "
                f"{needed} {_index_noun(needed)} of that length, the pool has "
                f"{available}; templates and index pools disagree on how many "
                f"sequences exist"
            )
    for length in sorted(index_pools):
        needed = demand.get(length, 0)
        available = len(index_pools[length])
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
    pooled = [np.asarray(pool) for pool in index_pools.values() if len(pool)]
    if pooled:
        flat = np.sort(np.concatenate(pooled))
        repeats = flat[1:][flat[1:] == flat[:-1]]
        if repeats.size:
            index = repeats[0]
            lengths = sorted(
                length
                for length, pool in index_pools.items()
                if len(pool) and np.any(np.asarray(pool) == index)
            )
            raise ValueError(
                f"dataset index {index} appears "
                f"{int(np.sum(flat == index))} times across the index pools "
                f"(in the pools for lengths {lengths}); each sequence must "
                f"appear exactly once"
            )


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
    seed: int | None,
    interleave: bool,
) -> Iterator[List[int]]:
    """Yield one epoch's bins for a blueprint `_check_blueprint` accepted.

    Args:
        templates (Mapping[tuple[int, ...], int]): Bin layout to bin count.
        index_pools (Mapping[int, Sequence[int]]): Length to the dataset
            indices with that length.
        seed (int | None): Seed for the draw and emission order.
        interleave (bool): Shuffle individual bins instead of layouts.

    Yields:
        list[int]: Each bin as a list of dataset indices.

    Example:
        >>> list(_stream_bins({(5, 5): 1}, {5: [0, 1]}, seed=0, interleave=False))
        [[0, 1]]
    """
    rng = np.random.default_rng(seed)

    # One exhaustible, pre-shuffled stream of indices per length. Consuming it
    # with ``next()`` keeps the "already used" bookkeeping implicit inside the
    # iterator instead of in a parallel table of offsets. Pools are shuffled
    # in length order, each from its sorted indices, so the draws depend only
    # on the pools' contents: dict order varies between C++ standard
    # libraries, and a caller may list indices in any order.
    draw: dict[int, Iterator] = {
        length: iter(rng.permutation(np.sort(np.asarray(index_pools[length]))))
        for length in sorted(index_pools)
    }

    # _check_blueprint matched every pool's size to its demand, so no stream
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
