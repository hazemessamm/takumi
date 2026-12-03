"""Packing algorithms behind one entry point: ``pack``.

One dataset can be packed two ways whose products are fundamentally different:

* the concrete packers (``first_fit`` / ``worst_fit``) assign every sequence to
  a bin up front, so the result is a plain ``list[list[int]]`` of dataset
  indices — there is nothing more to wrap;
* the histogram packer (``histogram``) produces a reusable *blueprint* —
  ``{layout: count}`` plus per-length index pools — that becomes concrete bins
  one epoch at a time, with a different index draw per seed. ``PackingPlan``
  bundles that blueprint with its ``max_length`` so the pieces travel together
  into streaming and reporting.

``pack(lengths, max_length, algorithm=...)`` dispatches by name through the
``_PACKERS`` registry. Adding an algorithm means adding one registry entry
(plus an ``@overload`` line if it introduces new keyword options); nothing
else in the package changes.
"""

from __future__ import annotations

from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    overload,
)

from takumi.packing._core import group_by_size
from takumi.packing._core import pack_first_fit
from takumi.packing._core import pack_histogram
from takumi.packing._core import pack_worst_fit
from takumi.packing.packing_report import PackingReport
from takumi.packing.packing_report import _validate_max_length
from takumi.packing.stream import _check_blueprint
from takumi.packing.stream import _make_rng
from takumi.packing.stream import _prepare_blueprint
from takumi.packing.stream import _stream_bins


BinLayout = Tuple[int, ...]
Bins = List[List[int]]


def _check_templates_fit(
    templates: Mapping[BinLayout, int], max_length: int
) -> None:
    """Check that every layout's token sum fits within ``max_length``.

    Run it after `_prepare_blueprint`, which has already checked that
    lengths are positive integers.

    Args:
        templates (Mapping[tuple[int, ...], int]): Bin layout to bin count.
        max_length (int): Bin capacity in tokens.

    Raises:
        ValueError: If a layout's token sum is above ``max_length``.

    Example:
        >>> _check_templates_fit({(6, 4): 1, (5,): 2}, 10)
        >>> _check_templates_fit({(6, 5): 1}, 10)
        Traceback (most recent call last):
        ...
        ValueError: template (6, 5) has token sum 11, exceeding max_length 10
    """
    for layout in templates:
        total = sum(layout)
        if total > max_length:
            raise ValueError(
                f"template {layout} has token sum {total}, "
                f"exceeding max_length {max_length}"
            )


class PackingPlan:
    """A reusable histogram-packing blueprint.

    ``templates`` maps each bin layout (a tuple of the sequence lengths sharing
    a bin) to how many bins use it; ``index_pools`` maps each length to the
    dataset indices that have it. The plan is epoch-agnostic: ``iter_bins``
    draws one epoch's concrete bins, and different seeds place different
    indices into the same layouts.

    Usually built by ``pack(..., algorithm="histogram")``.

    Args:
        templates (Mapping[tuple[int, ...], int]): Bin layout to bin count.
        index_pools (Mapping[int, Sequence[int]]): Length to the dataset
            indices with that length.
        max_length (int): Bin capacity in tokens, ``>= 1``.

    Raises:
        TypeError: If ``max_length`` is not an integer.
        ValueError: If ``max_length`` is below 1, any template count is
            not a positive integer, a layout is empty or contains a length
            below 1, any layout's token sum exceeds ``max_length``,
            templates and index pools disagree on how many sequences of each
            length exist, any pool is empty or not a 1D sequence of
            non-negative integers, or a dataset index appears more than once
            across the pools — so a bad plan fails when built rather than
            when an epoch starts.

    Example:
        >>> plan = PackingPlan(
        ...     templates={(6, 4): 1, (5, 5): 1},
        ...     index_pools={6: [0], 4: [1], 5: [2, 3]},
        ...     max_length=10,
        ... )
        >>> sorted(sorted(b) for b in plan.iter_bins(seed=0))
        [[0, 1], [2, 3]]
    """

    def __init__(
        self,
        templates: Mapping[BinLayout, int],
        index_pools: Mapping[int, Sequence[int]],
        max_length: int,
    ):
        max_len = _validate_max_length(max_length)
        # Validate before copying; iter_bins checks again each epoch, in case
        # either dict or max_length was edited after construction.
        _check_blueprint(templates, index_pools)
        _check_templates_fit(templates, max_len)

        self.templates: Dict[BinLayout, int] = {
            tuple(int(length) for length in layout): int(count)
            for layout, count in templates.items()
        }
        self.index_pools: Dict[int, Sequence[int]] = {
            int(length): (
                pool.copy()
                if hasattr(pool, "copy")
                else tuple(pool) if isinstance(pool, tuple) else list(pool)
            )
            for length, pool in index_pools.items()
        }
        self.max_length = max_len

    def iter_bins(
        self,
        seed: Optional[int] = None,
        interleave: bool = False,
    ) -> Iterator[List[int]]:
        """Stream one epoch's concrete bins; see ``stream_packed_bins``.

        Args:
            seed (int | None): Picks which indices fill the layouts and in
                what order bins come out; the same seed gives the same epoch.
            interleave (bool): Shuffle individual bins together instead of
                emitting each layout's bins back to back.

        Returns:
            Iterator[list[int]]: Each bin as a list of dataset indices; every
            index appears exactly once per epoch.

        Raises:
            TypeError: If ``seed`` is a bool or not an integer, or
                ``max_length`` was set to a non-integer after construction.
            ValueError: If ``seed`` is negative, or ``templates``,
                ``index_pools`` or ``max_length`` were edited after
                construction into a plan the constructor would reject.

        Example:
            >>> from takumi.packing import pack
            >>> plan = pack([7, 6, 5, 4, 3, 2], max_length=10, algorithm="histogram")
            >>> list(plan.iter_bins(seed=0))
            [[0, 5], [2, 3], [1, 4]]
            >>> list(plan.iter_bins(seed=1, interleave=True))
            [[2, 3], [1, 4], [0, 5]]

            Resuming mid-epoch: an epoch is a pure function of its seed, so
            skip the bins already consumed.

            >>> import itertools
            >>> list(itertools.islice(plan.iter_bins(seed=0), 1, None))
            [[2, 3], [1, 4]]
        """
        max_len = _validate_max_length(self.max_length)
        clean_templates, sorted_pools = _prepare_blueprint(
            self.templates, self.index_pools
        )
        _check_templates_fit(clean_templates, max_len)
        rng = _make_rng(seed)
        return _stream_bins(
            clean_templates,
            sorted_pools,
            rng,
            interleave,
            _already_sorted=True,
        )

    def report(self) -> PackingReport:
        """Packing-quality summary of the blueprint.

        Returns:
            PackingReport: Bin count, token efficiency, and fullness
            percentiles.

        Example:
            >>> from takumi.packing import pack
            >>> plan = pack([7, 6, 5, 4, 3, 2], max_length=10, algorithm="histogram")
            >>> report = plan.report()
            >>> report.n_bins, report.efficiency
            (3, 0.9)
        """
        return PackingReport.from_templates(self.templates, self.max_length)

    def __repr__(self) -> str:
        """Summarize layouts, bins per epoch, and capacity.

        Returns:
            str: For example ``PackingPlan(3 distinct layouts, 3 bins/epoch,
            max_length=10)``.

        Example:
            >>> from takumi.packing import pack
            >>> pack([7, 6, 5, 4, 3, 2], max_length=10, algorithm="histogram")
            PackingPlan(3 distinct layouts, 3 bins/epoch, max_length=10)
        """
        n_layouts = len(self.templates)
        n_bins = sum(self.templates.values())
        return (
            f"PackingPlan({n_layouts} distinct layouts, "
            f"{n_bins} bins/epoch, max_length={self.max_length})"
        )


def _group_for_histogram(
    lengths: Sequence[int], max_length: int
) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    """Validate ``max_length`` and group ``lengths`` for histogram packing."""
    max_len = _validate_max_length(max_length)
    counts, index_pools = group_by_size(lengths)
    if counts and max(counts) > max_len:
        first_idx = min(
            index_pools[length][0] for length in counts if length > max_len
        )
        raise ValueError(
            f"Length {lengths[first_idx]} at index {first_idx} "
            f"exceeds max_length {max_len}"
        )
    return counts, index_pools


def _histogram(lengths: Sequence[int], max_length: int) -> PackingPlan:
    """``pack``'s ``"histogram"`` algorithm: group by length, then pack.

    Args:
        lengths (Sequence[int], length N): Sequence lengths.
        max_length (int): Bin capacity in tokens.

    Returns:
        PackingPlan: Blueprint from `pack_histogram`.

    Example:
        >>> _histogram([7, 6, 5, 4, 3, 2], 10).templates
        {(5, 4): 1, (6, 3): 1, (7, 2): 1}
    """
    counts, index_pools = _group_for_histogram(lengths, max_length)
    return PackingPlan(pack_histogram(counts, max_length), index_pools, max_length)


_PACKERS: Dict[str, Tuple[Callable[..., Any], FrozenSet[str]]] = {
    "first_fit": (pack_first_fit, frozenset({"tolerance", "seed"})),
    "worst_fit": (pack_worst_fit, frozenset({"tolerance", "seed"})),
    "histogram": (_histogram, frozenset()),
}


@overload
def pack(
    lengths: Sequence[int],
    max_length: int,
    algorithm: Literal["first_fit", "worst_fit"] = ...,
    *,
    tolerance: int = ...,
    seed: Optional[int] = ...,
) -> Bins: ...


@overload
def pack(
    lengths: Sequence[int],
    max_length: int,
    algorithm: Literal["histogram"],
) -> PackingPlan: ...


def pack(
    lengths: Sequence[int],
    max_length: int,
    algorithm: str = "first_fit",
    **kwargs,
) -> Union[Bins, PackingPlan]:
    """Pack ``lengths`` into bins of capacity ``max_length`` using ``algorithm``.

    Args:
        lengths (Sequence[int], length N): Sequence lengths; bin entries are
            indices into this sequence. Each must be from 1 to ``max_length``.
        max_length (int): Bin capacity in tokens.
        algorithm (str): One of ``"first_fit"``, ``"worst_fit"`` (concrete),
            or ``"histogram"`` (blueprint).
        **kwargs: Forwarded to the packer. The concrete packers accept
            ``tolerance`` (int, ``>= 1``) and ``seed`` (int | None); the
            histogram packer takes none.

    Returns:
        list[list[int]] | PackingPlan: Bins of indices into ``lengths`` for
        the concrete algorithms, or a ``PackingPlan`` for ``"histogram"``.

    Raises:
        TypeError: if unexpected keyword arguments are passed for
            ``algorithm``, or arguments have invalid types. A bool ``seed``
            or ``tolerance`` is refused rather than read as ``0`` or ``1``.
        ValueError: if ``algorithm`` is not a registered packer name, or the
            packer rejects its inputs.

    Example:
        >>> lengths = [7, 6, 5, 4, 3, 2]
        >>> pack(lengths, max_length=10)
        [[0, 4], [1, 3], [2, 5]]
        >>> pack(lengths, max_length=10, algorithm="worst_fit")
        [[0, 5], [1, 4], [2, 3]]
        >>> pack(lengths, max_length=10, algorithm="histogram")
        PackingPlan(3 distinct layouts, 3 bins/epoch, max_length=10)
    """
    # nanobind converts a bool to an int, so the C++ packers would read
    # seed=True as seed 1. Lengths are not scanned for bools: that costs a
    # pass over every length, and passing bools as lengths is the caller's
    # mistake to avoid.
    if isinstance(kwargs.get("seed"), bool):
        raise TypeError("seed must be an int or None, got bool")
    if isinstance(kwargs.get("tolerance"), bool):
        raise TypeError("tolerance must be an int, got bool")

    try:
        packer, allowed_kwargs = _PACKERS[algorithm]
    except KeyError:
        raise ValueError(
            f"unknown packing algorithm {algorithm!r}; "
            f"expected one of {sorted(_PACKERS)}"
        ) from None

    unexpected = set(kwargs) - allowed_kwargs
    if unexpected:
        names = ", ".join(repr(k) for k in sorted(unexpected))
        if allowed_kwargs:
            hint = f"expected only {sorted(allowed_kwargs)}"
        else:
            hint = "this algorithm takes no keyword arguments"
        raise TypeError(
            f"pack(..., algorithm={algorithm!r}) got unexpected keyword "
            f"argument(s) {names}; {hint}"
        )

    max_len = _validate_max_length(max_length)
    return packer(lengths, max_len, **kwargs)
