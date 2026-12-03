"""Type stubs for the compiled takumi.packing._core extension.

Keep this in sync with the nanobind bindings in src/packing/packing.cpp.
The compiled module has no inline signatures Python tooling can read, so this
stub is what gives editors and mypy autocomplete/type-checking.

Parameter *names* matter here as much as types: nanobind exposes them as
keyword arguments, so a stub that renames one type-checks clean and then
fails at runtime.

The docstrings below mirror the ``R"doc"`` strings in packing.cpp (what
``help()`` shows at runtime); change both together.

The three packers raise ``ValueError`` (from C++ ``std::invalid_argument``)
on inputs they cannot pack: a ``max_length`` or ``tolerance`` below 1, any
length below 1 or greater than ``max_length``, or any histogram count below 1.
"""

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

def pack_first_fit(
    lengths: Sequence[int],
    max_length: int,
    tolerance: int = ...,
    seed: Optional[int] = ...,
) -> List[List[int]]:
    """First-Fit-Decreasing bin packing.

    Sorts sequences longest first, then places each into the first (oldest) open
    bin that still has room, opening a fresh bin when none fits.

    Args:
        lengths (Sequence[int], length N): Sequence lengths, each from 1 to
            ``max_length``.
        max_length (int): Bin capacity in tokens.
        tolerance (int): Bucket width for the longest-first sort, ``>= 1``;
            lengths in the same bucket count as ties.
        seed (int | None): Shuffles ties reproducibly on every platform;
            any integer in ``[0, 2**64)``, like NumPy's. ``None`` breaks ties
            by original index.

    Returns:
        list[list[int]]: Bins, each a list of indices into ``lengths``.

    Raises:
        ValueError: if ``tolerance`` is below 1, or any length is below 1 or
            exceeds ``max_length``.

    Example:
        >>> pack_first_fit([7, 6, 5, 4, 3, 2], max_length=10)
        [[0, 4], [1, 3], [2, 5]]
        >>> a = pack_first_fit([7, 6, 5, 4, 3, 2], 10, tolerance=2, seed=42)
        >>> a == pack_first_fit([7, 6, 5, 4, 3, 2], 10, tolerance=2, seed=42)
        True
    """
    ...


def pack_worst_fit(
    lengths: Sequence[int],
    max_length: int,
    tolerance: int = ...,
    seed: Optional[int] = ...,
) -> List[List[int]]:
    """Heap-based Worst-Fit-Decreasing bin packing.

    Sorts sequences longest first, then places each into the *loosest* open bin
    that still has room — the bin with the most remaining capacity — rather than
    the first one that fits. A max-heap keyed on remaining capacity makes that
    choice O(log n) per sequence.

    Args:
        lengths (Sequence[int], length N): Sequence lengths, each from 1 to
            ``max_length``.
        max_length (int): Bin capacity in tokens.
        tolerance (int): Bucket width for the longest-first sort, ``>= 1``;
            lengths in the same bucket count as ties.
        seed (int | None): Shuffles ties reproducibly on every platform;
            any integer in ``[0, 2**64)``, like NumPy's. ``None`` breaks ties
            by original index.

    Returns:
        list[list[int]]: Bins, each a list of indices into ``lengths``.

    Raises:
        ValueError: if ``tolerance`` is below 1, or any length is below 1 or
            exceeds ``max_length``.

    Example:
        >>> pack_worst_fit([7, 6, 5, 4, 3, 2], max_length=10)
        [[0, 5], [1, 4], [2, 3]]
    """
    ...


def group_by_size(
    lengths: Sequence[int],
    max_length: Optional[int] = ...,
) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    """Compute a histogram of sequence lengths and a mapping from lengths to indices.

    Args:
        lengths (Sequence[int], length N): Sequence lengths.
        max_length (int | None): If given, lengths above it are clipped to it.

    Returns:
        tuple[dict[int, int], dict[int, list[int]]]: ``(counts,
        length_to_indices)``: how many sequences have each length, and their
        indices in ascending order. Both dicts list lengths in ascending order
        on every platform.

    Example:
        >>> counts, pools = group_by_size([3, 5, 3, 9], max_length=8)
        >>> counts  # 9 was clipped to 8
        {3: 2, 5: 1, 8: 1}
        >>> pools
        {3: [0, 2], 5: [1], 8: [3]}
    """
    ...


def pack_histogram(
    counts: Mapping[int, int],
    max_length: int,
) -> Dict[Tuple[int, ...], int]:
    """Pack a histogram of sequence lengths into bins.

    Worst-fit-decreasing over lengths rather than individual sequences, so the
    result is a reusable blueprint of bin layouts. The layouts are exactly the
    ones ``pack_worst_fit`` (``tolerance=1``, no seed) gives for the same
    lengths listed once per sequence; which index fills which slot is left to
    ``stream_packed_bins``.

    Cost grows with the number of bins, as for per-item worst fit, not with
    the number of distinct lengths: every bin is tracked, and a length that
    fits an existing bin is placed there one sequence at a time. Only opening
    new bins is batched, which makes it several times faster than
    ``pack_worst_fit`` on the same data. Counts from ``group_by_size`` are
    bounded by the dataset size; a direct call with very large counts
    allocates one entry per bin.

    Args:
        counts (Mapping[int, int]): Length to how many sequences have it; each
            length from 1 to ``max_length`` and each count ``>= 1``.
        max_length (int): Bin capacity in tokens, ``>= 1``.

    Returns:
        dict[tuple[int, ...], int]: Bin layout (the lengths sharing a bin,
        longest first) to how many bins use it, in sorted key order.

    Raises:
        TypeError: if ``counts`` is not a mapping, or ``max_length``, a length,
            or a count is not an integer that fits in 64 bits. Bools are not
            refused: nanobind converts them like the ints ``0`` and ``1``.
        ValueError: if ``max_length`` is below 1, any length is below 1 or
            exceeds ``max_length``, or any count is below 1. Lengths are
            checked longest first, so the same input reports the same error
            on every platform whatever order its dict was built in.

    Example:
        >>> pack_histogram({7: 1, 6: 1, 5: 1, 4: 1, 3: 1, 2: 1}, max_length=10)
        {(5, 4): 1, (6, 3): 1, (7, 2): 1}
    """
    ...
