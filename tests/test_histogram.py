"""Tests for the C++/nanobind histogram packer (pack_histogram).

Pins exact worst-fit-decreasing semantics against a pure-Python per-item
reference (including verifying that the Phase-2 new-bin fast path produces
bit-for-bit identical templates to per-item WFD), quality parity with
pack_worst_fit, sorted output key order, and input validation.
"""

import heapq
import random
import types
from collections import Counter

import pytest

from takumi.packing import pack_histogram, pack_worst_fit


def reference_per_item_wfd(counts, max_seq_len):
    """Pure-Python per-item worst-fit-decreasing matching C++ max-heap ties.

    Min-heap over (-remaining, -bin_idx) matches C++ std::push_heap over
    (remaining, bin_idx): largest remaining first, ties broken toward the
    larger bin_idx. Because Phase 2 in pack_histogram is an exact algebraic
    shortcut for per-item WFD, this reference must match pack_histogram
    bit for bit (identical {template: count} dict, not just bin sums).
    """
    heap = []  # (-remaining, -bin_idx)
    bin_compositions = []
    for length in sorted(counts, reverse=True):
        for _ in range(counts[length]):
            if heap and -heap[0][0] >= length:
                neg_rem, neg_idx = heapq.heappop(heap)
                bin_idx = -neg_idx
                bin_compositions[bin_idx].append(length)
                heapq.heappush(heap, (-(-neg_rem - length), -bin_idx))
            else:
                bin_idx = len(bin_compositions)
                bin_compositions.append([length])
                heapq.heappush(heap, (-(max_seq_len - length), -bin_idx))

    grouped = Counter(tuple(c) for c in bin_compositions)
    return dict(sorted(grouped.items()))


def total_items(templates):
    return sum(len(t) * c for t, c in templates.items())


def length_demand(templates):
    demand = Counter()
    for template, count in templates.items():
        for length in template:
            demand[length] += count
    return demand


def test_worked_examples():
    assert pack_histogram({7: 1, 6: 1, 5: 1, 4: 1, 3: 1, 2: 1}, max_length=10) == {
        (5, 4): 1,
        (6, 3): 1,
        (7, 2): 1,
    }
    assert pack_histogram({3: 4}, max_length=8) == {(3, 3): 2}
    # Spreading in Phase 1 packs {13: 2, 5: 2, 3: 4} into 2 full bins of 24
    # (draining one bin at a time would need 3 bins).
    assert pack_histogram({13: 2, 5: 2, 3: 4}, max_length=24) == {
        (13, 5, 3, 3): 2
    }


def test_single_length_fills_new_bins_in_phase_2():
    # 10 items of length 2 into capacity 8 -> 4 per bin -> two full + one of two.
    assert pack_histogram({2: 10}, max_length=8) == {
        (2, 2): 1,
        (2, 2, 2, 2): 2,
    }


def test_no_bin_exceeds_capacity_and_covers_demand():
    counts = {5: 3, 4: 5, 3: 2, 1: 7}
    cap = 8
    result = pack_histogram(counts, cap)
    for template in result:
        assert sum(template) <= cap
    assert length_demand(result) == Counter(counts)
    assert total_items(result) == sum(counts.values())


def test_empty_input():
    assert pack_histogram({}, max_length=10) == {}


def test_output_keys_are_sorted_and_deterministic():
    counts = {7: 4, 5: 6, 3: 9, 2: 11}
    result = pack_histogram(counts, 16)
    assert result == pack_histogram(counts, 16)
    assert list(result) == sorted(result)


def test_raises_on_invalid_inputs():
    with pytest.raises(ValueError, match="exceeds max_length 8"):
        pack_histogram({12: 1}, max_length=8)
    with pytest.raises(ValueError, match="must be at least 1"):
        pack_histogram({0: 1}, max_length=8)
    with pytest.raises(ValueError, match="must be >= 1"):
        pack_histogram({4: 0}, max_length=8)
    with pytest.raises(ValueError, match="must be >= 1"):
        pack_histogram({4: -2}, max_length=8)
    with pytest.raises(ValueError, match="max_length must be >= 1"):
        pack_histogram({}, max_length=0)


def test_error_does_not_depend_on_dict_order():
    # Lengths are validated longest first, not in hash-map order, so an input
    # with several bad entries reports the same error however it was built.
    for bad in ({12: 1, 0: 1}, {0: 1, 12: 1}):
        with pytest.raises(ValueError, match="Length 12 exceeds max_length 8"):
            pack_histogram(bad, max_length=8)
    for bad in ({9: 1, 4: 0}, {4: 0, 9: 1}):
        with pytest.raises(ValueError, match="Length 9 exceeds max_length 8"):
            pack_histogram(bad, max_length=8)
    for bad in ({6: 0, 2: -1}, {2: -1, 6: 0}):
        with pytest.raises(ValueError, match="Count for length 6 must be >= 1, got 0"):
            pack_histogram(bad, max_length=8)


@pytest.mark.parametrize("max_length", [10.5, 2**63])
def test_non_int_max_length_raises_type_error(max_length):
    with pytest.raises(TypeError):
        pack_histogram({1: 1}, max_length=max_length)


def test_accepts_any_mapping():
    expected = {(5, 5): 1}
    assert pack_histogram(Counter({5: 2}), 10) == expected
    assert pack_histogram(types.MappingProxyType({5: 2}), 10) == expected


@pytest.mark.parametrize("counts", [[5, 2], {5.0: 2}, {5: 2.5}, {5: 2**63}])
def test_other_bad_types_still_raise_type_error(counts):
    with pytest.raises(TypeError):
        pack_histogram(counts, max_length=10)


def test_matches_per_item_wfd_reference_bit_for_bit_randomized():
    # Verifies Phase-1 per-item WFD + Phase-2 new-bin fast path matches pure
    # per-item WFD exactly (identical templates, counts, and key order).
    rng = random.Random(0)
    for _ in range(300):
        cap = rng.randint(4, 40)
        counts = {
            length: rng.randint(1, 25)
            for length in rng.sample(range(1, cap + 1), rng.randint(1, cap))
        }
        got = pack_histogram(counts, cap)
        ref = reference_per_item_wfd(counts, cap)

        assert got == ref
        assert list(got) == list(ref)
        assert all(sum(t) <= cap for t in got)
        assert length_demand(got) == Counter(counts)


def test_matches_pack_worst_fit_randomized():
    # On concrete sequence lists, pack_histogram must produce the exact same
    # multiset of bin compositions as pack_worst_fit(tolerance=1, seed=None).
    rng = random.Random(1)
    for _ in range(200):
        cap = rng.randint(4, 40)
        lengths = [rng.randint(1, cap) for _ in range(rng.randint(1, 80))]
        counts = dict(Counter(lengths))

        hist = pack_histogram(counts, cap)
        concrete = pack_worst_fit(lengths, cap)
        concrete_templates = Counter(
            tuple(lengths[i] for i in bin_) for bin_ in concrete
        )
        assert hist == dict(concrete_templates)
