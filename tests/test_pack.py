"""Tests for the ``pack`` entry point and the ``PackingPlan`` blueprint.

``pack`` dispatches by algorithm name: the concrete algorithms return plain
``list[list[int]]`` bins, the histogram algorithms return a ``PackingPlan``
whose ``iter_bins(seed=...)`` draws one epoch's bins. These tests pin the
dispatch contract and the plan's behavior; the streaming mechanics themselves
live in test_stream.py.
"""

import pytest

from takumi.packing import (
    PackingPlan,
    PackingReport,
    group_by_size,
    pack,
    pack_first_fit,
    pack_histogram,
    pack_worst_fit,
    stream_packed_bins,
)

LENGTHS = [7, 6, 5, 4, 3, 2]
CAP = 10


# --- dispatch ---------------------------------------------------------------

def test_default_algorithm_is_first_fit():
    assert pack(LENGTHS, CAP) == pack_first_fit(LENGTHS, CAP)


def test_dispatches_by_name():
    assert pack(LENGTHS, CAP, "first_fit") == pack_first_fit(LENGTHS, CAP)
    assert pack(LENGTHS, CAP, "worst_fit") == pack_worst_fit(LENGTHS, CAP)


def test_concrete_kwargs_pass_through():
    lengths = [5, 5, 5, 4, 4, 3, 2, 2, 1]
    got = pack(lengths, 10, "first_fit", tolerance=1, seed=42)
    assert got == pack_first_fit(lengths, 10, 1, 42)


def test_unknown_algorithm_raises():
    with pytest.raises(ValueError, match="unknown packing algorithm"):
        pack(LENGTHS, CAP, "frist_fit")


def test_pack_rejects_length_below_one_for_every_algorithm():
    for algorithm in ["first_fit", "worst_fit", "histogram"]:
        with pytest.raises(ValueError, match="must be at least 1"):
            pack([5, 0, 3], CAP, algorithm)


def test_pack_rejects_length_exceeding_max_length_for_every_algorithm():
    for algorithm in ["first_fit", "worst_fit", "histogram"]:
        with pytest.raises(ValueError, match=f"exceeds max_length {CAP}"):
            pack([5, CAP + 1, 3], CAP, algorithm)


@pytest.mark.parametrize("bad_cap", [0, -5])
def test_pack_rejects_non_positive_max_length_even_when_empty(bad_cap):
    for algorithm in ["first_fit", "worst_fit", "histogram"]:
        with pytest.raises(ValueError, match="max_length must be >= 1"):
            pack([], bad_cap, algorithm)


@pytest.mark.parametrize("bad_count", [0, -3])
def test_histogram_packer_rejects_non_positive_count(bad_count):
    with pytest.raises(ValueError, match="must be >= 1"):
        pack_histogram({5: bad_count}, CAP)


def test_group_by_size_validates_lengths_and_capacity():
    with pytest.raises(ValueError, match="must be at least 1"):
        group_by_size([5, 0, 3], CAP)
    with pytest.raises(ValueError, match="must be at least 1"):
        group_by_size([5, -2, 3])
    with pytest.raises(ValueError, match="max_length must be >= 1"):
        group_by_size([5], 0)


def test_packing_report_empty_and_non_positive_template_counts():
    empty_report = PackingReport.from_templates({}, CAP)
    assert empty_report.n_bins == 0
    assert empty_report.bin_fullness_p50 == 0.0
    assert empty_report.bin_fullness_p90 == 0.0
    assert empty_report.bin_fullness_p99 == 0.0
    for bad in (0, -1):
        with pytest.raises(ValueError, match="must be >= 1"):
            PackingReport.from_templates({(5,): bad}, CAP)


def test_histogram_returns_a_plan():
    assert isinstance(pack(LENGTHS, CAP, "histogram"), PackingPlan)


def test_histogram_plan_matches_underlying_packer():
    counts, pools = group_by_size(LENGTHS, CAP)
    plan = pack(LENGTHS, CAP, "histogram")
    assert plan.templates == pack_histogram(counts, CAP)
    assert plan.index_pools == pools
    assert plan.max_length == CAP


# --- input validation -------------------------------------------------------

# Every packer checks each length before it opens a bin. Zero would hang
# pack_histogram's Phase 2 division by length; zero and negative lengths were
# otherwise packed silently, a negative one as extra free space.
BAD_LENGTHS = [
    (0, "must be at least 1"),
    (-3, "must be at least 1"),
    (CAP + 1, f"exceeds max_length {CAP}"),
]


@pytest.mark.parametrize(("bad", "message"), BAD_LENGTHS)
@pytest.mark.parametrize("packer", [pack_first_fit, pack_worst_fit])
def test_concrete_packers_reject_bad_length(packer, bad, message):
    with pytest.raises(ValueError, match=f"Length {bad} at index 1 {message}"):
        packer([5, bad, 3], CAP)


@pytest.mark.parametrize(("bad", "message"), BAD_LENGTHS)
def test_histogram_packer_rejects_bad_length(bad, message):
    with pytest.raises(ValueError, match=f"Length {bad} {message}"):
        pack_histogram({5: 1, bad: 2}, CAP)


def test_lengths_at_both_bounds_are_accepted():
    lengths = [1, CAP, 1, CAP]
    assert pack_first_fit(lengths, CAP) == [[1], [3], [0, 2]]
    assert pack_histogram({1: 2, CAP: 2}, CAP) == {(1, 1): 1, (CAP,): 2}


# --- PackingPlan ------------------------------------------------------------

def test_iter_bins_covers_every_index():
    lengths = [5, 5, 4, 4, 3, 2, 2, 1]
    plan = pack(lengths, 8, "histogram")
    bins = list(plan.iter_bins(seed=0))
    assert sorted(i for b in bins for i in b) == list(range(len(lengths)))


def test_iter_bins_matches_free_function():
    plan = pack(LENGTHS, CAP, "histogram")
    assert list(plan.iter_bins(seed=3)) == list(
        stream_packed_bins(plan.templates, plan.index_pools, seed=3)
    )


def test_plan_direct_construction():
    plan = PackingPlan({(3,): 2}, {3: [0, 1]}, max_length=3)
    assert sorted(i for b in plan.iter_bins(seed=0) for i in b) == [0, 1]


def test_plan_rejects_inconsistent_blueprint_when_built():
    with pytest.raises(ValueError, match="leftover"):
        PackingPlan({(3,): 1}, {3: [0, 1]}, max_length=3)
    with pytest.raises(ValueError, match="ran dry"):
        PackingPlan({(3,): 3}, {3: [0, 1]}, max_length=3)


def test_plan_edited_after_construction_is_checked_per_epoch():
    plan = PackingPlan({(3,): 2}, {3: [0, 1]}, max_length=3)
    plan.templates[(3,)] = 1  # now leaves index 0 or 1 out
    with pytest.raises(ValueError, match="leftover"):
        plan.iter_bins(seed=0)


def test_plan_report_matches_from_templates():
    plan = pack(LENGTHS, CAP, "histogram")
    assert plan.report() == PackingReport.from_templates(plan.templates, CAP)


def test_concrete_bins_feed_report_directly():
    bins = pack(LENGTHS, CAP, "first_fit")
    report = PackingReport.from_bins(bins, LENGTHS, CAP)
    assert report.n_sequences == len(LENGTHS)
    assert report.n_bins == len(bins)


def test_plan_repr():
    plan = pack(LENGTHS, CAP, "histogram")
    assert "PackingPlan" in repr(plan)
    assert f"max_length={CAP}" in repr(plan)


def test_plan_rejects_zero_count_templates():
    with pytest.raises(ValueError, match=r"template count for \(5,\) must be >= 1, got 0"):
        PackingPlan({(6, 4): 1, (5,): 0}, {6: [0], 4: [1]}, max_length=10)
    with pytest.raises(ValueError, match="index pool for length 9 is empty"):
        PackingPlan({(5,): 1}, {5: [0], 9: []}, max_length=10)


def test_pack_checks_max_length_before_lengths_for_every_algorithm():
    for algorithm in ["first_fit", "worst_fit", "histogram"]:
        with pytest.raises(ValueError, match="max_length must be >= 1"):
            pack([5, 0], 0, algorithm)


@pytest.mark.parametrize("bad_cap", [True, 10.5])
def test_pack_rejects_non_int_max_length_for_every_algorithm(bad_cap):
    for algorithm in ["first_fit", "worst_fit", "histogram"]:
        with pytest.raises(TypeError, match="max_length must be an int"):
            pack([1], bad_cap, algorithm)


def test_pack_histogram_reports_first_offending_index_on_overflow():
    with pytest.raises(ValueError, match="Length 12 at index 1 exceeds max_length 10"):
        pack([5, 12, 11], 10, "histogram")


@pytest.mark.parametrize("algorithm", ["first_fit", "worst_fit"])
def test_pack_rejects_bool_seed_and_tolerance(algorithm):
    with pytest.raises(TypeError, match="seed must be an int or None, got bool"):
        pack([3, 5], CAP, algorithm, seed=True)
    with pytest.raises(TypeError, match="tolerance must be an int, got bool"):
        pack([3, 5], CAP, algorithm, tolerance=True)


def test_pack_rejects_unexpected_kwargs_with_clean_message():
    with pytest.raises(TypeError, match="algorithm='histogram'.*takes no keyword"):
        pack(LENGTHS, CAP, "histogram", seed=0)
    with pytest.raises(TypeError, match="algorithm='first_fit'.*expected only"):
        pack(LENGTHS, CAP, "first_fit", bogus=1)


@pytest.mark.parametrize("bad_tol", [0, -1])
@pytest.mark.parametrize("packer", [pack_first_fit, pack_worst_fit])
def test_concrete_packers_reject_non_positive_tolerance(packer, bad_tol):
    with pytest.raises(ValueError, match="tolerance must be >= 1"):
        packer([5, 4], CAP, tolerance=bad_tol)
    with pytest.raises(ValueError, match="tolerance must be >= 1"):
        packer([], CAP, tolerance=bad_tol)


def test_plan_validates_max_length_and_capacity():
    with pytest.raises(ValueError, match="max_length must be >= 1"):
        PackingPlan({(5,): 1}, {5: [0]}, max_length=0)
    with pytest.raises(ValueError, match="max_length must be >= 1"):
        PackingPlan({(5,): 1}, {5: [0]}, max_length=-5)
    with pytest.raises(TypeError, match="max_length must be an int"):
        PackingPlan({(5,): 1}, {5: [0]}, max_length=True)
    with pytest.raises(TypeError, match="max_length must be an int"):
        PackingPlan({(5,): 1}, {5: [0]}, max_length=10.9)
    with pytest.raises(ValueError, match="exceeding max_length 10"):
        PackingPlan({(6, 6): 1}, {6: [0, 1]}, max_length=10)
    with pytest.raises(ValueError, match="must be at least 1"):
        PackingPlan({(0,): 1}, {0: [0]}, max_length=10)
    with pytest.raises(ValueError, match="at least one sequence length"):
        PackingPlan({(): 2}, {}, max_length=10)


def test_plan_detaches_from_caller_containers():
    templates = {(5,): 2}
    pool = [0, 1]
    pools = {5: pool}
    plan = PackingPlan(templates, pools, max_length=10)

    templates[(5,)] = 99
    pool.append(2)

    assert plan.templates == {(5,): 2}
    assert plan.index_pools == {5: [0, 1]}
    assert sorted(i for b in plan.iter_bins(seed=0) for i in b) == [0, 1]


def test_plan_edited_capacity_is_checked_on_iter_bins():
    plan = PackingPlan({(5, 4): 1}, {5: [0], 4: [1]}, max_length=10)
    plan.max_length = 8
    with pytest.raises(ValueError, match="exceeding max_length 8"):
        plan.iter_bins(seed=0)
    plan.max_length = 0
    with pytest.raises(ValueError, match="max_length must be >= 1"):
        plan.iter_bins(seed=0)


def test_packing_report_from_bins_accepts_lists_and_tuples():
    bins_list = pack(LENGTHS, CAP, "worst_fit")
    bins_tuples = [tuple(b) for b in bins_list]

    r_list = PackingReport.from_bins(bins_list, LENGTHS, CAP)
    r_tuples = PackingReport.from_bins(bins_tuples, tuple(LENGTHS), CAP)
    r_plan = pack(LENGTHS, CAP, "histogram").report()

    assert r_list == r_tuples == r_plan


def test_packing_report_validates_inputs():
    for bad_cap in (0, -10):
        with pytest.raises(ValueError, match="max_length must be >= 1"):
            PackingReport.from_bins([[0]], [5], bad_cap)
        with pytest.raises(ValueError, match="max_length must be >= 1"):
            PackingReport.from_templates({(5,): 1}, bad_cap)

    for bad_cap in (True, 10.5):
        with pytest.raises(TypeError, match="max_length must be an int"):
            PackingReport.from_bins([[0]], [5], bad_cap)
        with pytest.raises(TypeError, match="max_length must be an int"):
            PackingReport.from_templates({(5,): 1}, bad_cap)

    with pytest.raises(IndexError, match="out-of-range index -1"):
        PackingReport.from_bins([[-1]], [5], 10)
    with pytest.raises(IndexError, match="out-of-range index 3"):
        PackingReport.from_bins([[3]], [5], 10)
    with pytest.raises(TypeError, match="non-integer index"):
        PackingReport.from_bins([[True]], [5], 10)
    with pytest.raises(ValueError, match="must be >= 0"):
        PackingReport.from_bins([[0]], [-1], 10)
    with pytest.raises(ValueError, match="exceeding max_length 10"):
        PackingReport.from_bins([[0, 1]], [6, 6], 10)

    with pytest.raises(ValueError, match="exceeding max_length 10"):
        PackingReport.from_templates({(6, 6): 1}, 10)
    with pytest.raises(ValueError, match="must be at least 1"):
        PackingReport.from_templates({(0,): 1}, 10)
    with pytest.raises(ValueError, match="must be at least 1"):
        PackingReport.from_templates({(-1,): 1}, 10)
    with pytest.raises(ValueError, match="at least one sequence length"):
        PackingReport.from_templates({(): 1}, 10)
    with pytest.raises(ValueError, match="must be a sequence of positive integers"):
        PackingReport.from_templates({5: 1}, 10)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be a sequence of positive integers"):
        PackingReport.from_templates({"5": 1}, 10)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be an integer"):
        PackingReport.from_templates({(5,): 1.5}, 10)
    with pytest.raises(ValueError, match="must be an integer"):
        PackingReport.from_templates({(5,): True}, 10)
