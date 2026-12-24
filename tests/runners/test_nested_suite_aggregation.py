"""A nested suite contributes the score it reports on its own (#448).

An ``AVERAGE_OF_AVERAGES`` suite averages its children as equals. A child that is
itself a suite used to be pooled into a plain mean of its leaf tasks, which
weights the child's own groups by how many tasks they hold and gives the child's
name two values in one run.
"""

from __future__ import annotations

import pytest

from olmo_eval.evals.suites import AggregationStrategy, Suite, get_suite
from olmo_eval.runners.processing.aggregation import compute_suite_aggregations

# BFCL scores from the issue, so the expected numbers are checkable against it.
BFCL_SCORES = {
    "bfcl_simple": 0.8325,
    "bfcl_java": 0.50,
    "bfcl_javascript": 0.48,
    "bfcl_multiple": 0.81,
    "bfcl_parallel": 0.68,
    "bfcl_parallel_multiple": 0.375,
    "bfcl_irrelevance": 0.925,
    "bfcl_live": 0.7166,
}

# bfcl:non_live averages five terms as equals; its first term covers three tasks.
NON_LIVE_SIMPLE = (0.8325 + 0.50 + 0.48) / 3
NON_LIVE = (NON_LIVE_SIMPLE + 0.81 + 0.68 + 0.375 + 0.925) / 5
BFCL = (NON_LIVE + 0.7166) / 2


def _results(scores: dict[str, float], num_instances: int = 10) -> dict[str, dict]:
    return {
        name: {
            "metrics": {"accuracy": {"bfcl": score}},
            "primary_metric": "accuracy:bfcl",
            "num_instances": num_instances,
        }
        for name, score in scores.items()
    }


def _primary(suites: dict[str, dict], name: str) -> float:
    return suites[name]["metrics"]["primary_score"]["average"]


def test_bfcl_structure_is_the_nesting_under_test():
    """Guard the fixture: bfcl averages a nested average-of-averages as one term."""
    bfcl, non_live = get_suite("bfcl"), get_suite("bfcl:non_live")

    assert bfcl.aggregation == AggregationStrategy.AVERAGE_OF_AVERAGES
    assert non_live.aggregation == AggregationStrategy.AVERAGE_OF_AVERAGES
    assert non_live in bfcl.tasks
    # The child's own first term covers more than one task, so pooling differs.
    assert any(isinstance(term, Suite) and len(term.expand()) > 1 for term in non_live.tasks)


def test_nested_suite_contributes_its_own_average_not_a_task_mean():
    suites = compute_suite_aggregations(["bfcl"], _results(BFCL_SCORES))

    assert _primary(suites, "bfcl:non_live") == pytest.approx(NON_LIVE)
    assert _primary(suites, "bfcl") == pytest.approx(BFCL)
    # The plain mean of the seven non-live tasks is what the bug reported.
    assert _primary(suites, "bfcl:non_live") != pytest.approx(
        sum(v for k, v in BFCL_SCORES.items() if k != "bfcl_live") / 7
    )


@pytest.mark.parametrize("specs", [["bfcl"], ["bfcl:non_live", "bfcl"], ["bfcl", "bfcl:non_live"]])
def test_a_suite_name_has_one_value_whether_run_alone_or_under_a_parent(specs):
    task_results = _results(BFCL_SCORES)

    alone = compute_suite_aggregations(["bfcl:non_live"], task_results)
    under_parent = compute_suite_aggregations(specs, task_results)
    assert _primary(under_parent, "bfcl") == pytest.approx(BFCL)
    assert under_parent["bfcl"]["metrics"]["accuracy"]["bfcl"] == pytest.approx(BFCL)

    assert _primary(alone, "bfcl:non_live") == pytest.approx(
        _primary(under_parent, "bfcl:non_live")
    )


def test_nested_suite_is_reported_with_its_own_tasks_and_parent():
    suites = compute_suite_aggregations(["bfcl"], _results(BFCL_SCORES))

    non_live = suites["bfcl:non_live"]
    assert non_live["parent_suite"] == "bfcl"
    assert non_live["num_children"] == 5
    assert "bfcl:non_live_simple" in non_live["nested_suites"]
    assert non_live["aggregation"] == AggregationStrategy.AVERAGE_OF_AVERAGES.value
    assert set(non_live["tasks"]) == set(BFCL_SCORES) - {"bfcl_live"}
    # The grandchild reports under its own name too.
    assert _primary(suites, "bfcl:non_live_simple") == pytest.approx(NON_LIVE_SIMPLE)


def test_priority_suffix_is_carried_through_the_nesting():
    scores = {f"{name}@high": score for name, score in BFCL_SCORES.items()}

    suites = compute_suite_aggregations(["bfcl@high"], _results(scores))

    assert _primary(suites, "bfcl@high") == pytest.approx(BFCL)
    assert _primary(suites, "bfcl:non_live@high") == pytest.approx(NON_LIVE)


def test_a_flat_average_child_is_unchanged():
    """A child whose own strategy is a plain average still pools its tasks."""
    simple = get_suite("bfcl:non_live_simple")
    assert simple.aggregation == AggregationStrategy.AVERAGE

    suites = compute_suite_aggregations(["bfcl:non_live_ast"], _results(BFCL_SCORES))

    assert _primary(suites, "bfcl:non_live_simple") == pytest.approx(NON_LIVE_SIMPLE)
    assert _primary(suites, "bfcl:non_live_ast") == pytest.approx(
        (NON_LIVE_SIMPLE + 0.81 + 0.68 + 0.375) / 4
    )


def test_a_failed_nested_task_drops_out_of_the_child_average(caplog):
    """A task that published no metrics leaves the child average, not the parent."""
    scores = dict(BFCL_SCORES)
    task_results = _results(scores)
    task_results["bfcl_java"] = {"metrics": {}, "error": "boom", "num_instances": 0}

    suites = compute_suite_aggregations(["bfcl"], task_results)

    assert caplog.text.count("excluding failed task bfcl_java ") == 1
    expected_simple = (0.8325 + 0.48) / 2
    expected_non_live = (expected_simple + 0.81 + 0.68 + 0.375 + 0.925) / 5
    assert _primary(suites, "bfcl:non_live") == pytest.approx(expected_non_live)
    assert _primary(suites, "bfcl") == pytest.approx((expected_non_live + 0.7166) / 2)


def test_a_child_with_no_results_is_not_a_term():
    """An entirely missing child neither scores nor counts toward the parent."""
    scores = {k: v for k, v in BFCL_SCORES.items() if k != "bfcl_live"}

    suites = compute_suite_aggregations(["bfcl"], _results(scores))

    assert _primary(suites, "bfcl") == pytest.approx(NON_LIVE)
    assert suites["bfcl"]["num_children"] == 1
