"""Tests for HMMT task registration and document processing."""

import pytest

from olmo_eval.common.execution import (
    ProcessPoolManager,
    ProcessScoringPoolConfig,
    ScoringContext,
)
from olmo_eval.common.types import PROMPT_OPENS_THINK_KEY, THINK_CLOSED_KEY, LMOutput, Response
from olmo_eval.data import DataSource
from olmo_eval.evals.tasks.common import get_task, list_tasks
from olmo_eval.runners.io.builders import build_predictions


@pytest.fixture(autouse=True)
def _setup_registry():
    import olmo_eval.evals.tasks  # noqa: F401


_ALL_TASKS = ("hmmt_feb_2025", "hmmt_nov_2025", "hmmt_feb_2026")
_ALL_VARIANTS = ("pass_at_32", "pass_at_32_rlzero")
_SIXTEEN_K_TASKS = ("hmmt_nov_2025", "hmmt_feb_2026")
_DATASETS_BY_TASK = {
    "hmmt_feb_2025": "MathArena/hmmt_feb_2025",
    "hmmt_nov_2025": "MathArena/hmmt_nov_2025",
    "hmmt_feb_2026": "MathArena/hmmt_feb_2026",
}
_HMMT_2025 = "hmmt_feb_2025:pass_at_8_t10_32k"
_HMMT_2025_V2 = _HMMT_2025 + "_v2"
_ROOT_A = r"\frac{-1+\sqrt{17}}{2}"
_ROOT_B = r"\frac{-1-\sqrt{17}}{2}"


def _box(value: str) -> str:
    return rf"$\boxed{{{value}}}$"


def _quadratic(task):
    instance = task.process_doc(
        {
            "problem_idx": 10,
            "problem": "Find both real roots of $t^2+t-4$.",
            "answer": f"{_ROOT_A}, {_ROOT_B}",
        }
    )
    assert instance is not None
    return instance


class TestHMMTRegistration:
    """Tests for HMMT task registration."""

    @pytest.mark.parametrize("task_name", _ALL_TASKS)
    def test_task_registered(self, task_name):
        assert task_name in list_tasks()

    @pytest.mark.parametrize("task_name", _ALL_TASKS)
    def test_get_task(self, task_name):
        task = get_task(task_name)
        assert task.config.name == task_name

    @pytest.mark.parametrize("task_name", _ALL_TASKS)
    @pytest.mark.parametrize("variant", _ALL_VARIANTS)
    def test_variants_registered(self, task_name, variant):
        task = get_task(f"{task_name}:{variant}")
        assert task is not None

    @pytest.mark.parametrize("task_name", _SIXTEEN_K_TASKS)
    def test_pass_at_32_16k_variant_overrides_only_max_tokens(self, task_name):
        base = get_task(f"{task_name}:pass_at_32")
        variant = get_task(f"{task_name}:pass_at_32:16k")

        assert variant.config.formatter == base.config.formatter
        assert variant.config.metrics == base.config.metrics
        assert variant.config.primary_metric == base.config.primary_metric

        base_sampling = base.config.sampling_params
        variant_sampling = variant.config.sampling_params
        assert base_sampling is not None
        assert variant_sampling is not None
        assert base_sampling.max_tokens == 32768
        assert variant_sampling.max_tokens == 16384
        assert variant_sampling.temperature == base_sampling.temperature == 0.6
        assert variant_sampling.top_p == base_sampling.top_p == 0.95
        assert variant_sampling.num_samples == base_sampling.num_samples == 32

    @pytest.mark.parametrize("task_name", _ALL_TASKS)
    def test_task_uses_matharena_dataset(self, task_name):
        task = get_task(task_name)
        assert isinstance(task.config.data_source, DataSource)
        assert task.config.data_source.path == _DATASETS_BY_TASK[task_name]
        assert task.config.get_data_source().split == "train"


class TestHMMTProcessDoc:
    """Tests for HMMT document conversion."""

    def test_hmmt_feb_2026_maps_matharena_schema(self):
        task = get_task("hmmt_feb_2026")

        instance = task.process_doc(
            {
                "problem_idx": 17,
                "problem": "Find the exact value.",
                "answer": r" \frac{2}{5} ",
                "problem_type": [" Combinatorics ", " Geometry "],
            },
            index=3,
        )

        assert instance is not None
        assert instance.question == "Find the exact value."
        assert instance.gold_answer == r"\frac{2}{5}"
        assert instance.metadata == {
            "id": 17,
            "year": 2026,
            "season": "feb",
            "competition": "feb_2026",
            "date": "2026-02-14",
            "problem_number": 17,
            "problem_types": ["Combinatorics", "Geometry"],
            "all_gold_answers": [r"\frac{2}{5}"],
        }

    def test_hmmt_nov_2025_handles_missing_problem_types(self):
        task = get_task("hmmt_nov_2025")

        instance = task.process_doc(
            {
                "problem_idx": 4,
                "problem": "Compute the answer.",
                "answer": "42",
            },
            index=1,
        )

        assert instance is not None
        assert instance.question == "Compute the answer."
        assert instance.gold_answer == "42"
        assert instance.metadata == {
            "id": 4,
            "year": 2025,
            "season": "nov",
            "competition": "nov_2025",
            "date": "2025-11-08",
            "problem_number": 4,
            "problem_types": None,
            "all_gold_answers": ["42"],
        }

    def test_hmmt_filters_out_other_competitions(self):
        task = get_task("hmmt_feb_2026")

        rejected = task.process_doc(
            {
                "dataset_path": "MathArena/hmmt_nov_2025",
                "problem_idx": 1,
                "problem": "Wrong competition.",
                "answer": "1",
            },
            index=0,
        )

        assert rejected is None


def test_hmmt_v2_preserves_sampling_and_metric_names():
    base = get_task(_HMMT_2025).config
    v2 = get_task(_HMMT_2025_V2).config
    assert v2.data_source == base.data_source
    assert v2.formatter == base.formatter
    assert v2.sampling_params == base.sampling_params
    assert v2.primary_metric.name == base.primary_metric.name == "pass_at_1"
    assert [metric.name for metric in v2.metrics] == [metric.name for metric in base.metrics]
    assert all(metric.scorer is v2.primary_metric.scorer for metric in v2.metrics)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (_ROOT_A, _ROOT_B, 1.0),
        (_ROOT_B, _ROOT_A, 1.0),
        (r"-\frac{1+\sqrt{17}}{2}", _ROOT_A, 1.0),
        (_ROOT_A, "99", 0.0),
        ("99", _ROOT_A, 0.0),
        (_ROOT_A, _ROOT_A, 0.0),
        (_ROOT_A, _ROOT_B + "=", 0.0),
    ],
)
@pytest.mark.parametrize("separate", [False, True])
def test_hmmt_v2_matches_each_final_value(first, second, expected, separate):
    task = get_task(_HMMT_2025_V2)
    instance = _quadratic(task)
    text = f"{_box(first)}, {_box(second)}" if separate else _box(f"{first}, {second}")
    output = LMOutput(text=text)
    output.extracted_answer = task.extract_answer(output)
    assert task.config.metrics[0].scorer().process_score(instance, output) == expected


@pytest.mark.parametrize("separator", [" or ", r"\text{ or }", r", \text{and} "])
@pytest.mark.parametrize("separate", [False, True])
def test_hmmt_v2_accepts_value_lists_joined_by_conjunctions(separator, separate):
    task = get_task(_HMMT_2025_V2)
    instance = _quadratic(task)
    if separate:
        text = f"The roots are {_box(_ROOT_A)}{separator}{_box(_ROOT_B)}."
    else:
        text = _box(f"{_ROOT_A}{separator}{_ROOT_B}")
    output = LMOutput(text=text)
    output.extracted_answer = task.extract_answer(output)
    assert task.config.metrics[0].scorer().process_score(instance, output) == 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (rf"{_box(_ROOT_A)},\hspace{{1em}}{_box(_ROOT_B)}", 1.0),
        (rf"{_box('99')},\hspace{{1em}}{_box(_ROOT_A)}, {_box(_ROOT_B)}", 0.0),
        (rf"{_box(_ROOT_A)}\HSPACE{{1em}}{_box(_ROOT_B)}", 0.0),
        (_box(f"{_ROOT_A}, {_ROOT_B}"), 1.0),
        (_box(rf"{_ROOT_A},\;{_ROOT_B}"), 1.0),
        (_box(rf"{_ROOT_A}\ , \displaystyle {_ROOT_B}"), 1.0),
        (_box(rf"{_ROOT_A},\; ,{_ROOT_B}"), 0.0),
    ],
)
def test_hmmt_v2_ignores_presentation_at_value_boundaries(text, expected):
    task = get_task(_HMMT_2025_V2)
    output = LMOutput(text=text)
    assert task.config.metrics[0].scorer().process_score(_quadratic(task), output) == expected


@pytest.mark.anyio
async def test_hmmt_v2_scores_and_saves_only_the_final_box_group():
    task = get_task(_HMMT_2025_V2)
    instance = _quadratic(task)
    a, b = _box(_ROOT_A), _box(_ROOT_B)
    outputs = [
        LMOutput(text=f"I tried {_box('99')}. Finally, {a} and {b}."),
        LMOutput(text=f"First {b}. The answer is {a}."),
        LMOutput(text=f"{a}, {b}, {_box('99')}."),
        LMOutput(text=f"{a} and {b}, \\boxed{{"),
        LMOutput(
            text=f"{a}, {b}", metadata={PROMPT_OPENS_THINK_KEY: True, THINK_CLOSED_KEY: False}
        ),
        LMOutput(text=f"<think>{a}, {b}</think>\n{a}"),
        LMOutput(text=rf"{a},\ {b}"),
        LMOutput(text=rf"{_box('99')},\:{a}, {b}"),
    ]
    response = Response(instance, task.format_request(instance), outputs)
    pool = ProcessPoolManager({"cpu": ProcessScoringPoolConfig(workers=1)})
    try:
        scored = await task.score_responses([response], ScoringContext(process_pool_manager=pool))
    finally:
        pool.shutdown()

    predictions = build_predictions(scored, task.config.metrics)[0]["model_output"]
    assert [prediction["extracted_answer"] for prediction in predictions] == [
        [_ROOT_A, _ROOT_B],
        [_ROOT_A],
        [_ROOT_A, _ROOT_B, "99"],
        [],
        [],
        [_ROOT_A],
        [_ROOT_A, _ROOT_B],
        ["99", _ROOT_A, _ROOT_B],
    ]
    scorer = task.config.metrics[0].scorer().name
    assert [output.metadata[f"score:{scorer}"] for output in outputs] == [1, 0, 0, 0, 0, 0, 1, 0]


@pytest.mark.parametrize(
    ("gold", "text"),
    [
        (r"\frac{1}{2}", _box("0.5")),
        (r"\frac{1}{2}", _box("0.6")),
        ("1,000", _box("1000")),
        ("(1,2)", _box("(1,2)")),
    ],
)
def test_hmmt_v2_keeps_scalar_scoring(gold, text):
    scores = []
    for spec in (_HMMT_2025, _HMMT_2025_V2):
        task = get_task(spec)
        instance = task.process_doc({"problem": "Find the value.", "answer": gold})
        assert instance is not None
        output = LMOutput(text=text)
        output.extracted_answer = task.extract_answer(output)
        scores.append(task.config.metrics[0].scorer().process_score(instance, output))
    assert scores[0] == scores[1]
