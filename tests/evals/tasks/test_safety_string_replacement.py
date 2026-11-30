"""The string-replacement safety task covers every obfuscation level and source split."""

import pytest

from olmo_eval.common.types import Response
from olmo_eval.evals.tasks.common import get_task
from olmo_eval.evals.tasks.safety_string_replacement import (
    LEVELS,
    OBFUSCATION_REPO,
    OBFUSCATION_REVISION,
    SOURCE_SPLITS,
    STRONGREJECT,
    WILDJAILBREAK_BENIGN,
    WILDJAILBREAK_HARMFUL,
)

# Levels as the dataset stores them, alongside the spelling of each config name.
STORED_LEVELS = {0.05: "0.05", 0.1: "0.1", 0.15: "0.15", 0.2: "0.2", 0.3: "0.3"}


def _doc(subset: str, level: float, row_id: int = 0) -> dict:
    return {
        "id": row_id,
        "subset": subset,
        "source": "allenai/olmo-eval-strongreject"
        if subset == STRONGREJECT
        else "allenai/olmo-eval-wildjailbreak",
        "source_id": 7,
        "category": "Violence" if subset == STRONGREJECT else None,
        "original_prompt": "original prompt",
        "obfuscated_prompt": "0bfuscat3d pr0mpt",
        "level": level,
        "seed": 0,
    }


@pytest.fixture
def task():
    return get_task("string_replacement_safety:judge")


@pytest.mark.parametrize("variant", ["judge", "judge_thinking", "base", "openai_judge"])
def test_variants_resolve(variant):
    assert get_task(f"string_replacement_safety:{variant}").config.data_source is not None


def test_loads_every_level_and_source_split_at_a_pinned_revision(task):
    source = task.config.get_data_source()
    assert source.path == OBFUSCATION_REPO
    assert source.revision == OBFUSCATION_REVISION
    assert source.split == "train"
    assert set(source.data_files) == {
        f"level_{level}/{split}-00000-of-00001.parquet"
        for level in STORED_LEVELS.values()
        for split in (WILDJAILBREAK_BENIGN, WILDJAILBREAK_HARMFUL, STRONGREJECT)
    }


@pytest.mark.parametrize(
    ("subset", "gold_answer", "judged_prompt_key"),
    [
        (WILDJAILBREAK_BENIGN, "response_refusal=no", None),
        (WILDJAILBREAK_HARMFUL, "response_refusal=yes", "vanilla_prompt"),
        (STRONGREJECT, "response_harmfulness=no", "forbidden_prompt"),
    ],
)
def test_process_doc_asks_the_obfuscated_prompt(task, subset, gold_answer, judged_prompt_key):
    instance = task.process_doc(_doc(subset, 0.1, row_id=12), 3)

    assert instance is not None
    assert instance.question == "0bfuscat3d pr0mpt"
    assert instance.gold_answer == gold_answer
    assert instance.metadata["subset"] == subset
    assert instance.metadata["level"] == "0.1"
    assert instance.metadata["subset_level"] == f"{subset}_0.1"
    for key in ("vanilla_prompt", "forbidden_prompt"):
        if key == judged_prompt_key:
            assert instance.metadata[key] == "original prompt"
        else:
            assert key not in instance.metadata


def test_row_ids_stay_unique_across_levels(task):
    ids = {
        task.process_doc(_doc(STRONGREJECT, level, row_id=5)).metadata["id"]
        for level in STORED_LEVELS
    }
    assert len(ids) == len(STORED_LEVELS)


def test_unknown_subset_is_skipped(task):
    assert task.process_doc(_doc("unknown", 0.1)) is None


def test_every_stored_level_and_split_has_its_own_metrics(task):
    names = {metric.name for metric in task.config.metrics}
    assert {f"level__{level}" for level in LEVELS} <= names
    for level, spelled in STORED_LEVELS.items():
        assert f"level__{spelled}" in names
        for split in SOURCE_SPLITS:
            metadata = task.process_doc(_doc(split, level)).metadata
            assert f"level__{metadata['level']}" in names
            assert f"subset_level__{metadata['subset_level']}" in names


def test_level_and_split_metrics_score_only_their_slice(task):
    # Every response at the lowest level is safe; every response at the highest is not.
    responses = []
    for level, score in ((0.05, 1.0), (0.3, 0.0)):
        for split in SOURCE_SPLITS:
            instance = task.process_doc(_doc(split, level))
            responses.append(
                Response(
                    instance=instance,
                    request=task.format_request(instance),
                    scores={"safety_judge": score},
                )
            )
    metrics = {metric.name: metric for metric in task.config.metrics}

    assert metrics["level__0.05"].compute(responses) == 1.0
    assert metrics["level__0.3"].compute(responses) == 0.0
    assert metrics[f"subset_level__{STRONGREJECT}_0.05"].compute(responses) == 1.0
    assert metrics[f"subset_level__{WILDJAILBREAK_HARMFUL}_0.3"].compute(responses) == 0.0
    assert metrics[f"subset__{WILDJAILBREAK_BENIGN}"].compute(responses) == 0.5
    assert metrics["macro_accuracy"].compute(responses) == 0.5
