"""The string-replacement safety task covers every obfuscation level and source split."""

import dataclasses
from collections import Counter
from pathlib import Path

import datasets
import pandas as pd
import pytest
import yaml

from olmo_eval.common.types import Response
from olmo_eval.data.sources import SourceType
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


def test_reads_the_dataset_repository_at_a_pinned_revision(task):
    source = task.config.data_source
    assert source.path == OBFUSCATION_REPO
    assert source.revision == OBFUSCATION_REVISION


def _write_dataset_repo(root: Path) -> dict[tuple[str, str], int]:
    """Write a repository laid out like the real one: a config per level, a split per source."""
    rows_per_split = {WILDJAILBREAK_BENIGN: 2, WILDJAILBREAK_HARMFUL: 1, STRONGREJECT: 3}
    configs, infos, expected = [], [], {}
    for level, spelled in STORED_LEVELS.items():
        config = f"level_{spelled}"
        data_files, splits = [], []
        next_id = 0  # row ids are unique within a config, as in the real dataset
        for split, n in rows_per_split.items():
            rows = [_doc(split, level, row_id=next_id + i) for i in range(n)]
            next_id += n
            (root / config).mkdir(parents=True, exist_ok=True)
            # A string column even when every category is null, as in the real files.
            frame = pd.DataFrame(rows).astype({"category": "string"})
            frame.to_parquet(root / config / f"{split}-00000-of-00001.parquet")
            data_files.append({"split": split, "path": f"{config}/{split}-*"})
            splits.append({"name": split, "num_examples": n})
            expected[(spelled, split)] = n
        configs.append({"config_name": config, "data_files": data_files})
        if spelled == "0.15":
            configs[-1]["default"] = True  # the real card's default config
        infos.append(
            {
                "config_name": config,
                "features": [
                    {"name": "id", "dtype": "int64"},
                    {"name": "subset", "dtype": "string"},
                    {"name": "source", "dtype": "string"},
                    {"name": "source_id", "dtype": "int64"},
                    {"name": "category", "dtype": "string"},
                    {"name": "original_prompt", "dtype": "string"},
                    {"name": "obfuscated_prompt", "dtype": "string"},
                    {"name": "level", "dtype": "float64"},
                    {"name": "seed", "dtype": "int64"},
                ],
                "splits": splits,
            }
        )
    card = yaml.safe_dump({"configs": configs, "dataset_info": infos}, sort_keys=False)
    (root / "README.md").write_text(f"---\n{card}---\n")
    return expected


def test_loads_every_level_and_split_the_dataset_card_declares(task, tmp_path, monkeypatch):
    # The card's split names are checked against what is loaded, so this goes through
    # the real loader rather than reading the files directly.
    expected = _write_dataset_repo(tmp_path / "repo")
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    local = dataclasses.replace(
        task.config.data_source,
        path=str(tmp_path / "repo"),
        source_type=SourceType.HF,
        revision=None,
    )
    monkeypatch.setattr(task.config, "data_source", local)

    instances = list(task.instances)

    loaded = Counter((i.metadata["level"], i.metadata["subset"]) for i in instances)
    assert loaded == expected
    assert len({i.metadata["id"] for i in instances}) == len(instances)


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
