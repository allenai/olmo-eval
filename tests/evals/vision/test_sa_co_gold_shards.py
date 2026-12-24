"""The per-subset shards of ``sa_co_gold_point_4k_mp`` partition the full task."""

from __future__ import annotations

import pytest

from olmo_eval.evals.tasks.common.registry import get_task
from olmo_eval.evals.vision.benchmarks import sa_co_gold


def _fake_examples(sample: int | None) -> list[dict]:
    assert sample == 4096
    examples = []
    for i, subset in enumerate(sa_co_gold.SACO_SUBSETS * 2):
        examples.append(
            {
                "text_input": f"a thing {i}",
                "image": f"/img/{i}.jpg",
                "metadata": {
                    "id": i,
                    "subset": subset,
                    "width": 10,
                    "height": 10,
                    "annotations": {"a": [], "b": [], "c": []},
                },
            }
        )
    return examples


@pytest.mark.parametrize("templates", [None, "qwen"])
def test_shards_partition_full_task(monkeypatch, templates):
    monkeypatch.setattr(sa_co_gold, "_load_gold_examples", _fake_examples)
    overrides = {"prompt_templates": templates} if templates else None

    def key(instance):
        return instance.metadata["example_id"], instance.question

    full = [key(i) for i in get_task("sa_co_gold_point_4k_mp", overrides)._build_instances()]
    shards = []
    for subset in sa_co_gold.SACO_SUBSETS:
        task = get_task(f"sa_co_gold_point_4k_mp_{subset}", overrides)
        instances = list(task._build_instances())
        assert {i.metadata["subset"] for i in instances} == {subset}
        shards += [key(i) for i in instances]
    # Same examples with the same prompts (the build-order index is kept).
    assert sorted(shards) == sorted(full)
    assert len(full) == 2 * len(sa_co_gold.SACO_SUBSETS)
