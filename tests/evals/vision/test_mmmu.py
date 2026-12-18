"""Unit tests for MMMU per-subject metrics and metadata attachment (pure CPU)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from olmo_eval.common.types import Instance, LMOutput, Response
from olmo_eval.evals.tasks.common.registry import get_task
from olmo_eval.evals.vision.benchmarks.mmmu import (
    _SCORER,
    MmmuSubjectMetric,
    MmmuTask,
)


def _resp(subject: str, score: float) -> Response:
    instance = Instance(question="q", metadata={"subject": subject})
    output = LMOutput(text="", metadata={})
    response = Response(instance=instance, request=None, outputs=[output])
    response.scores["mmmu_score"] = score
    return response


class TestMmmuSubjectMetrics:
    def test_all_30_subjects_registered(self) -> None:
        task = get_task("mmmu")
        assert task.primary_metric.name == "mmmu_score"
        assert len(MmmuTask.SUBJECTS) == 30
        metric_names = {m.name for m in task.metrics}
        assert "mmmu_score" in metric_names
        assert "answer_valid_rate" in metric_names
        assert "empty_output_rate" in metric_names
        for subject in MmmuTask.SUBJECTS:
            assert f"subject_{subject.lower()}" in metric_names

    def test_per_subject_compute_and_instance(self) -> None:
        responses = [
            _resp("Physics", 1.0),
            _resp("Physics", 0.0),
            _resp("Math", 1.0),
            _resp("Accounting", 0.0),
        ]
        m_phys = MmmuSubjectMetric(name="subject_physics", scorer=_SCORER, subject="Physics")
        m_math = MmmuSubjectMetric(name="subject_math", scorer=_SCORER, subject="Math")
        m_art = MmmuSubjectMetric(name="subject_art", scorer=_SCORER, subject="Art")

        assert m_phys.compute(responses) == pytest.approx(0.5)
        assert m_math.compute(responses) == pytest.approx(1.0)
        assert m_art.compute(responses) == pytest.approx(0.0)
        assert m_phys.compute_instance(responses[0]) == pytest.approx(1.0)
        assert m_phys.compute_instance(responses[2]) is None
        assert not m_phys.supports_pairwise_scorer_fallback()

    def test_build_instances_attaches_subject(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeDataset(list):
            def cast_column(self, col: str, feat: object) -> FakeDataset:
                return self

        def fake_load(path: str, name: str, split: str) -> FakeDataset:
            return FakeDataset(
                [
                    {
                        "id": f"val_{name}_1",
                        "question": f"Q for {name}?",
                        "question_type": "multiple-choice",
                        "options": "['optA', 'optB']",
                        "answer": "A",
                        **{f"image_{i}": None for i in range(1, 8)},
                    }
                ]
            )

        def fake_concat(parts: list[FakeDataset]) -> FakeDataset:
            out = FakeDataset()
            for p in parts:
                out.extend(p)
            return out

        fake_mod = SimpleNamespace(
            load_dataset=fake_load,
            concatenate_datasets=fake_concat,
            Image=lambda decode=False: None,
        )
        monkeypatch.setitem(sys.modules, "datasets", fake_mod)

        task = get_task("mmmu")
        instances = list(task._build_instances())
        assert len(instances) == 30
        seen_subjects = [inst.metadata["subject"] for inst in instances]
        assert seen_subjects == MmmuTask.SUBJECTS
