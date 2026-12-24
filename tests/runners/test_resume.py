"""Tests for resuming an interrupted evaluation from stored results."""

from __future__ import annotations

import asyncio
import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from olmo_eval.common.types import Instance, LMOutput, LMRequest, RequestType
from olmo_eval.runners.asynq import resume
from olmo_eval.runners.asynq.processing import process_items
from olmo_eval.runners.asynq.types import QueueItem


def _item(idx: int, task: str = "task") -> QueueItem:
    return QueueItem(
        model_name="model",
        task_id=task,
        instance_idx=idx,
        instance=Instance(question=f"q{idx}", gold_answer="a"),
        request=LMRequest(request_type=RequestType.COMPLETION, prompt=f"q{idx}"),
    )


def _harness(fail: set[int] = frozenset()) -> SimpleNamespace:  # type: ignore[assignment]
    async def generate(requests, sampling_params):
        return [
            [] if r.prompt in {f"q{i}" for i in fail} else [LMOutput(text=f"answer to {r.prompt}")]
            for r in requests
        ]

    return SimpleNamespace(
        config=SimpleNamespace(scaffold=None),
        _apply_config=lambda request: request,
        provider=SimpleNamespace(
            describe_request=Mock(return_value={"trace": 1}),
            agenerate=AsyncMock(side_effect=generate),
        ),
        flush_metrics=Mock(),
    )


def _drain(q: queue.Queue) -> dict[tuple[str, int], list[LMOutput]]:
    out = {}
    while not q.empty():
        r = q.get()
        out[(r.task_id, r.instance_idx)] = r.outputs
    return out


@pytest.fixture
def resume_dir(tmp_path, monkeypatch: pytest.MonkeyPatch):
    def fresh_process() -> None:  # a restarted job starts with empty module state
        monkeypatch.setattr(resume, "_cache", None)
        monkeypatch.setattr(resume, "_writer", None)

    monkeypatch.setenv(resume.RESUME_DIR_ENV, str(tmp_path / "resume"))
    fresh_process()
    return fresh_process


def test_restarted_job_replays_stored_results_and_generates_only_the_rest(resume_dir) -> None:
    first = queue.Queue()
    asyncio.run(process_items([_item(0), _item(1)], _harness(), first))  # then "preempted"
    assert set(_drain(first)) == {("task", 0), ("task", 1)}

    resume_dir()
    harness = _harness()
    second = queue.Queue()
    asyncio.run(process_items([_item(0), _item(1), _item(2), _item(3)], harness, second))

    results = _drain(second)
    assert [o.text for o in results[("task", 0)]] == ["answer to q0"]
    assert set(results) == {("task", i) for i in range(4)}
    (call,) = harness.provider.agenerate.await_args_list
    assert [r.prompt for r in call.args[0]] == ["q2", "q3"]


def test_failed_results_are_not_stored_so_they_are_retried(resume_dir) -> None:
    asyncio.run(process_items([_item(0), _item(1)], _harness(fail={1}), queue.Queue()))

    resume_dir()
    harness = _harness()
    asyncio.run(process_items([_item(0), _item(1)], harness, queue.Queue()))
    (call,) = harness.provider.agenerate.await_args_list
    assert [r.prompt for r in call.args[0]] == ["q1"]


def test_results_are_keyed_by_task(resume_dir) -> None:
    asyncio.run(process_items([_item(0, task="a")], _harness(), queue.Queue()))

    resume_dir()
    harness = _harness()
    asyncio.run(process_items([_item(0, task="b")], harness, queue.Queue()))
    assert harness.provider.agenerate.await_count == 1


def test_a_truncated_last_record_is_ignored(resume_dir, tmp_path) -> None:
    asyncio.run(process_items([_item(0), _item(1)], _harness(), queue.Queue()))
    (path,) = (tmp_path / "resume").glob("*.pkl")
    path.write_bytes(path.read_bytes()[:-5])

    resume_dir()
    harness = _harness()
    asyncio.run(process_items([_item(0), _item(1)], harness, queue.Queue()))
    (call,) = harness.provider.agenerate.await_args_list
    assert [r.prompt for r in call.args[0]] == ["q1"]


def test_resume_is_off_without_the_env_var(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(resume.RESUME_DIR_ENV, raising=False)
    monkeypatch.setattr(resume, "_cache", None)
    q = queue.Queue()
    asyncio.run(process_items([_item(0)], _harness(), q))
    assert isinstance(q, queue.Queue) and not q.empty()
    assert not list(tmp_path.iterdir())
