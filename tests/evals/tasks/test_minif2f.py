"""Tests for miniF2F registration, source provenance, and proof requests."""

import hashlib
import json
import math
import queue
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner

from olmo_eval.cli import main
from olmo_eval.common.execution import ExecutionResult, ScoringContext, StagingExecutionEnvironment
from olmo_eval.common.formatters import ChatFormatter
from olmo_eval.common.scorers.lean import LeanComparatorScorer
from olmo_eval.common.types import LMOutput, RequestType, Response, SamplingParams, Split
from olmo_eval.common.types.base import compute_task_hash
from olmo_eval.data import DataLoader, DataSource
from olmo_eval.evals.tasks.common import get_task
from olmo_eval.runners.asynq.results import process_results
from olmo_eval.runners.asynq.types import ResultItem, TaskTracker
from olmo_eval.runners.io.builders import build_predictions

HEADER = (
    "import Mathlib\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"
)
STATEMENT = "theorem example_identity (n : ℕ) (h₀ : 0 ≤ n) : n = n := by sorry"
DOC = {
    "id": "example_identity",
    "header": HEADER,
    "formal_statement": STATEMENT,
    "source_file": "MiniF2F/Test/example_identity.lean",
    "source_sha256": hashlib.sha256((HEADER + STATEMENT).encode()).hexdigest(),
}


def test_cli_discovers_minif2f() -> None:
    result = CliRunner().invoke(main, ["tasks", "-f", "minif2f"])

    assert result.exit_code == 0, result.output
    assert "minif2f" in result.output


def test_dataset_is_pinned_and_defaults_to_test_without_demonstrations() -> None:
    config = get_task("minif2f").config

    assert config.get_data_source() == DataSource(
        path="Theohhh/minif2f-lean4",
        subset="lean-4.36.0",
        split="test",
        revision="db1960715a790e2340d5764e698a4d870e538930",
    )
    assert config.split == Split.TEST
    assert config.num_fewshot == 0


@pytest.mark.parametrize("variant", ["", ":pass_at_1", ":pass_at_4", ":pass_at_8", ":pass_at_16"])
def test_request_preserves_the_statement_and_original_source(variant: str) -> None:
    task = get_task(f"minif2f{variant}")
    instance = task.process_doc(DOC)
    request = task.format_request(instance)

    expected = (
        "Complete the Lean 4.36.0 proof below.\n\n"
        "Provide concise reasoning about your proof strategy, then return the complete\n"
        "Lean code in a single ```lean4``` code block.\n\n"
        "Preserve the supplied imports, options, theorem name, and theorem statement.\n"
        "You may add helper lemmas. Replace the sorry with a complete proof; do not\n"
        "leave any sorry or introduce additional axioms.\n\n"
        f"```lean4\n{HEADER}set_option maxRecDepth 65536\n\n{STATEMENT}\n```"
    )
    assert request.request_type == RequestType.CHAT
    assert request.messages == ({"role": "user", "content": expected},)
    assert request.system_prompt is None
    assert instance.gold_answer is None
    assert instance.metadata == {**DOC, "theorem_name": DOC["id"]}
    original = instance.metadata["header"] + instance.metadata["formal_statement"]
    assert hashlib.sha256(original.encode()).hexdigest() == DOC["source_sha256"]


@pytest.mark.parametrize("split", [Split.TEST, Split.VALIDATION])
def test_shared_loader_uses_the_requested_split(split: Split) -> None:
    task = get_task("minif2f", config_overrides={"split": split})
    with patch.object(DataLoader, "load", return_value=iter([DOC])) as load:
        first = list(task.instances)
        assert list(task.instances) == first

    load.assert_called_once_with(task.config.get_data_source())
    assert load.call_args.args[0].split == split.value
    assert first[0].metadata["id"] == "example_identity"


def test_cli_inspects_requests_without_a_model_or_verifier() -> None:
    with patch.object(DataLoader, "load", return_value=iter([DOC])):
        result = CliRunner().invoke(
            main, ["task", "inspect", "minif2f", "--request", "--json", "-n", "1"]
        )

    assert result.exit_code == 0, result.output
    records = json.loads(result.output)
    assert len(records) == 1
    request = records[0]["_request"]
    assert request["type"] == "CHAT"
    assert len(request["messages"]) == 1
    assert request["messages"][0]["role"] == "user"
    assert STATEMENT in request["messages"][0]["content"]


def test_recursion_setting_changes_the_request_and_task_hash() -> None:
    task = get_task("minif2f")
    changed = get_task("minif2f", config_overrides={"task_settings": {"max_rec_depth": 4096}})

    assert "set_option maxRecDepth 4096\n" in changed.process_doc(DOC).question
    assert task.config.to_dict()["task_settings"] == {"max_rec_depth": 65536}
    assert compute_task_hash(task.config.to_dict()) != compute_task_hash(changed.config.to_dict())


def test_prompt_and_dataset_revision_are_part_of_task_identity() -> None:
    config = get_task("minif2f").config
    original_hash = compute_task_hash(config.to_dict())
    changed_prompt = replace(config, formatter=ChatFormatter(user_template="Prove:\n{question}"))
    changed_data = replace(config, data_source=replace(config.get_data_source(), revision="other"))

    assert compute_task_hash(changed_prompt.to_dict()) != original_hash
    assert compute_task_hash(changed_data.to_dict()) != original_hash


def test_task_extracts_the_submitted_file_without_repairing_it() -> None:
    task = get_task("minif2f")
    # Even a changed statement and sorry must reach the verifier unmodified.
    code = HEADER + "theorem example_identity : True := by sorry\n"
    output = LMOutput(text=f"Here is my proof.\n```lean4\n{code}```\n")

    assert task.extract_answer(output) == code
    assert output.text == f"Here is my proof.\n```lean4\n{code}```\n"
    assert (
        task.extract_answer(LMOutput(text="I could not solve this.")) == "I could not solve this."
    )


def test_extraction_policy_is_part_of_task_identity() -> None:
    config = get_task("minif2f").config

    assert config.to_dict()["answer_extractor"] == "extract_lean_code"
    assert compute_task_hash(config.to_dict()) != compute_task_hash(
        replace(config, answer_extractor=None).to_dict()
    )


@pytest.mark.parametrize("num_samples", [1, 4, 8, 16])
def test_sampled_variants_share_the_protocol_and_set_the_sample_budget(num_samples: int) -> None:
    base = get_task("minif2f").config
    config = get_task(f"minif2f:pass_at_{num_samples}").config

    assert config.sampling_params.num_samples == num_samples
    assert config.sampling_params.temperature == 0.6
    assert config.sampling_params.top_p == 0.95
    assert config.sampling_params.max_tokens is None
    assert [metric.name for metric in config.metrics] == [
        f"pass_at_{k}" for k in (1, 4, 8, 16) if k <= num_samples
    ]
    assert config.primary_metric.name == f"pass_at_{num_samples}"
    assert all(metric.scorer == LeanComparatorScorer() for metric in config.metrics)
    assert config.data_source == base.data_source
    assert config.answer_extractor == base.answer_extractor
    assert config.sandbox_env == base.sandbox_env
    assert config.task_settings == base.task_settings
    assert compute_task_hash(config.to_dict()) != compute_task_hash(base.to_dict())


@pytest.mark.anyio
@pytest.mark.parametrize("correct", [0, 1, 3, 16])
async def test_pass_at_k_scores_each_sample_once_and_saves_all_metrics(correct: int) -> None:
    task = get_task("minif2f:pass_at_16")
    instance = task.process_doc(DOC)
    response = Response(
        instance=instance,
        request=task.format_request(instance),
        outputs=[LMOutput(text=f"```lean4\n-- attempt {i}\n{STATEMENT}\n```") for i in range(16)],
    )
    env = AsyncMock(spec=StagingExecutionEnvironment)
    env.is_running = True
    # Put the successful samples last: lower-k metrics must use the whole pool.
    env.execute_with_files.side_effect = [
        ExecutionResult(
            True, json.dumps({"status": "accepted" if i >= 16 - correct else "rejected"})
        )
        for i in range(16)
    ]

    await task.score_responses([response], ScoringContext(execution_env=env))

    assert env.execute_with_files.await_count == 16
    expected = {
        f"pass_at_{k}": {
            "lean_comparator": pytest.approx(1 - math.comb(16 - correct, k) / math.comb(16, k))
        }
        for k in (1, 4, 8, 16)
    }
    assert task.compute_metrics([response]) == expected
    saved = build_predictions([response], task.config.metrics)[0]
    assert {name: saved["instance_metrics"][name] for name in expected} == expected
    assert len(saved["model_output"]) == 16
    assert [row["execution_result"]["status"] for row in saved["model_output"]] == [
        "accepted" if i >= 16 - correct else "rejected" for i in range(16)
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("outputs", "errors", "requested"),
    [(16, 15, 16), (16, 1, 16), (1, 0, 16), (15, 0, 16), (17, 0, 16), (0, 0, 16), (1, 0, 1)],
)
async def test_runner_withholds_incomplete_pass_at_k_scores(outputs, errors, requested) -> None:
    spec = "minif2f:pass_at_16"
    task = get_task(
        spec, config_overrides={"sampling_params": SamplingParams(num_samples=requested)}
    )
    instance = task.process_doc(DOC)
    tracker = TaskTracker(model_name="m", spec=spec, task=task, total_instances=1)
    result_queue: queue.Queue = queue.Queue()
    result_queue.put(
        ResultItem(
            model_name="m",
            task_id=spec,
            instance_idx=0,
            instance=instance,
            request=task.format_request(instance),
            outputs=[LMOutput(text=STATEMENT) for _ in range(outputs)],
        )
    )
    env = AsyncMock(spec=StagingExecutionEnvironment)
    env.is_running = True
    statuses = ["accepted"] * (outputs - errors) + ["error"] * errors
    env.execute_with_files.side_effect = [
        ExecutionResult(True, json.dumps({"status": status, "reason": "fixture verdict"}))
        for status in statuses
    ]

    results = await process_results(
        trackers={spec: tracker},
        result_queue=result_queue,
        workers=[],
        scoring_context=ScoringContext(execution_env=env),
        scoring_concurrency=1,
        total_tasks=1,
        total_instances=1,
        model_name="m",
        save_predictions=False,
        write_predictions_fn=None,
        save_requests=False,
        write_requests_fn=None,
        max_hard_failure_rate=0.0,
    )

    result = results[spec]
    assert result.error is not None
    assert result.failure_budget_exceeded
    assert result.instances_unscored == 1
    saved = result.predictions[0]
    assert not any(name.startswith("pass_at_") for name in saved["instance_metrics"])
    for output in saved["model_output"]:
        assert "sample_metrics" not in output
        assert output["scoring_errors"]["__response__"]["type"] == "ScoringIncompleteError"
    if errors:
        assert env.execute_with_files.await_count == outputs
        assert [row["execution_result"]["status"] for row in saved["model_output"]] == statuses
        assert saved["model_output"][-1]["scoring_errors"]["lean_comparator"]["message"]
    else:
        env.execute_with_files.assert_not_called()
