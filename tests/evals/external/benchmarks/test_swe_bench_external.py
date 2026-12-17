"""Tests for the SWE-bench Verified external evaluation."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from parameterized import parameterized

from olmo_eval.common.types.trajectory import AgentTrajectory
from olmo_eval.evals.external.benchmarks.swe_bench import eval as swe_eval
from olmo_eval.evals.external.benchmarks.swe_bench import grader as swe_grader
from olmo_eval.evals.external.benchmarks.swe_bench.loader import select_instances
from olmo_eval.evals.external.benchmarks.swe_bench.task import SWEBenchInstance
from olmo_eval.harness.sandbox.executor import ExecutionResult

EVAL_SCRIPT = """#!/bin/bash
set -uxo pipefail
cd /testbed
: '>>>>> Start Test Output'
pytest -rA tests/test_mod.py
: '>>>>> End Test Output'
"""

GOLD_PATCH = """diff --git a/mod.py b/mod.py
--- a/mod.py
+++ b/mod.py
@@ -1 +1 @@
-x = 1
+x = 2
"""


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "instance_id": "owner__repo-1",
        "repo": "owner/repo",
        "base_commit": "abc123",
        "problem_statement": "Fix the bug in mod.",
        "hints_text": "Look at mod.py.",
        "image": "swebench/sweb.eval.x86_64.owner_1776_repo-1:latest",
        "eval_script": EVAL_SCRIPT,
        "log_parser": "parse_log_pytest",
        "eval_type": "pass_and_fail",
        "version": "1.0",
        "FAIL_TO_PASS": json.dumps(["tests/test_mod.py::test_fixed"]),
        "PASS_TO_PASS": json.dumps(["tests/test_mod.py::test_kept"]),
        "patch": GOLD_PATCH,
        "difficulty": "<15 min fix",
    }
    row.update(overrides)
    return row


def _instance(**overrides: Any) -> SWEBenchInstance:
    return SWEBenchInstance.from_row(_row(**overrides))


def _log(fixed: str, kept: str = "PASSED") -> str:
    return (
        "+ : '>>>>> Start Test Output'\n"
        "+ pytest -rA tests/test_mod.py\n"
        "=== short test summary info ===\n"
        f"{fixed} tests/test_mod.py::test_fixed\n"
        f"{kept} tests/test_mod.py::test_kept\n"
        "+ SWEBENCH_TEST_EXIT_CODE=0\n"
        "+ : '>>>>> End Test Output'\n"
    )


class FakeExecutor:
    """Records commands and answers them from a list of (substring, result) rules."""

    def __init__(self, rules: list[tuple[str, ExecutionResult]]) -> None:
        self.rules = rules
        self.commands: list[str] = []
        self.files: dict[str, str] = {}

    async def execute_command(self, command: str, timeout: float | None = None, **_: Any):
        self.commands.append(command)
        for needle, result in self.rules:
            if needle in command:
                return result
        return ExecutionResult(success=True, output="", exit_code=0)

    async def write_files(self, files: dict[str, str], timeout: float | None = None) -> None:
        self.files.update(files)


def _ok(output: str = "") -> ExecutionResult:
    return ExecutionResult(success=True, output=output, exit_code=0)


def _fail(output: str = "") -> ExecutionResult:
    return ExecutionResult(success=False, output=output, exit_code=1)


class TestInstance(unittest.TestCase):
    def test_from_row_parses_json_test_lists(self) -> None:
        inst = _instance()
        self.assertEqual(inst.fail_to_pass, ("tests/test_mod.py::test_fixed",))
        self.assertEqual(inst.pass_to_pass, ("tests/test_mod.py::test_kept",))
        self.assertEqual(inst.gold_patch, GOLD_PATCH)

    def test_from_row_accepts_list_test_lists(self) -> None:
        inst = _instance(FAIL_TO_PASS=["a", "b"], PASS_TO_PASS=[])
        self.assertEqual(inst.fail_to_pass, ("a", "b"))
        self.assertEqual(inst.pass_to_pass, ())

    def test_to_swebench_dict_builds_upstream_test_spec(self) -> None:
        from swebench.harness.utils import make_test_spec

        spec = make_test_spec(_instance().to_swebench_dict())
        self.assertEqual(spec.instance_id, "owner__repo-1")
        self.assertEqual(spec.FAIL_TO_PASS, ["tests/test_mod.py::test_fixed"])
        self.assertIn("pytest -rA", spec.eval_script)


class TestImageSource(unittest.TestCase):
    def test_ghcr_and_dataset_sources(self) -> None:
        inst = _instance()
        self.assertEqual(
            inst.image_for("ghcr"),
            "ghcr.io/epoch-research/swe-bench.eval.x86_64.owner__repo-1:latest",
        )
        self.assertEqual(inst.image_for("dataset"), inst.image)
        with self.assertRaisesRegex(ValueError, "Unknown image source"):
            inst.image_for("quay")

    def test_args_default_to_ghcr_with_cleanup(self) -> None:
        args = swe_eval.SWEBenchArgs.from_dict({})
        self.assertEqual(args.image_source, "ghcr")
        self.assertTrue(args.cleanup_images)
        self.assertFalse(
            swe_eval.SWEBenchArgs.from_dict({"cleanup_images": "false"}).cleanup_images
        )


class TestSelectInstances(unittest.TestCase):
    def setUp(self) -> None:
        self.instances = [
            _instance(instance_id="a__a-1", repo="a/a", difficulty="<15 min fix"),
            _instance(instance_id="b__b-1", repo="b/b", difficulty="15 min - 1 hour"),
            _instance(instance_id="b__b-2", repo="b/b", difficulty="<15 min fix"),
        ]

    def test_filters_by_id_in_dataset_order(self) -> None:
        selected = select_instances(self.instances, instance_ids=["b__b-2", "a__a-1"])
        self.assertEqual([i.instance_id for i in selected], ["a__a-1", "b__b-2"])

    def test_filters_by_repo_and_limit(self) -> None:
        selected = select_instances(self.instances, repos=["b/b"], limit=1)
        self.assertEqual([i.instance_id for i in selected], ["b__b-1"])

    def test_unknown_id_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing__id"):
            select_instances(self.instances, instance_ids=["missing__id"])

    def test_filters_by_difficulty(self) -> None:
        selected = select_instances(self.instances, difficulties=["<15 min fix"])
        self.assertEqual([i.instance_id for i in selected], ["a__a-1", "b__b-2"])
        selected = select_instances(self.instances, repos=["b/b"], difficulties=["<15 min fix"])
        self.assertEqual([i.instance_id for i in selected], ["b__b-2"])

    def test_unknown_difficulty_raises(self) -> None:
        # A typo must not read as an empty bucket.
        with self.assertRaisesRegex(ValueError, "<15 min"):
            select_instances(self.instances, difficulties=["<15 min"])


class TestArgsAndPrompt(unittest.TestCase):
    def test_from_dict_parses_strings(self) -> None:
        args = swe_eval.SWEBenchArgs.from_dict(
            {
                "instance_ids": "a, b",
                "difficulties": "<15 min fix",
                "limit": "3",
                "oracle": "true",
                "max_concurrency": "8",
            }
        )
        self.assertEqual(args.instance_ids, ["a", "b"])
        self.assertEqual(args.difficulties, ["<15 min fix"])
        self.assertEqual(args.limit, 3)
        self.assertTrue(args.oracle)
        self.assertEqual(args.max_concurrency, 8)
        self.assertFalse(args.include_hints)

    def test_other_dataset_does_not_inherit_pinned_revision(self) -> None:
        args = swe_eval.SWEBenchArgs.from_dict({"dataset": "SWE-bench/SWE-bench_Lite"})
        self.assertIsNone(args.revision)
        args = swe_eval.SWEBenchArgs.from_dict({"dataset": "x/y", "revision": "abc"})
        self.assertEqual(args.revision, "abc")

    def test_from_dict_defaults(self) -> None:
        args = swe_eval.SWEBenchArgs.from_dict({})
        self.assertIsNone(args.instance_ids)
        self.assertIsNone(args.difficulties)
        self.assertIsNone(args.limit)
        self.assertEqual(args.revision, swe_eval.DATASET_REVISION)

    def test_from_dict_max_tool_output_chars(self) -> None:
        self.assertEqual(swe_eval.SWEBenchArgs.from_dict({}).max_tool_output_chars, 10000)
        args = swe_eval.SWEBenchArgs.from_dict({"max_tool_output_chars": "none"})
        self.assertIsNone(args.max_tool_output_chars)

    @parameterized.expand([("vanillux", 64), ("openai_agents", 100)])
    def test_max_turns_default_depends_on_scaffold(self, scaffold: str, expected: int) -> None:
        args = swe_eval.SWEBenchArgs.from_dict({"scaffold": scaffold})
        self.assertEqual(args.max_turns, expected)
        args = swe_eval.SWEBenchArgs.from_dict({"scaffold": scaffold, "max_turns": "7"})
        self.assertEqual(args.max_turns, 7)

    def test_default_scaffold_and_sampling(self) -> None:
        args = swe_eval.SWEBenchArgs.from_dict({})
        self.assertEqual(args.scaffold, "vanillux")
        params = args.sampling_params
        self.assertEqual((params.temperature, params.top_p, params.max_tokens), (0.7, 0.95, 16384))
        args = swe_eval.SWEBenchArgs.from_dict({"temperature": "0", "max_tokens": "512"})
        self.assertEqual(args.sampling_params.temperature, 0.0)
        self.assertEqual(args.sampling_params.max_tokens, 512)

    @parameterized.expand(
        [
            ("vllm", "This model's maximum context length is 40960 tokens.", True),
            ("openai", "Error code: 400 - context_length_exceeded", True),
            ("other", "Connection reset by peer", False),
        ]
    )
    def test_is_context_length_error(self, _name: str, message: str, expected: bool) -> None:
        self.assertEqual(swe_eval.is_context_length_error(RuntimeError(message)), expected)

    @parameterized.expand([(True,), (False,)])
    def test_build_prompt_hints(self, include_hints: bool) -> None:
        prompt = swe_eval.build_prompt(_instance(), include_hints=include_hints)
        self.assertIn("Fix the bug in mod.", prompt)
        self.assertIn("/testbed", prompt)
        self.assertEqual("Look at mod.py." in prompt, include_hints)

    @parameterized.expand([(True,), (False,)])
    def test_build_task_text_is_the_bare_issue(self, include_hints: bool) -> None:
        text = swe_eval.build_task_text(_instance(), include_hints=include_hints)
        self.assertTrue(text.startswith("Fix the bug in mod."))
        self.assertNotIn("submit()", text)
        self.assertEqual("Look at mod.py." in text, include_hints)

    @parameterized.expand([(True,), (False,)])
    def test_build_task_text_swesmith_frame(self, include_hints: bool) -> None:
        text = swe_eval.build_task_text(
            _instance(), include_hints=include_hints, task_frame="swesmith"
        )
        self.assertTrue(text.startswith("<uploaded_files>\n/testbed\n</uploaded_files>\n"))
        self.assertIn("<pr_description>\nFix the bug in mod.\n</pr_description>", text)
        self.assertTrue(text.endswith("it's fine if it's very long."))
        self.assertNotIn("submit()", text)
        self.assertEqual("Look at mod.py." in text, include_hints)
        if include_hints:
            self.assertIn(
                "</pr_description>\n\n<hints>\nLook at mod.py.\n</hints>\n\nCan you", text
            )
        else:
            self.assertIn("</pr_description>\n\nCan you help me", text)

    def test_build_task_text_rejects_unknown_frame(self) -> None:
        with self.assertRaises(ValueError):
            swe_eval.build_task_text(_instance(), task_frame="other")

    def test_task_frame_arg(self) -> None:
        self.assertEqual(swe_eval.SWEBenchArgs.from_dict({}).task_frame, "harbor")
        args = swe_eval.SWEBenchArgs.from_dict({"task_frame": "swesmith"})
        self.assertEqual(args.task_frame, "swesmith")


class TestMetrics(unittest.TestCase):
    def test_compute_metrics(self) -> None:
        results = [
            swe_eval.InstanceResult(
                instance_id="a",
                repo="a/a",
                difficulty="<15 min fix",
                grade=swe_grader.GradeResult(resolved=True, patch_applied=True, tests_ran=True),
            ),
            swe_eval.InstanceResult(
                instance_id="b",
                repo="b/b",
                difficulty="<15 min fix",
                grade=swe_grader.GradeResult(empty_patch=True),
                error="model_error: invalid tool arguments",
            ),
            swe_eval.InstanceResult(
                instance_id="c",
                repo="c/c",
                difficulty="<15 min fix",
                grade=swe_grader.GradeResult(empty_patch=True),
                error="agent_error: connection refused",
            ),
        ]
        metrics = swe_eval.compute_metrics(results)
        # The harness failure on "c" is left out of every rate but error_rate; the
        # model's own protocol error on "b" is scored as unresolved.
        self.assertEqual(next(iter(metrics)), "resolve_rate")
        self.assertEqual(metrics["resolve_rate"], 0.5)
        self.assertEqual(metrics["num_resolved"], 1.0)
        self.assertEqual(metrics["num_instances"], 3.0)
        self.assertEqual(metrics["num_measured"], 2.0)
        self.assertEqual(metrics["patch_apply_rate"], 0.5)
        self.assertEqual(metrics["tests_ran_rate"], 0.5)
        self.assertEqual(metrics["empty_patch_rate"], 0.5)
        self.assertEqual(metrics["num_errors"], 1.0)
        self.assertAlmostEqual(metrics["error_rate"], 1 / 3)
        self.assertEqual(metrics["resolve_rate_repo_a_a"], 1.0)
        self.assertNotIn("resolve_rate_repo_c_c", metrics)
        self.assertEqual(metrics["resolve_rate_difficulty__15_min_fix"], 0.5)

    def test_compute_metrics_empty(self) -> None:
        self.assertEqual(swe_eval.compute_metrics([])["resolve_rate"], 0.0)


class TestGradeLog(unittest.TestCase):
    @parameterized.expand(
        [
            ("resolved", "PASSED", "PASSED", True),
            ("fail_to_pass_still_fails", "FAILED", "PASSED", False),
            ("pass_to_pass_regressed", "PASSED", "FAILED", False),
        ]
    )
    def test_grade_log(self, _name: str, fixed: str, kept: str, expected: bool) -> None:
        resolved, parsed, status = swe_grader.grade_log(_instance(), GOLD_PATCH, _log(fixed, kept))
        self.assertTrue(parsed)
        self.assertEqual(resolved, expected)
        self.assertIn("FAIL_TO_PASS", status)

    def test_passing_log_from_failed_test_command_is_rejected(self) -> None:
        log = _log("PASSED") + ">>>>> Test Exit Code: 1\n"
        resolved, tests_ran, _ = swe_grader.grade_log(_instance(), GOLD_PATCH, log)
        self.assertFalse(resolved)
        self.assertFalse(tests_ran)

    def test_build_eval_script_records_test_exit_code(self) -> None:
        script = swe_grader.build_eval_script(_instance())
        lines = script.splitlines()
        end = next(i for i, line in enumerate(lines) if "End Test Output" in line)
        self.assertIn("SWEBENCH_TEST_EXIT_CODE=$?", lines[end - 1])
        self.assertIn(">>>>> Test Exit Code", lines[end + 1])

    def test_grade_log_without_markers_is_unparsed(self) -> None:
        resolved, parsed, _ = swe_grader.grade_log(_instance(), GOLD_PATCH, "no output")
        self.assertFalse(resolved)
        self.assertFalse(parsed)


class TestGradeInSandbox(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(swe_grader, "EVAL_POLL_INTERVAL", 0.01)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_status_check_errors_do_not_abandon_the_run(self) -> None:
        checks = iter([RuntimeError("poll timed out"), _fail(""), _ok("0\n")])

        class FlakyExecutor(FakeExecutor):
            async def execute_command(self, command: str, timeout: float | None = None, **_: Any):
                if "cat /tmp/eval_exit_code" in command:
                    self.commands.append(command)
                    result = next(checks)
                    if isinstance(result, Exception):
                        raise result
                    return result
                return await super().execute_command(command, timeout)

        executor = FlakyExecutor([("cat /tmp/eval_output.log", _ok(_log("PASSED")))])
        grade = asyncio.run(
            swe_grader.grade_in_sandbox(executor, _instance(), GOLD_PATCH, timeout=60)  # type: ignore[arg-type]
        )
        self.assertTrue(grade.resolved)
        self.assertEqual(sum("cat /tmp/eval_exit_code" in c for c in executor.commands), 3)
        start = next(c for c in executor.commands if "setsid nohup" in c)
        self.assertIn("/bin/bash /eval.sh > /tmp/eval_output.log", start)

    def test_resolved_patch(self) -> None:
        executor = FakeExecutor(
            [
                ("git apply --verbose /tmp", _ok("Applied")),
                ("cat /tmp/eval_exit_code", _ok("0\n")),
                ("cat /tmp/eval_output.log", _ok(_log("PASSED"))),
            ]
        )
        grade = asyncio.run(
            swe_grader.grade_in_sandbox(executor, _instance(), GOLD_PATCH, timeout=60)  # type: ignore[arg-type]
        )
        self.assertTrue(grade.resolved)
        self.assertTrue(grade.patch_applied)
        self.assertTrue(grade.tests_ran)
        self.assertIsNone(grade.error)
        self.assertEqual(executor.files["/tmp/patch.diff"], GOLD_PATCH)
        self.assertIn("pytest -rA tests/test_mod.py", executor.files["/eval.sh"])
        self.assertIn(">>>>> Test Exit Code", executor.files["/eval.sh"])

    def test_falls_back_to_lenient_apply(self) -> None:
        executor = FakeExecutor(
            [
                ("--3way", _ok("Applied")),
                ("git apply --verbose /tmp", _fail("conflict")),
                ("cat /tmp/eval_exit_code", _ok("0\n")),
                ("cat /tmp/eval_output.log", _ok(_log("PASSED"))),
            ]
        )
        grade = asyncio.run(
            swe_grader.grade_in_sandbox(executor, _instance(), GOLD_PATCH, timeout=60)  # type: ignore[arg-type]
        )
        self.assertTrue(grade.resolved)
        self.assertTrue(any("git checkout -- ." in c for c in executor.commands))

    def test_unappliable_patch(self) -> None:
        executor = FakeExecutor(
            [
                ("git apply --check --reverse", _fail()),
                ("git apply", _fail("does not apply")),
                ("patch --batch", _fail("does not apply")),
            ]
        )
        grade = asyncio.run(
            swe_grader.grade_in_sandbox(executor, _instance(), GOLD_PATCH, timeout=60)  # type: ignore[arg-type]
        )
        self.assertFalse(grade.resolved)
        self.assertEqual(grade.error, "patch_apply_failed")
        self.assertFalse(any("/eval.sh" in c for c in executor.commands))

    def test_eval_timeout(self) -> None:
        executor = FakeExecutor([("cat /tmp/eval_exit_code", _fail("No such file"))])
        grade = asyncio.run(
            swe_grader.grade_in_sandbox(executor, _instance(), GOLD_PATCH, timeout=0.05)  # type: ignore[arg-type]
        )
        self.assertEqual(grade.error, "eval_timeout")
        self.assertTrue(any("pkill -f /eval.sh" in c for c in executor.commands))
        self.assertTrue(grade.patch_applied)
        self.assertFalse(grade.resolved)

    def test_unreadable_test_log_is_applied_but_not_run(self) -> None:
        executor = FakeExecutor(
            [
                ("cat /tmp/eval_exit_code", _ok("2\n")),
                ("cat /tmp/eval_output.log", _ok("ImportError: cannot import name")),
            ]
        )
        grade = asyncio.run(
            swe_grader.grade_in_sandbox(executor, _instance(), GOLD_PATCH, timeout=60)  # type: ignore[arg-type]
        )
        self.assertTrue(grade.patch_applied)
        self.assertFalse(grade.tests_ran)
        self.assertEqual(grade.error, "test_log_unparsed")

    def test_empty_patch_is_not_run(self) -> None:
        executor = FakeExecutor([])
        grade = asyncio.run(
            swe_grader.grade_in_sandbox(executor, _instance(), "  \n", timeout=60)  # type: ignore[arg-type]
        )
        self.assertTrue(grade.empty_patch)
        self.assertEqual(executor.commands, [])


class TestExtractPatch(unittest.TestCase):
    def test_extract_patch_diffs_against_baseline(self) -> None:
        executor = FakeExecutor([("cat /tmp/_model.patch", _ok(GOLD_PATCH.rstrip("\n")))])
        patch = asyncio.run(swe_grader.extract_patch(executor, "tree123"))  # type: ignore[arg-type]
        self.assertEqual(patch, GOLD_PATCH)
        self.assertIn("GIT_INDEX_FILE=/tmp/_extract.index", executor.commands[0])
        self.assertIn("git diff --cached --binary tree123", executor.commands[0])

    def test_snapshot_returns_tree_hash(self) -> None:
        executor = FakeExecutor([("git write-tree", _ok("warning: CRLF\n8ef914fe\n"))])
        tree = asyncio.run(swe_grader.snapshot_worktree(executor))  # type: ignore[arg-type]
        self.assertEqual(tree, "8ef914fe")
        self.assertIn("GIT_INDEX_FILE=/tmp/_snapshot.index", executor.commands[0])

    def test_snapshot_failure_raises(self) -> None:
        executor = FakeExecutor([("git write-tree", _fail("fatal: not a git repository"))])
        with self.assertRaisesRegex(RuntimeError, "not a git repository"):
            asyncio.run(swe_grader.snapshot_worktree(executor))  # type: ignore[arg-type]

    def test_extract_patch_raises_when_patch_cannot_be_read(self) -> None:
        executor = FakeExecutor([("cat /tmp/_model.patch", _fail("No such file"))])
        with self.assertRaisesRegex(RuntimeError, "No such file"):
            asyncio.run(swe_grader.extract_patch(executor, "tree123"))  # type: ignore[arg-type]

    def test_extract_patch_raises_on_git_failure(self) -> None:
        executor = FakeExecutor([("git add -A", _fail("not a git repository"))])
        with self.assertRaisesRegex(RuntimeError, "not a git repository"):
            asyncio.run(swe_grader.extract_patch(executor, "abc123"))  # type: ignore[arg-type]


class TestExecuteOracle(unittest.TestCase):
    def test_oracle_grades_gold_patch_and_writes_outputs(self) -> None:
        instances = [_instance(), _instance(instance_id="owner__repo-2", patch="")]
        graded: list[str] = []

        async def fake_grade(executor: Any, instance: SWEBenchInstance, patch: str, timeout: float):
            graded.append(instance.instance_id)
            return swe_grader.GradeResult(resolved=True, patch_applied=True)

        manager = mock.MagicMock()
        manager.start = mock.AsyncMock()
        manager.stop = mock.AsyncMock()
        provider = mock.MagicMock(model_name="test-model")

        with (
            mock.patch.object(swe_eval, "load_instances", return_value=instances),
            mock.patch.object(swe_eval, "grade_in_sandbox", side_effect=fake_grade),
            mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image") as remove,
            mock.patch(
                "olmo_eval.harness.sandbox.image.get_swerex_image", return_value="derived:latest"
            ),
            mock.patch("olmo_eval.harness.sandbox.SandboxManager", return_value=manager),
            tempfile.TemporaryDirectory() as tmp,
        ):
            result = asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval().execute(
                    provider, {"oracle": True}, output_dir=tmp, container_runtime="docker"
                )
            )
            details = json.loads((Path(tmp) / "swe_bench_verified_instances.json").read_text())
            predictions = (Path(tmp) / "swe_bench_verified_predictions.jsonl").read_text()

        self.assertTrue(result.success)
        self.assertEqual(graded, ["owner__repo-1"])
        self.assertEqual(
            sorted(c.args[0] for c in remove.call_args_list),
            [
                "ghcr.io/epoch-research/swe-bench.eval.x86_64.owner__repo-1:latest",
                "ghcr.io/epoch-research/swe-bench.eval.x86_64.owner__repo-2:latest",
            ],
        )
        self.assertEqual(result.metrics["resolve_rate"], 0.5)
        self.assertEqual(result.metrics["empty_patch_rate"], 0.5)
        self.assertEqual(len(details), 2)
        self.assertEqual(len(predictions.splitlines()), 2)
        self.assertEqual(result.predictions[0]["model_patch"], GOLD_PATCH)  # type: ignore[index]
        self.assertNotIn("agent_duration", result.predictions[0]["instance_metrics"])  # type: ignore[index]
        self.assertEqual(result.metadata["swebench_version"], "5.0.2")
        self.assertTrue(result.metadata["oracle"])

    def test_run_where_every_instance_errors_is_not_a_success(self) -> None:
        provider = mock.MagicMock(model_name="test-model")
        with (
            mock.patch.object(swe_eval, "load_instances", return_value=[_instance()]),
            mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image"),
            mock.patch(
                "olmo_eval.harness.sandbox.image.get_swerex_image",
                side_effect=RuntimeError("toomanyrequests"),
            ),
        ):
            result = asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval().execute(provider, {"oracle": True})
            )
        self.assertFalse(result.success)
        self.assertEqual(
            result.error,
            "All 1 instances hit a harness or infrastructure failure. "
            "First failure: image_error: toomanyrequests",
        )
        self.assertEqual(result.metrics["error_rate"], 1.0)

    def _execute_with_one_provider_failure(
        self, args: dict[str, Any], output_dir: str | None = None
    ) -> Any:
        """Run an agent on four instances, one of which loses its model server."""
        instances = [_instance(instance_id=f"owner__repo-{i}") for i in range(4)]
        manager = mock.MagicMock()
        manager.start = mock.AsyncMock()
        manager.stop = mock.AsyncMock()
        grade = swe_grader.GradeResult(resolved=True, patch_applied=True, tests_ran=True)

        async def fake_agent(
            _self: Any, _manager: Any, instance: SWEBenchInstance, *_: Any, **__: Any
        ) -> None:
            if instance.instance_id == "owner__repo-3":
                raise RuntimeError("connection refused")

        with (
            mock.patch.object(swe_eval, "load_instances", return_value=instances),
            mock.patch("olmo_eval.harness.scaffolds.validate_scaffold"),
            mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image"),
            mock.patch(
                "olmo_eval.harness.sandbox.image.get_swerex_image", return_value="derived:latest"
            ),
            mock.patch("olmo_eval.harness.sandbox.SandboxManager", return_value=manager),
            mock.patch.object(swe_eval.SWEBenchVerifiedExternalEval, "_run_agent", fake_agent),
            mock.patch.object(swe_eval, "snapshot_worktree", mock.AsyncMock(return_value="tree")),
            mock.patch.object(swe_eval, "extract_patch", mock.AsyncMock(return_value=GOLD_PATCH)),
            mock.patch.object(swe_eval, "grade_in_sandbox", mock.AsyncMock(return_value=grade)),
        ):
            return asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval().execute(
                    mock.MagicMock(model_name="test-model"), args, output_dir=output_dir
                )
            )

    def test_harness_failure_above_the_budget_fails_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = self._execute_with_one_provider_failure({}, output_dir=tmp)
            details = json.loads((Path(tmp) / "swe_bench_verified_instances.json").read_text())
        self.assertFalse(result.success)
        self.assertIn("1 of 4 instances (25.0%)", result.error or "")
        self.assertIn("agent_error: connection refused", result.error or "")
        # The failed instance is not scored, even though its partial patch resolved.
        self.assertEqual(result.metrics["resolve_rate"], 1.0)
        self.assertEqual(result.metrics["num_errors"], 1.0)
        failed = next(p for p in result.predictions if p["native_id"] == "owner__repo-3")
        self.assertIsNone(failed["instance_metrics"]["resolved"]["external"])
        saved = next(d for d in details if d["instance_id"] == "owner__repo-3")
        self.assertIsNone(saved["resolved"])
        self.assertIsNone(saved["patch_applied"])
        self.assertTrue(next(d for d in details if d["instance_id"] == "owner__repo-0")["resolved"])

    def test_harness_failure_within_the_budget_is_a_success(self) -> None:
        result = self._execute_with_one_provider_failure({"max_error_rate": "0.25"})
        self.assertTrue(result.success)
        self.assertIsNone(result.error)
        self.assertEqual(result.metrics["resolve_rate"], 1.0)
        self.assertEqual(result.metrics["num_measured"], 3.0)

    def test_unknown_image_source_is_error(self) -> None:
        provider = mock.MagicMock(model_name="test-model")
        with mock.patch.object(swe_eval, "load_instances", return_value=[_instance()]):
            result = asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval().execute(
                    provider, {"oracle": True, "image_source": "quay"}
                )
            )
        self.assertFalse(result.success)
        self.assertIn("quay", result.error or "")

    def test_no_instances_is_error(self) -> None:
        provider = mock.MagicMock(model_name="test-model")
        with mock.patch.object(swe_eval, "load_instances", return_value=[]):
            result = asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval().execute(provider, {"oracle": True})
            )
        self.assertFalse(result.success)


class TestRunInstanceAgent(unittest.TestCase):
    def _run(
        self, agent_error: Any, start_error: Exception | None = None
    ) -> swe_eval.InstanceResult:
        manager = mock.MagicMock()
        manager.start = mock.AsyncMock(side_effect=start_error)
        manager.stop = mock.AsyncMock()
        grade = swe_grader.GradeResult(resolved=False, patch_applied=True)
        with (
            mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image"),
            mock.patch(
                "olmo_eval.harness.sandbox.image.get_swerex_image", return_value="derived:latest"
            ),
            mock.patch("olmo_eval.harness.sandbox.SandboxManager", return_value=manager),
            mock.patch.object(
                swe_eval.SWEBenchVerifiedExternalEval,
                "_run_agent",
                mock.AsyncMock(side_effect=agent_error),
            ),
            mock.patch.object(swe_eval, "snapshot_worktree", mock.AsyncMock(return_value="tree")),
            mock.patch.object(swe_eval, "extract_patch", mock.AsyncMock(return_value=GOLD_PATCH)),
            mock.patch.object(swe_eval, "grade_in_sandbox", mock.AsyncMock(return_value=grade)),
        ):
            return asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval()._run_instance(
                    _instance(),
                    mock.MagicMock(),
                    swe_eval.SWEBenchArgs(),
                    "docker",
                )
            )

    def test_agent_timeout_still_grades_partial_patch(self) -> None:
        result = self._run(TimeoutError())
        self.assertEqual(result.completion_reason, "agent_timeout")
        self.assertIsNone(result.error)
        self.assertEqual(result.patch, GOLD_PATCH)

    def test_a_cut_off_agent_still_logs_the_replies_it_got(self) -> None:
        async def cut_off(*_: Any, progress: Any) -> None:
            progress.steps = 1
            progress.timing.append({"step": 1, "completion_tokens": 9, "finish_reason": "length"})
            progress.in_flight = True
            raise TimeoutError

        result = self._run(cut_off)
        self.assertEqual(result.completion_reason, "agent_timeout")
        self.assertEqual(result.patch, GOLD_PATCH)
        meta = result.trajectory.metadata
        self.assertTrue(meta["partial"])
        self.assertTrue(meta["in_flight_request"])
        self.assertEqual(meta["steps"], 1)
        self.assertEqual(meta["timing"][0]["completion_tokens"], 9)

    def test_a_failed_agent_run_still_logs_the_replies_it_got(self) -> None:
        async def failing(*_: Any, progress: Any) -> None:
            progress.steps = 2
            progress.timing.extend({"step": i, "completion_tokens": 4} for i in (1, 2))
            raise RuntimeError("boom")

        result = self._run(failing)
        self.assertEqual(result.error, "agent_error: boom")
        meta = result.trajectory.metadata
        self.assertTrue(meta["partial"])
        self.assertFalse(meta["in_flight_request"])
        self.assertEqual(meta["steps"], 2)

    def test_an_agent_cut_off_on_its_first_request_still_logs_it(self) -> None:
        async def stuck(*_: Any, progress: Any) -> None:
            progress.in_flight = True
            raise TimeoutError

        result = self._run(stuck)
        self.assertEqual(result.completion_reason, "agent_timeout")
        meta = result.trajectory.metadata
        self.assertTrue(meta["partial"])
        self.assertTrue(meta["in_flight_request"])
        self.assertEqual(meta["steps"], 0)

    def test_an_agent_that_fails_on_its_first_request_still_logs_it(self) -> None:
        async def failing(*_: Any, progress: Any) -> None:
            progress.in_flight = True
            raise RuntimeError("server gone")

        result = self._run(failing)
        self.assertEqual(result.error, "agent_error: server gone")
        meta = result.trajectory.metadata
        self.assertTrue(meta["partial"])
        self.assertTrue(meta["in_flight_request"])

    def test_a_sandbox_that_fails_to_start_logs_no_partial_trajectory(self) -> None:
        run_agent = mock.AsyncMock()
        result = self._run(run_agent, start_error=RuntimeError("no container"))
        run_agent.assert_not_awaited()
        self.assertEqual(result.error, "sandbox_error: no container")
        self.assertEqual(result.trajectory, AgentTrajectory(turns=()))

    def test_context_overflow_still_grades_partial_patch(self) -> None:
        result = self._run(RuntimeError("maximum context length is 40960 tokens"))
        self.assertEqual(result.completion_reason, "context_exceeded")
        self.assertIsNone(result.error)
        self.assertEqual(result.patch, GOLD_PATCH)
        self.assertTrue(result.grade.patch_applied)

    def test_grading_failure_overrides_an_earlier_model_error(self) -> None:
        async def model_error(*args: Any, **_: Any) -> None:
            args[-1].error = "model_error: refusal"

        manager = mock.MagicMock()
        manager.start = mock.AsyncMock()
        manager.stop = mock.AsyncMock()
        with (
            mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image"),
            mock.patch(
                "olmo_eval.harness.sandbox.image.get_swerex_image", return_value="derived:latest"
            ),
            mock.patch("olmo_eval.harness.sandbox.SandboxManager", return_value=manager),
            mock.patch.object(swe_eval.SWEBenchVerifiedExternalEval, "_run_agent", model_error),
            mock.patch.object(swe_eval, "snapshot_worktree", mock.AsyncMock(return_value="tree")),
            mock.patch.object(swe_eval, "extract_patch", mock.AsyncMock(return_value=GOLD_PATCH)),
            mock.patch.object(
                swe_eval, "grade_in_sandbox", mock.AsyncMock(side_effect=RuntimeError("lost"))
            ),
        ):
            result = asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval()._run_instance(
                    _instance(), mock.MagicMock(), swe_eval.SWEBenchArgs(), "docker"
                )
            )
        self.assertEqual(result.error, "grading_error: lost (after model_error: refusal)")
        self.assertTrue(result.harness_failed)

    def test_other_agent_failure_is_recorded_as_error(self) -> None:
        result = self._run(RuntimeError("connection reset"))
        self.assertEqual(result.error, "agent_error: connection reset")
        self.assertTrue(result.grade.patch_applied)


def _oracle_patches(graded: list[str]) -> list[Any]:
    """Patches that run oracle-mode instances without containers, recording graded IDs."""

    async def fake_grade(executor: Any, instance: SWEBenchInstance, patch: str, timeout: float):
        graded.append(instance.instance_id)
        return swe_grader.GradeResult(resolved=True, patch_applied=True, tests_ran=True)

    manager = mock.MagicMock()
    manager.start = mock.AsyncMock()
    manager.stop = mock.AsyncMock()
    return [
        mock.patch.object(swe_eval, "grade_in_sandbox", side_effect=fake_grade),
        mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image"),
        mock.patch(
            "olmo_eval.harness.sandbox.image.get_swerex_image", return_value="derived:latest"
        ),
        mock.patch("olmo_eval.harness.sandbox.SandboxManager", return_value=manager),
    ]


class TestProgressAndResume(unittest.TestCase):
    def setUp(self) -> None:
        self.instances = [_instance(instance_id=f"owner__repo-{i}") for i in range(3)]
        self.provider = mock.MagicMock(model_name="test-model")

    def _execute(self, args: dict[str, Any], output_dir: str, graded: list[str]):
        patches = [
            mock.patch.object(swe_eval, "load_instances", return_value=self.instances),
            *_oracle_patches(graded),
        ]
        for p in patches:
            p.start()
        try:
            return asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval().execute(
                    self.provider, {"oracle": True, **args}, output_dir=output_dir
                )
            )
        finally:
            for p in patches:
                p.stop()

    def test_record_round_trip(self) -> None:
        result = swe_eval.InstanceResult(
            instance_id="a",
            repo="a/a",
            difficulty="<15 min fix",
            patch=GOLD_PATCH,
            grade=swe_grader.GradeResult(resolved=True, patch_applied=True, tests_ran=True),
            completion_reason="submitted",
            agent_duration=1.5,
            error=None,
        )
        restored = swe_eval.InstanceResult.from_record(json.loads(json.dumps(result.to_record())))
        self.assertEqual(restored, result)

    def test_each_instance_is_recorded_as_it_finishes(self) -> None:
        graded: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            self._execute({}, tmp, graded)
            lines = (Path(tmp) / "swe_bench_verified_progress.jsonl").read_text().splitlines()
        self.assertEqual(
            sorted(json.loads(line)["instance_id"] for line in lines),
            ["owner__repo-0", "owner__repo-1", "owner__repo-2"],
        )

    def test_resume_rejects_incompatible_runs_before_overwriting_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._execute({}, tmp, [])
            path = Path(tmp) / "swe_bench_verified_progress.jsonl"
            original = path.read_bytes()
            for model, overrides in [
                ("other-model", {"oracle": False}),
                ("other-model", {}),
                ("test-model", {"oracle": False}),
                ("test-model", {"revision": "other"}),
                ("test-model", {"max_turns": 3}),
                ("test-model", {"temperature": 0.0}),
                ("test-model", {"eval_timeout": 30}),
                ("test-model", {"image_source": "dataset"}),
            ]:
                with self.subTest(model=model, overrides=overrides):
                    self.provider.model_name = model
                    with (
                        mock.patch.object(
                            swe_eval.SWEBenchVerifiedExternalEval, "_run_instance"
                        ) as run,
                        self.assertRaisesRegex(ValueError, "Incompatible.*progress"),
                    ):
                        self._execute({"resume_from": str(path), **overrides}, tmp, [])
                    run.assert_not_awaited()
                    self.assertEqual(path.read_bytes(), original)

    def test_resume_rejects_changed_instance_with_same_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._execute({"dataset": "custom"}, tmp, [])
            path = Path(tmp) / "swe_bench_verified_progress.jsonl"
            self.instances[1] = dataclasses.replace(self.instances[1], base_commit="new")
            with self.assertRaisesRegex(ValueError, "owner__repo-1"):
                self._execute({"dataset": "custom", "resume_from": str(path)}, tmp, [])

    def test_resume_rejects_legacy_record_even_after_compatible_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._execute({}, tmp, [])
            path = Path(tmp) / "swe_bench_verified_progress.jsonl"
            legacy = swe_eval.InstanceResult("owner__repo-1", "owner/repo", "<15 min fix")
            with path.open("a") as f:
                f.write(json.dumps(legacy.to_record()) + "\n")
            with self.assertRaisesRegex(ValueError, "Incompatible.*progress"):
                self._execute({"resume_from": str(path)}, tmp, [])

    def test_resume_skips_finished_instances_and_keeps_their_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            done = swe_eval.InstanceResult(
                instance_id="owner__repo-1",
                repo="owner/repo",
                difficulty="<15 min fix",
                patch=GOLD_PATCH,
                grade=swe_grader.GradeResult(resolved=False, patch_applied=True, tests_ran=True),
                completion_reason="submitted",
            )
            with mock.patch.object(
                swe_eval.SWEBenchVerifiedExternalEval, "_run_instance", return_value=done
            ):
                self._execute({"instance_ids": [done.instance_id], "max_turns": "64"}, tmp, [])
            earlier = Path(tmp) / "swe_bench_verified_progress.jsonl"
            # The truncated second line mimics a job killed mid-write.
            with earlier.open("a") as f:
                f.write('{"instance_id": "owner__re')
            graded: list[str] = []
            out = Path(tmp) / "out"
            result = self._execute(
                {"resume_from": str(earlier), "max_concurrency": 1}, str(out), graded
            )
            progress = (out / "swe_bench_verified_progress.jsonl").read_text().splitlines()
            # Carried-over records must remain resumable too.
            again = self._execute({"resume_from": str(out / earlier.name)}, str(out), graded)
            self.assertEqual(again.metrics, result.metrics)

        self.assertEqual(sorted(graded), ["owner__repo-0", "owner__repo-2"])
        self.assertEqual(result.metrics["num_instances"], 3.0)
        self.assertEqual(result.metrics["num_resolved"], 2.0)
        self.assertEqual(len(progress), 3)

    def test_resume_reruns_instances_the_harness_failed(self) -> None:
        def record(instance_id: str, error: str) -> swe_eval.InstanceResult:
            return swe_eval.InstanceResult(
                instance_id=instance_id,
                repo="owner/repo",
                difficulty="<15 min fix",
                grade=swe_grader.GradeResult(empty_patch=True),
                completion_reason="complete",
                error=error,
            )

        with tempfile.TemporaryDirectory() as tmp:
            earlier = Path(tmp) / "swe_bench_verified_progress.jsonl"
            results = [
                record("owner__repo-0", "image_timeout: pull stalled"),
                record("owner__repo-1", "model_error: invalid tool arguments"),
            ]
            with mock.patch.object(
                swe_eval.SWEBenchVerifiedExternalEval, "_run_instance", side_effect=results
            ):
                self._execute({"limit": 2, "image_timeout": 5}, tmp, [])
            graded: list[str] = []
            result = self._execute({"resume_from": str(earlier)}, str(Path(tmp) / "out"), graded)

        # The image timeout runs again; the model's own error stays a scored result.
        self.assertEqual(sorted(graded), ["owner__repo-0", "owner__repo-2"])
        self.assertTrue(result.success)
        self.assertEqual(result.metrics["num_errors"], 0.0)
        self.assertEqual(result.metrics["num_resolved"], 2.0)
        self.assertAlmostEqual(result.metrics["resolve_rate"], 2 / 3)


class TestImageTimeout(unittest.TestCase):
    def test_image_timeout_is_an_unresolved_error_and_skips_the_agent(self) -> None:
        run_agent = mock.AsyncMock()
        with (
            mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image") as remove,
            mock.patch(
                "olmo_eval.harness.sandbox.image.get_swerex_image",
                side_effect=TimeoutError("Resolving swerex image exceeded 900s"),
            ) as get_image,
            mock.patch.object(swe_eval.SWEBenchVerifiedExternalEval, "_run_agent", run_agent),
        ):
            result = asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval()._run_instance(
                    _instance(), mock.MagicMock(), swe_eval.SWEBenchArgs(), "docker"
                )
            )
        self.assertEqual(result.completion_reason, "image_timeout")
        self.assertTrue((result.error or "").startswith("image_timeout"))
        self.assertFalse(result.resolved)
        run_agent.assert_not_awaited()
        self.assertEqual(get_image.call_args.kwargs["timeout"], 900.0)
        # The agent never started, so the instance logs no partial trajectory.
        self.assertEqual(result.trajectory, AgentTrajectory(turns=()))
        remove.assert_called_once()


class TestSubmit(unittest.TestCase):
    def _trajectory(self, *names: str) -> Any:
        from olmo_eval.common.types.tools import Function, ToolCall
        from olmo_eval.common.types.trajectory import AgentTrajectory, AgentTurn

        turns = tuple(
            AgentTurn(
                role="assistant",
                tool_calls=(ToolCall(id=n, function=Function(name=n, arguments="{}")),),
            )
            for n in names
        )
        return AgentTrajectory(turns=turns)

    def test_called_tool(self) -> None:
        self.assertTrue(
            swe_eval.called_tool(self._trajectory("execute_bash_session", "submit"), "submit")
        )
        self.assertFalse(swe_eval.called_tool(self._trajectory("execute_bash_session"), "submit"))

    @parameterized.expand([(True, ("submit",)), (False, None)])
    def test_stop_on_submit_reaches_the_scaffold(self, stop: bool, expected: Any) -> None:
        from olmo_eval.common.types import LMOutput
        from olmo_eval.harness.result import HarnessResult

        scaffold = mock.MagicMock()
        scaffold.run = mock.AsyncMock(
            return_value=HarnessResult(
                final_output=LMOutput(text="Task submitted successfully."),
                trajectory=self._trajectory("submit"),
                max_turns_reached=False,
            )
        )
        executor = mock.MagicMock()
        executor.execute_in_session = mock.AsyncMock(return_value=ExecutionResult(success=True))
        manager = mock.MagicMock()
        manager.get_executor.return_value = executor
        result = swe_eval.InstanceResult(instance_id="a", repo="a/a", difficulty="x")
        with mock.patch("olmo_eval.harness.scaffolds.get_scaffold", return_value=scaffold):
            asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval()._run_agent(
                    manager,
                    _instance(),
                    mock.MagicMock(),
                    swe_eval.SWEBenchArgs(scaffold="openai_agents", stop_on_submit=stop),
                    result,
                )
            )
        self.assertEqual(scaffold.run.call_args.kwargs["stop_at_tools"], expected)
        self.assertEqual(result.completion_reason, "submitted")


class TestVanilluxAgent(unittest.TestCase):
    def _run_agent(
        self, metadata: dict[str, Any], error: str | None = None, **args: Any
    ) -> tuple[mock.MagicMock, swe_eval.InstanceResult]:
        from olmo_eval.common.types import LMOutput
        from olmo_eval.harness.result import HarnessResult

        scaffold = mock.MagicMock()
        scaffold.run = mock.AsyncMock(
            return_value=HarnessResult(
                final_output=LMOutput(text=""),
                max_turns_reached=metadata.get("completion_reason") == "max_steps",
                error=error,
                metadata=metadata,
            )
        )
        executor = mock.MagicMock()
        executor.execute_in_session = mock.AsyncMock(return_value=ExecutionResult(success=True))
        manager = mock.MagicMock()
        manager.get_executor.return_value = executor
        result = swe_eval.InstanceResult(instance_id="a", repo="a/a", difficulty="x")
        with mock.patch("olmo_eval.harness.scaffolds.get_scaffold", return_value=scaffold):
            asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval()._run_agent(
                    manager, _instance(), mock.MagicMock(), swe_eval.SWEBenchArgs(**args), result
                )
            )
        return scaffold, result

    def test_passes_bash_tool_task_text_and_sampling(self) -> None:
        scaffold, _ = self._run_agent(
            {"completion_reason": "submitted"}, agent_timeout=900.0, temperature=0.5
        )
        provider, config, request = scaffold.run.call_args.args
        kwargs = scaffold.run.call_args.kwargs
        self.assertEqual([t.name for t in config.tools], ["bash"])
        self.assertIsNone(config.system_prompt)
        self.assertEqual(config.max_turns, 64)
        self.assertEqual(config.scaffold_kwargs["agent_timeout"], 900.0)
        self.assertEqual(config.scaffold_kwargs["max_format_errors"], 64)
        self.assertEqual(request.messages[0]["content"], "Fix the bug in mod.")
        self.assertEqual(kwargs["sampling_params"].temperature, 0.5)
        self.assertNotIn("stop_at_tools", kwargs)
        self.assertNotIn("enable_compaction", kwargs)

    def test_openai_agents_keeps_its_prompt_and_server_sampling(self) -> None:
        scaffold, _ = self._run_agent({}, scaffold="openai_agents")
        _, config, request = scaffold.run.call_args.args
        self.assertEqual([t.name for t in config.tools], ["execute_bash_session", "submit"])
        self.assertEqual(config.system_prompt, swe_eval.SYSTEM_PROMPT)
        self.assertIn("<issue_description>", request.messages[0]["content"])
        self.assertIsNone(scaffold.run.call_args.kwargs["sampling_params"])

    @parameterized.expand(
        [
            ("submitted", "submitted"),
            ("max_steps", "max_turns"),
            ("timeout", "agent_timeout"),
            ("context_overflow", "context_exceeded"),
            ("format_errors", "format_errors"),
        ]
    )
    def test_completion_reason(self, reported: str, expected: str) -> None:
        _, result = self._run_agent({"completion_reason": reported})
        self.assertEqual(result.completion_reason, expected)
        self.assertIsNone(result.error)

    def test_provider_failure_is_an_error(self) -> None:
        _, result = self._run_agent({"completion_reason": "error"}, error="server down")
        self.assertEqual(result.error, "agent_error: server down")
        self.assertTrue(result.harness_failed)

    def test_model_protocol_error_is_scored(self) -> None:
        # openai_agents reports a ModelBehaviorError or refusal without a completion reason.
        _, result = self._run_agent({}, error="bad tool arguments", scaffold="openai_agents")
        self.assertEqual(result.error, "model_error: bad tool arguments")
        self.assertFalse(result.harness_failed)

    def test_unsupported_scaffold_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported scaffold"):
            asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval().execute(
                    mock.MagicMock(), {"scaffold": "react"}
                )
            )

    @parameterized.expand([("vanillux", "submitted"), ("openai_agents", "agent_timeout")])
    def test_vanillux_gets_a_grace_period_past_the_agent_timeout(
        self, scaffold: str, expected: str
    ) -> None:
        async def slow_agent(*_args: Any, **_: Any) -> None:
            await asyncio.sleep(0.3)
            _args[-1].completion_reason = "submitted"

        manager = mock.MagicMock()
        manager.start = mock.AsyncMock()
        manager.stop = mock.AsyncMock()
        with (
            mock.patch.object(swe_eval, "AGENT_TIMEOUT_GRACE", 5.0),
            mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image"),
            mock.patch(
                "olmo_eval.harness.sandbox.image.get_swerex_image", return_value="derived:latest"
            ),
            mock.patch("olmo_eval.harness.sandbox.SandboxManager", return_value=manager),
            mock.patch.object(swe_eval.SWEBenchVerifiedExternalEval, "_run_agent", slow_agent),
            mock.patch.object(swe_eval, "snapshot_worktree", mock.AsyncMock(return_value="tree")),
            mock.patch.object(swe_eval, "extract_patch", mock.AsyncMock(return_value="")),
        ):
            result = asyncio.run(
                swe_eval.SWEBenchVerifiedExternalEval()._run_instance(
                    _instance(),
                    mock.MagicMock(),
                    swe_eval.SWEBenchArgs(scaffold=scaffold, agent_timeout=0.05),
                    "docker",
                )
            )
        self.assertEqual(result.completion_reason, expected)


_NEVER_READY_RUNTIME = """#!/bin/sh
# A container runtime whose containers never answer: "run" keeps the attached
# stdout open without serving anything, like a container whose server is up but
# unreachable. Every other subcommand succeeds.
if [ "$1" = run ]; then
    echo $$ > "$(dirname "$0")/run.pid"
    exec sleep 300
fi
exit 0
"""


@unittest.skipIf(os.name != "posix", "needs a POSIX shell for the fake runtime")
class TestRuntimeNeverReady(unittest.TestCase):
    """A sandbox that never becomes ready fails its instance instead of hanging the run.

    On 2026-12-04 SWE-bench and TB Lite jobs on one node stopped for five hours
    once max_concurrency runtime starts had timed out. SWE-ReX logged the
    container's output with a blocking read of the still-attached pipe, so each
    timed-out start held its concurrency slot forever (fixed by
    OwnedDockerDeployment, which drains the pipe).
    """

    def test_instance_fails_with_sandbox_error_and_the_container_is_stopped(self) -> None:
        try:
            import swerex  # noqa: F401
        except ImportError:
            self.skipTest("swe-rex is not installed")

        real_config = swe_eval.SWEBenchVerifiedExternalEval._sandbox_config

        def quick_start_config(self: Any, *args: Any) -> Any:
            return dataclasses.replace(real_config(self, *args), startup_timeout=1.0)

        with tempfile.TemporaryDirectory() as bin_dir:
            runtime = Path(bin_dir) / "podman"
            runtime.write_text(_NEVER_READY_RUNTIME)
            runtime.chmod(0o755)
            with (
                mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}),
                mock.patch(
                    "olmo_eval.harness.sandbox.image.get_swerex_image", return_value="never-ready"
                ),
                mock.patch("olmo_eval.harness.sandbox.image.remove_swerex_image"),
                mock.patch.object(
                    swe_eval.SWEBenchVerifiedExternalEval, "_sandbox_config", quick_start_config
                ),
            ):
                start = time.monotonic()
                result = asyncio.run(
                    asyncio.wait_for(
                        swe_eval.SWEBenchVerifiedExternalEval()._run_instance(
                            _instance(), mock.MagicMock(), swe_eval.SWEBenchArgs(), "podman"
                        ),
                        timeout=60,
                    )
                )
                elapsed = time.monotonic() - start
            pid = int((Path(bin_dir) / "run.pid").read_text())

        self.assertLess(elapsed, 30)
        self.assertTrue((result.error or "").startswith("sandbox_error"), result.error)
        self.assertTrue(result.harness_failed)
        self.assertFalse(result.resolved)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)


class TestRegistration(unittest.TestCase):
    def test_registered_with_swebench_extra(self) -> None:
        from olmo_eval.evals.external import get_external_eval

        ev = get_external_eval("swe_bench_verified")
        self.assertEqual(ev.extras, ("swebench",))
        self.assertEqual(ev.scaffold, "vanillux")
        self.assertIn("instance_ids", ev.arguments)


if __name__ == "__main__":
    unittest.main()
