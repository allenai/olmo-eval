"""Tests for the SciCode external evaluation."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

from parameterized import parameterized

from olmo_eval.common.types import LMOutput, SamplingParams
from olmo_eval.evals.external.benchmarks.scicode import eval as scicode_eval
from olmo_eval.evals.external.benchmarks.scicode import loader as scicode_loader
from olmo_eval.evals.external.benchmarks.scicode import prompts as scicode_prompts
from olmo_eval.evals.external.benchmarks.scicode import verifier as scicode_verifier


def _make_sub_step(
    step_number: str,
    description: str = "Do a thing.",
    header: str = "def foo(x):",
    return_line: str = "    return x",
    background: str | None = None,
    test_cases: tuple[str, ...] = ("assert foo(1) == 1",),
) -> dict[str, Any]:
    return {
        "step_number": step_number,
        "step_description_prompt": description,
        "function_header": header,
        "return_line": return_line,
        "step_background": background,
        "test_cases": test_cases,
    }


def _make_problem(
    problem_id: str = "99",
    num_steps: int = 2,
    required_dependencies: str = "import numpy as np",
) -> scicode_loader.SciCodeProblem:
    sub_steps = [
        _make_sub_step(f"{problem_id}.{i + 1}", description=f"Step {i + 1}")
        for i in range(num_steps)
    ]
    return scicode_loader.SciCodeProblem(
        problem_id=problem_id,
        problem_name=f"problem_{problem_id}",
        required_dependencies=required_dependencies,
        sub_steps=sub_steps,
    )


class TestPrompts(unittest.TestCase):
    @parameterized.expand([(True,), (False,)])
    def test_build_step_prompt_contains_required_sections(self, with_background: bool) -> None:
        problem = _make_problem(num_steps=3)
        previous = ["def step1():\n    return 1", None, None]
        prompt = scicode_prompts.build_step_prompt(
            sub_steps=problem.sub_steps,
            required_dependencies=problem.required_dependencies,
            step_idx=1,
            previous_llm_code=previous,
            with_background=with_background,
        )
        self.assertIn("PROBLEM DESCRIPTION", prompt)
        self.assertIn("def step1()", prompt)
        self.assertIn("import numpy as np", prompt)
        self.assertIn(problem.sub_steps[1]["function_header"], prompt)

    def test_extract_step_code_strips_imports(self) -> None:
        text = (
            "```python\nimport numpy as np\nfrom scipy import linalg\n\n"
            "def foo():\n    return 1\n```"
        )
        code = scicode_prompts.extract_step_code(text)
        self.assertNotIn("import", code)
        self.assertIn("def foo()", code)

    def test_extract_step_code_returns_last_python_block(self) -> None:
        text = (
            "Here is some scratch work:\n"
            "```python\ndef scratch():\n    return 0\n```\n"
            "And the final answer:\n"
            "```python\ndef final():\n    return 1\n```\n"
        )
        code = scicode_prompts.extract_step_code(text)
        self.assertIn("def final()", code)
        self.assertNotIn("def scratch()", code)

    def test_extract_step_code_returns_empty_when_no_python_fence(self) -> None:
        self.assertEqual(scicode_prompts.extract_step_code(""), "")
        self.assertEqual(
            scicode_prompts.extract_step_code("```\ndef bar():\n    return 2\n```"), ""
        )


class TestVerifierScript(unittest.TestCase):
    def test_build_step_script_includes_all_sections(self) -> None:
        step = _make_sub_step(
            step_number="99.1",
            test_cases=("assert foo(2) == 2", "assert foo(3) == 3"),
        )
        script = scicode_verifier.build_step_script(
            step=step,
            required_dependencies="import numpy as np",
            full_code="def foo(x):\n    return x",
            hardcoded_prelude="# hardcoded",
            h5py_file="/tmp/test.h5",
        )
        self.assertIn("process_hdf5_to_tuple('99.1', 2, '/tmp/test.h5')", script)
        self.assertIn("target = targets[0]", script)
        self.assertIn("target = targets[1]", script)
        self.assertIn("assert foo(2) == 2", script)
        self.assertIn("# hardcoded", script)
        self.assertIn("def foo(x)", script)


class FakeProvider:
    """Minimal async provider that returns fixed code blocks per call."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, SamplingParams | None]] = []
        self.model_name = "fake-model"

    async def agenerate(
        self, requests: Any, sampling_params: SamplingParams | None = None
    ) -> list[list[LMOutput]]:
        text = self._responses.pop(0) if self._responses else ""
        self.calls.append((requests[0].messages[0]["content"], sampling_params))
        return [[LMOutput(text=text)]]


class TestRunProblemCascade(unittest.IsolatedAsyncioTestCase):
    async def test_cascade_generates_one_call_per_scorable_step(self) -> None:
        problem = _make_problem(problem_id="99", num_steps=3)
        responses = [
            "```python\ndef a():\n    return 1\n```",
            "```python\ndef b():\n    return 2\n```",
            "```python\ndef c():\n    return 3\n```",
        ]
        provider = FakeProvider(responses)
        sc_args = scicode_eval.SciCodeConfig(max_concurrency=1, with_background=True)
        evaluator = scicode_eval.SciCodeExternalEval()

        async def fake_verify(**_kwargs: Any) -> list[bool]:
            return [True, True, True]

        with mock.patch.object(evaluator, "_verify", side_effect=fake_verify):
            result = await evaluator._run_problem(
                problem=problem,
                provider=provider,
                sampling_params=SamplingParams(
                    max_tokens=sc_args.max_tokens, temperature=sc_args.temperature
                ),
                sc_args=sc_args,
                container_runtime="podman",
            )

        self.assertEqual(len(provider.calls), 3)
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["passed"], 3)
        self.assertTrue(result["all_passed"])

    async def test_hardcoded_snippet_is_not_generated(self) -> None:
        problem = _make_problem(problem_id="62", num_steps=3)
        responses = [
            "```python\ndef a():\n    return 1\n```",
            "```python\ndef b():\n    return 2\n```",
        ]
        provider = FakeProvider(responses)
        sc_args = scicode_eval.SciCodeConfig(max_concurrency=1, with_background=True)
        evaluator = scicode_eval.SciCodeExternalEval()

        async def fake_verify(**_kwargs: Any) -> list[bool]:
            return [False, True]

        with mock.patch.object(evaluator, "_verify", side_effect=fake_verify):
            result = await evaluator._run_problem(
                problem=problem,
                provider=provider,
                sampling_params=SamplingParams(
                    max_tokens=sc_args.max_tokens, temperature=sc_args.temperature
                ),
                sc_args=sc_args,
                container_runtime="podman",
            )

        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["passed"], 1)
        self.assertNotIn(0, result["step_codes"])

    async def test_cascade_embeds_previous_step_code_in_later_prompts(self) -> None:
        problem = _make_problem(problem_id="99", num_steps=3)
        responses = [
            "```python\ndef step_one():\n    return 'ALPHA_MARKER'\n```",
            "```python\ndef step_two():\n    return 'BETA_MARKER'\n```",
            "```python\ndef step_three():\n    return 'GAMMA_MARKER'\n```",
        ]
        provider = FakeProvider(responses)
        sc_args = scicode_eval.SciCodeConfig(max_concurrency=1, with_background=True)
        evaluator = scicode_eval.SciCodeExternalEval()

        async def fake_verify(**_kwargs: Any) -> list[bool]:
            return [True, True, True]

        with mock.patch.object(evaluator, "_verify", side_effect=fake_verify):
            await evaluator._run_problem(
                problem=problem,
                provider=provider,
                sampling_params=SamplingParams(
                    max_tokens=sc_args.max_tokens, temperature=sc_args.temperature
                ),
                sc_args=sc_args,
                container_runtime="podman",
            )

        first_prompt = provider.calls[0][0]
        self.assertNotIn("ALPHA_MARKER", first_prompt)
        self.assertNotIn("BETA_MARKER", first_prompt)

        second_prompt = provider.calls[1][0]
        self.assertIn("def step_one()", second_prompt)
        self.assertIn("ALPHA_MARKER", second_prompt)
        self.assertNotIn("BETA_MARKER", second_prompt)

        third_prompt = provider.calls[2][0]
        self.assertIn("ALPHA_MARKER", third_prompt)
        self.assertIn("BETA_MARKER", third_prompt)
        self.assertIn("def step_two()", third_prompt)


class TestVerificationPrefix(unittest.IsolatedAsyncioTestCase):
    async def run_codes(
        self,
        codes: list[str],
        *,
        problem: scicode_loader.SciCodeProblem | None = None,
        hardcoded: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        problem = problem or _make_problem(required_dependencies="")
        provider = FakeProvider([f"```python\n{code}\n```" for code in codes])

        async def execute_code(script: str, language: str, **_kwargs: Any) -> Any:
            if language == "bash":
                return SimpleNamespace(success=True)
            try:
                exec(compile(script, "<scicode-test>", "exec"), {})
            except Exception:
                return SimpleNamespace(success=False)
            return SimpleNamespace(success=True)

        sandbox = SimpleNamespace(
            start=mock.AsyncMock(),
            stop=mock.AsyncMock(),
            execute_code=mock.AsyncMock(side_effect=execute_code),
        )
        # Numeric data loading is irrelevant to these generated-code assertions.
        h5_helper = "def process_hdf5_to_tuple(*args):\n    return [None]"
        with (
            mock.patch.object(scicode_eval, "SandboxManager", return_value=sandbox),
            mock.patch.object(scicode_verifier, "_H5_HELPER", h5_helper),
            mock.patch.dict(
                scicode_prompts.HARDCODED_SNIPPETS, {problem.problem_id: hardcoded or {}}
            ),
        ):
            return await scicode_eval.SciCodeExternalEval()._run_problem(
                problem=problem,
                provider=provider,
                sampling_params=SamplingParams(max_tokens=16),
                sc_args=scicode_eval.SciCodeConfig(),
                container_runtime="podman",
            )

    @parameterized.expand(
        [
            ("syntax_error", "def broken(:"),
            ("runtime_error", "raise RuntimeError('later step')"),
            ("redefinition", "def foo(x):\n    return x + 1"),
        ]
    )
    async def test_later_code_cannot_break_earlier_step(self, _name: str, later_code: str) -> None:
        result = await self.run_codes(["def foo(x):\n    return x", later_code])
        self.assertEqual(result["step_results"], [True, False])

    async def test_later_helper_cannot_repair_earlier_step(self) -> None:
        result = await self.run_codes(
            ["def foo(x):\n    return helper(x)", "def helper(x):\n    return x"]
        )
        self.assertEqual(result["step_results"], [False, True])

    async def test_hardcoded_steps_keep_their_position(self) -> None:
        problem = _make_problem(num_steps=3, required_dependencies="")
        problem.sub_steps[0]["test_cases"] = ("assert earlier(1) == 1",)
        result = await self.run_codes(
            ["def earlier(x):\n    return x", "def foo(x):\n    return ANCHOR * x"],
            problem=problem,
            hardcoded={1: "ANCHOR = earlier(1)"},
        )
        self.assertEqual(result["step_results"], [True, True])
        self.assertEqual(result["total"], 2)


class TestExecute(unittest.IsolatedAsyncioTestCase):
    """execute(): draws, cap-hit recording, sampling and the thinking switch."""

    async def run_execute(
        self,
        provider: Any,
        outputs: list[LMOutput] | None = None,
        verify: list[bool] | None = None,
        **args: Any,
    ) -> Any:
        problems = [_make_problem(problem_id="98", num_steps=2), _make_problem(problem_id="99")]

        async def fake_verify(**kwargs: Any) -> list[bool]:
            return list(verify or [True] * len(kwargs["scorable_indices"]))

        evaluator = scicode_eval.SciCodeExternalEval()
        with (
            mock.patch.object(scicode_loader, "load_problems", return_value=problems),
            mock.patch.object(evaluator, "_verify", side_effect=fake_verify),
        ):
            return await evaluator.execute(
                provider, {"h5py_host_path": "/tmp/test.h5", **args}, output_dir=None
            )

    async def test_draws_are_independent_passes_with_per_draw_metrics(self) -> None:
        # Draw 0 passes every sub-step; draw 1 fails the first sub-step of each problem.
        calls = 0

        async def fake_verify(**kwargs: Any) -> list[bool]:
            nonlocal calls
            calls += 1
            n = len(kwargs["scorable_indices"])
            return [True] * n if calls <= 2 else [False] + [True] * (n - 1)

        problems = [_make_problem(problem_id="98", num_steps=2), _make_problem(problem_id="99")]
        provider = FakeProvider(["```python\ndef f():\n    return 1\n```"] * 8)
        evaluator = scicode_eval.SciCodeExternalEval()
        with (
            mock.patch.object(scicode_loader, "load_problems", return_value=problems),
            mock.patch.object(evaluator, "_verify", side_effect=fake_verify),
        ):
            result = await evaluator.execute(
                provider,
                {"h5py_host_path": "/tmp/test.h5", "num_draws": 2, "max_concurrency": 1},
            )

        self.assertEqual(len(provider.calls), 8)
        self.assertEqual(sorted(r["draw"] for r in result.predictions), [0, 0, 1, 1])
        self.assertEqual(result.metrics["sub_step_accuracy_draw0"], 1.0)
        self.assertEqual(result.metrics["sub_step_accuracy_draw1"], 0.5)
        self.assertEqual(result.metrics["main_problem_accuracy_draw1"], 0.0)
        self.assertEqual(result.metrics["sub_step_accuracy"], 0.75)
        self.assertEqual(result.metrics["main_problem_accuracy"], 0.5)
        self.assertEqual(result.metrics["num_problems"], 2.0)
        self.assertEqual(result.metrics["num_sub_steps"], 4.0)
        self.assertEqual(result.metrics["num_draws"], 2.0)

    async def test_one_draw_reports_no_per_draw_metrics(self) -> None:
        provider = FakeProvider(["```python\ndef f():\n    return 1\n```"] * 4)
        result = await self.run_execute(provider)
        self.assertEqual(result.metrics["sub_step_accuracy"], 1.0)
        self.assertNotIn("num_draws", result.metrics)
        self.assertFalse(any("_draw" in k for k in result.metrics))

    async def test_records_finish_reason_and_tokens_and_cap_hit(self) -> None:
        class MetadataProvider(FakeProvider):
            async def agenerate(
                self, requests: Any, sampling_params: SamplingParams | None = None
            ) -> list[list[LMOutput]]:
                self.calls.append((requests[0].messages[0]["content"], sampling_params))
                reason = "length" if len(self.calls) == 1 else "stop"
                metadata = {"finish_reason": reason, "completion_tokens": 7, "prompt_tokens": 3}
                return [[LMOutput(text="```python\nx = 1\n```", metadata=metadata)]]

        provider = MetadataProvider([])
        result = await self.run_execute(provider, max_concurrency=1)

        generations = [g for r in result.predictions for g in r["step_generations"].values()]
        self.assertEqual(len(generations), 4)
        self.assertEqual(
            generations[0], {"finish_reason": "length", "completion_tokens": 7, "prompt_tokens": 3}
        )
        self.assertEqual(result.metrics["num_generations"], 4.0)
        self.assertEqual(result.metrics["cap_hit_generations"], 1.0)
        self.assertEqual(result.metrics["cap_hit_rate"], 0.25)
        self.assertIn("generation_seconds", result.predictions[0])

    async def test_failed_chain_counts_and_scores_zero(self) -> None:
        class FailingProvider(FakeProvider):
            async def agenerate(self, requests: Any, sampling_params: Any = None) -> Any:
                raise RuntimeError("boom")

        result = await self.run_execute(FailingProvider([]))
        self.assertEqual(result.metrics["failed_chains"], 2.0)
        self.assertEqual(result.metrics["sub_step_accuracy"], 0.0)
        self.assertTrue(all(r["error"] == "boom" for r in result.predictions))

    async def test_verifier_failure_keeps_generations(self) -> None:
        problems = [_make_problem(problem_id="99")]
        evaluator = scicode_eval.SciCodeExternalEval()

        async def broken_verify(**_kwargs: Any) -> list[bool]:
            raise RuntimeError("sandbox did not start")

        class MetadataProvider(FakeProvider):
            async def agenerate(self, requests: Any, sampling_params: Any = None) -> Any:
                return [[LMOutput(text="x", metadata={"finish_reason": "length"})]]

        with (
            mock.patch.object(scicode_loader, "load_problems", return_value=problems),
            mock.patch.object(evaluator, "_verify", side_effect=broken_verify),
        ):
            result = await evaluator.execute(
                MetadataProvider([]), {"h5py_host_path": "/tmp/test.h5"}
            )

        (chain,) = result.predictions
        self.assertIn("sandbox did not start", chain["error"])
        self.assertEqual(chain["passed"], 0)
        self.assertEqual(len(chain["step_generations"]), 2)
        self.assertEqual(result.metrics["cap_hit_rate"], 1.0)
        self.assertEqual(result.metrics["failed_chains"], 1.0)

    async def test_sampling_params_carry_top_p(self) -> None:
        provider = FakeProvider([])
        await self.run_execute(provider, temperature=1.0, top_p=0.95, max_tokens=32768)
        params = provider.calls[0][1]
        assert params is not None
        self.assertEqual((params.temperature, params.top_p, params.max_tokens), (1.0, 0.95, 32768))

    async def test_thinking_unset_works_without_chat_template_kwargs(self) -> None:
        # An in-process provider such as SGLang has no chat_template_kwargs.
        provider = FakeProvider([])
        result = await self.run_execute(provider)
        self.assertTrue(result.success)
        self.assertFalse(hasattr(provider, "chat_template_kwargs"))

    async def test_thinking_set_is_passed_to_the_template(self) -> None:
        provider = FakeProvider([])
        provider.chat_template_kwargs = {"other": 1}  # ty: ignore[unresolved-attribute]
        await self.run_execute(provider, enable_thinking=True)
        self.assertEqual(
            provider.chat_template_kwargs,  # ty: ignore[unresolved-attribute]
            {"other": 1, "enable_thinking": True},
        )

    async def test_thinking_set_without_chat_template_kwargs_raises(self) -> None:
        with self.assertRaisesRegex(TypeError, "chat_template_kwargs"):
            await self.run_execute(FakeProvider([]), enable_thinking=False)

    async def test_chain_log_has_one_line_per_chain(self) -> None:
        import json
        import tempfile

        provider = FakeProvider([])
        problems = [_make_problem(problem_id="98", num_steps=2), _make_problem(problem_id="99")]
        evaluator = scicode_eval.SciCodeExternalEval()

        async def fake_verify(**kwargs: Any) -> list[bool]:
            return [True] * len(kwargs["scorable_indices"])

        with (
            tempfile.TemporaryDirectory() as out,
            mock.patch.object(scicode_loader, "load_problems", return_value=problems),
            mock.patch.object(evaluator, "_verify", side_effect=fake_verify),
        ):
            await evaluator.execute(
                provider, {"h5py_host_path": "/tmp/test.h5", "num_draws": 2}, output_dir=out
            )
            with open(f"{out}/scicode_chains.jsonl") as f:
                lines = [json.loads(line) for line in f]
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            {(r["draw"], r["problem_id"]) for r in lines},
            {(0, "98"), (0, "99"), (1, "98"), (1, "99")},
        )


if __name__ == "__main__":
    unittest.main()


class TestRunProblemContextOverflow(unittest.IsolatedAsyncioTestCase):
    async def test_a_context_overflow_fails_the_problem_instead_of_scoring_empty_code(
        self,
    ) -> None:
        from olmo_eval.inference.providers.vllm_server import VLLMServerProvider

        # A server that rejects the prompt as too long. The provider hands that back
        # as a marked reply, which a caller reading the text directly must not take
        # for an empty answer.
        provider = object.__new__(VLLMServerProvider)
        provider._tool_calls_parsed = None
        provider.max_concurrency = 1
        provider.max_retries = 0

        async def overflow(*_args: Any, **_kwargs: Any) -> list[LMOutput]:
            raise ValueError("This model's maximum context length is 40960 tokens.")

        provider._generate_single_async = overflow  # ty: ignore[invalid-assignment]
        evaluator = scicode_eval.SciCodeExternalEval()
        sc_args = scicode_eval.SciCodeConfig(max_concurrency=1, with_background=True)

        with self.assertRaisesRegex(RuntimeError, "maximum context length"):
            await evaluator._run_problem(
                problem=_make_problem(problem_id="99", num_steps=1),
                provider=provider,
                sampling_params=SamplingParams(max_tokens=16),
                sc_args=sc_args,
                container_runtime="podman",
            )
