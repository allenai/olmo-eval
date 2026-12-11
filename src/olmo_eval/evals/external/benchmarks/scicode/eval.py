"""SciCode external evaluation.

Implements the SciCode sub-step accuracy benchmark as an ``ExternalEval`` so
that sequential per-sub-step generation runs against the same ``InferenceProvider``
that served the main request — no auxiliary provider required.

Reference: https://scicode-bench.github.io/
Dataset: https://huggingface.co/datasets/SciCode1/SciCode
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from olmo_eval.common.types import LMRequest, RequestType, SamplingParams
from olmo_eval.evals.external.base import ExternalEval
from olmo_eval.evals.external.result import ExternalEvalResult
from olmo_eval.harness.sandbox import SandboxManager
from olmo_eval.harness.sandbox.config import (
    Capability,
    ContainerRuntime,
    SandboxConfig,
    SandboxMode,
)
from olmo_eval.inference.base import InferenceProvider
from olmo_eval.inference.errors import first_output
from olmo_eval.inference.metrics.core.collector import InstrumentedProvider

from . import loader as scicode_loader
from . import prompts as scicode_prompts
from . import verifier as scicode_verifier

logger = logging.getLogger(__name__)


DEFAULT_H5PY_HOST_PATH = ""
DEFAULT_H5PY_CONTAINER_PATH = "/workspace/scicode_test_data.h5"
AI2_H5PY_HOST_PATH = (
    "/weka/oe-training-default/robertb/open-instruct/data/rl-dataset-qualification/"
    "eval-assets/scicode-48b0272a88b1/test_data.h5"
)

_SANDBOX_LOCK_DIR = Path(__file__).parent / "sandbox"
_SANDBOX_DEPS_CONTAINER_DIR = "/opt/scicode-deps"


@dataclass
class SciCodeConfig:
    """Arguments for SciCode external evaluation.

    ``enable_thinking`` set to True or False is passed to the chat template, which needs a
    provider that takes ``chat_template_kwargs`` (vllm_server); None leaves the template's
    default. ``max_tokens`` is the budget of each sub-step generation. ``num_draws`` runs that
    many independent passes over the problems; metrics are the mean over draws, with each
    draw's own under a ``_draw<i>`` suffix when there is more than one. ``max_concurrency``
    bounds the problem chains in flight (each chain generates its sub-steps in order), and
    ``verify_concurrency`` the verifier sandboxes running at once.
    """

    split: str = "test"
    problem_ids: list[str] | None = None
    with_background: bool = True
    enable_thinking: bool | None = None
    max_tokens: int = 16384
    temperature: float = 0.6
    top_p: float | None = None
    num_draws: int = 1
    max_concurrency: int = 64
    verify_concurrency: int = 8
    command_timeout: float = 600.0
    startup_timeout: float = 300.0
    h5py_host_path: str = DEFAULT_H5PY_HOST_PATH
    h5py_container_path: str = DEFAULT_H5PY_CONTAINER_PATH
    sandbox_image: str = "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"


class SciCodeExternalEval(ExternalEval):
    """SciCode multi-step scientific code generation as an external evaluation.

    For each main problem, generates code for each sub-step sequentially via the
    provided ``InferenceProvider`` (hardcoded snippets for problems 13.6, 62.1,
    and 76.3 are injected verbatim without generation). All generated code is
    tested with the generated prefix through each sub-step in a Python sandbox
    that has ``numpy``, ``scipy``, ``sympy``, ``h5py``, and the SciCode numeric
    reference ``test_data.h5`` available.
    """

    @property
    def name(self) -> str:
        return "scicode"

    @property
    def description(self) -> str:
        return "SciCode: multi-step scientific code generation (65 problems, 288 sub-steps)."

    @property
    def timeout_seconds(self) -> float:
        return 14400.0

    async def execute(
        self,
        provider: InferenceProvider,
        args: dict[str, Any],
        output_dir: str | None = None,
        container_runtime: str = "podman",
    ) -> ExternalEvalResult:
        start_time = time.time()
        sc_args = SciCodeConfig(**args)

        if not sc_args.h5py_host_path:
            hint = (
                f" Ai2 internal users: pass -A h5py_host_path={AI2_H5PY_HOST_PATH}."
                if os.environ.get("BEAKER_TOKEN")
                else ""
            )
            raise ValueError(
                "SciCode requires h5py_host_path to point to test_data.h5 on the host." + hint
            )

        if sc_args.num_draws < 1:
            raise ValueError(f"num_draws must be at least 1, got {sc_args.num_draws}.")

        if sc_args.enable_thinking is not None:
            raw_provider = (
                provider.base_provider if isinstance(provider, InstrumentedProvider) else provider
            )
            if not hasattr(raw_provider, "chat_template_kwargs"):
                raise TypeError(
                    f"enable_thinking={sc_args.enable_thinking} needs a provider that takes "
                    f"chat_template_kwargs; {type(raw_provider).__name__} does not. Leave "
                    "enable_thinking unset to use the chat template's default."
                )
            template_kwargs = dict(getattr(raw_provider, "chat_template_kwargs", None) or {})
            template_kwargs["enable_thinking"] = sc_args.enable_thinking
            setattr(raw_provider, "chat_template_kwargs", template_kwargs)  # noqa: B010

        problems = scicode_loader.load_problems(
            split=sc_args.split, problem_ids=sc_args.problem_ids
        )

        sampling_params = SamplingParams(
            max_tokens=sc_args.max_tokens,
            temperature=sc_args.temperature,
            top_p=sc_args.top_p,
        )

        semaphore = asyncio.Semaphore(sc_args.max_concurrency)
        verify_semaphore = asyncio.Semaphore(sc_args.verify_concurrency)
        chains = [(draw, p) for draw in range(sc_args.num_draws) for p in problems]
        chain_log = Path(output_dir) / f"{self.name}_chains.jsonl" if output_dir else None
        if chain_log is not None:
            chain_log.parent.mkdir(parents=True, exist_ok=True)
            chain_log.unlink(missing_ok=True)

        async def run_problem(draw: int, problem: scicode_loader.SciCodeProblem) -> dict[str, Any]:
            async with semaphore:
                try:
                    result = await self._run_problem(
                        problem=problem,
                        provider=provider,
                        sampling_params=sampling_params,
                        sc_args=sc_args,
                        container_runtime=container_runtime,
                        verify_semaphore=verify_semaphore,
                    )
                except Exception as e:
                    logger.error(
                        "SciCode problem %s (draw %d) failed with exception: %s",
                        problem.problem_id,
                        draw,
                        e,
                    )
                    hardcoded = scicode_prompts.HARDCODED_SNIPPETS.get(problem.problem_id, {})
                    result = {
                        "problem_id": problem.problem_id,
                        "problem_name": problem.problem_name,
                        "step_results": [],
                        "step_codes": {},
                        "step_texts": {},
                        "step_generations": {},
                        "passed": 0,
                        "total": sum(
                            1 for i in range(len(problem.sub_steps)) if i not in hardcoded
                        ),
                        "all_passed": False,
                        "error": str(e),
                    }
                result = {"draw": draw, **result}
                if chain_log is not None:
                    # One line per finished chain, so a run that stops early keeps its work.
                    with open(chain_log, "a") as f:
                        f.write(json.dumps(result, default=str) + "\n")
                return result

        problem_results: list[dict[str, Any]] = list(
            await asyncio.gather(*[run_problem(d, p) for d, p in chains])
        )

        metrics = _metrics(problem_results, sc_args.num_draws)

        result = ExternalEvalResult(
            name=self.name,
            success=True,
            metrics=metrics,
            metadata={
                "model_name": getattr(provider, "model_name", None),
                "split": sc_args.split,
                "with_background": sc_args.with_background,
                "max_tokens": sc_args.max_tokens,
                "temperature": sc_args.temperature,
                "top_p": sc_args.top_p,
                "enable_thinking": sc_args.enable_thinking,
                "num_draws": sc_args.num_draws,
            },
            duration_seconds=time.time() - start_time,
            predictions=problem_results,
        )

        if output_dir:
            self._save_results(result, output_dir)
        return result

    async def _run_problem(
        self,
        problem: scicode_loader.SciCodeProblem,
        provider: InferenceProvider,
        sampling_params: SamplingParams,
        sc_args: SciCodeConfig,
        container_runtime: str,
        verify_semaphore: asyncio.Semaphore | None = None,
    ) -> dict[str, Any]:
        start = time.time()
        hardcoded = scicode_prompts.HARDCODED_SNIPPETS.get(problem.problem_id, {})
        sub_steps = problem.sub_steps
        # Hardcoded snippets feed generation via previous_llm_code but stay out
        # of step_codes; the verifier includes them at their original positions.
        previous_llm_code: list[str | None] = [None] * len(sub_steps)
        for idx, snippet in hardcoded.items():
            if idx < len(sub_steps):
                previous_llm_code[idx] = snippet

        step_codes: dict[int, str] = {}
        step_texts: dict[int, str] = {}
        # Per generation: why it stopped and its length, so cap-hit can be computed.
        step_generations: dict[int, dict[str, Any]] = {}

        for idx in range(len(sub_steps)):
            if idx in hardcoded:
                continue
            prompt = scicode_prompts.build_step_prompt(
                sub_steps=sub_steps,
                required_dependencies=problem.required_dependencies,
                step_idx=idx,
                previous_llm_code=previous_llm_code,
                with_background=sc_args.with_background,
            )
            request = LMRequest(
                request_type=RequestType.CHAT,
                messages=({"role": "user", "content": prompt},),
            )
            results = await provider.agenerate([request], sampling_params)
            output = first_output(results[0] if results else [])
            text = output.text
            metadata = output.metadata or {}
            step_generations[idx] = {
                key: metadata.get(key)
                for key in ("finish_reason", "completion_tokens", "prompt_tokens")
            }
            code = scicode_prompts.extract_step_code(text)
            step_texts[idx] = text
            step_codes[idx] = code
            previous_llm_code[idx] = code

        scorable_indices = [i for i in range(len(sub_steps)) if i not in hardcoded]
        total_scorable = len(scorable_indices)
        generation_seconds = time.time() - start
        # A verifier failure (the sandbox did not start) scores the chain zero but keeps
        # its generations, so their finish reasons still count toward cap-hit.
        error: str | None = None
        try:
            async with verify_semaphore or contextlib.nullcontext():
                step_results = await self._verify(
                    problem=problem,
                    scorable_indices=scorable_indices,
                    code_by_step=step_codes | hardcoded,
                    sc_args=sc_args,
                    container_runtime=container_runtime,
                )
        except Exception as e:
            logger.error("SciCode problem %s: verification failed: %s", problem.problem_id, e)
            step_results, error = [], f"verification failed: {e}"

        passed = sum(1 for r in step_results if r)
        result = {
            "problem_id": problem.problem_id,
            "problem_name": problem.problem_name,
            "step_results": step_results,
            "step_codes": step_codes,
            "step_texts": step_texts,
            "step_generations": step_generations,
            "generation_seconds": generation_seconds,
            "verification_seconds": time.time() - start - generation_seconds,
            "passed": passed,
            "total": total_scorable,
            "all_passed": total_scorable > 0 and passed == total_scorable,
        }
        if error is not None:
            result["error"] = error
        return result

    async def _verify(
        self,
        problem: scicode_loader.SciCodeProblem,
        scorable_indices: list[int],
        code_by_step: dict[int, str],
        sc_args: SciCodeConfig,
        container_runtime: str,
    ) -> list[bool]:
        if not scorable_indices:
            return []

        sandbox_config = SandboxConfig(
            image=sc_args.sandbox_image,
            mode=SandboxMode.DOCKER,
            container_runtime=cast(ContainerRuntime, container_runtime),
            capabilities=(Capability.PYTHON | Capability.BASH),
            startup_timeout=sc_args.startup_timeout,
            command_timeout=sc_args.command_timeout,
            inject_swerex=True,
            volumes=(
                (sc_args.h5py_host_path, sc_args.h5py_container_path),
                (
                    str(_SANDBOX_LOCK_DIR / "pyproject.toml"),
                    f"{_SANDBOX_DEPS_CONTAINER_DIR}/pyproject.toml",
                ),
                (
                    str(_SANDBOX_LOCK_DIR / "uv.lock"),
                    f"{_SANDBOX_DEPS_CONTAINER_DIR}/uv.lock",
                ),
            ),
        )
        sandbox_manager = SandboxManager([sandbox_config], owner=f"scicode-{problem.problem_id}")

        results: list[bool] = []
        try:
            await sandbox_manager.start()
            # --active installs into the venv that swerex's image bakes at /root/venv
            # (exported via VIRTUAL_ENV); without it, uv would create a fresh project venv.
            sync_result = await sandbox_manager.execute_code(
                f"uv sync --active --frozen --no-dev --project {_SANDBOX_DEPS_CONTAINER_DIR}",
                language="bash",
                timeout=sc_args.startup_timeout,
            )
            if not sync_result.success:
                raise RuntimeError(f"SciCode sandbox dep install failed: {sync_result.output}")
            for idx in scorable_indices:
                step = problem.sub_steps[idx]
                prefix = "\n\n".join(code_by_step[i] for i in range(idx + 1) if code_by_step.get(i))
                script = scicode_verifier.build_step_script(
                    step=step,
                    required_dependencies=problem.required_dependencies,
                    full_code=prefix,
                    hardcoded_prelude="",
                    h5py_file=sc_args.h5py_container_path,
                )
                exec_result = await sandbox_manager.execute_code(
                    script, language="python", timeout=sc_args.command_timeout
                )
                results.append(bool(exec_result.success))
        finally:
            await sandbox_manager.stop()
        return results


def _accuracies(results: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Sub-step accuracy, main-problem accuracy and passed sub-steps over one draw."""
    total_sub = sum(r["total"] for r in results)
    passed_sub = sum(r["passed"] for r in results)
    main_passed = sum(1 for r in results if r["all_passed"])
    return (
        (passed_sub / total_sub) if total_sub else 0.0,
        (main_passed / len(results)) if results else 0.0,
        float(passed_sub),
    )


def _metrics(results: list[dict[str, Any]], num_draws: int) -> dict[str, float]:
    """Metrics averaged over draws, each draw's own when there are several, and cap-hit.

    ``cap_hit_rate`` is the share of sub-step generations that stopped at ``max_tokens``
    (finish reason ``length``); a chain that failed before finishing contributes none.
    """
    by_draw = [[r for r in results if r["draw"] == d] for d in range(num_draws)]
    per_draw = [_accuracies(draw) for draw in by_draw]
    first = by_draw[0]
    metrics: dict[str, float] = {
        "sub_step_accuracy": sum(a[0] for a in per_draw) / num_draws,
        "main_problem_accuracy": sum(a[1] for a in per_draw) / num_draws,
        "num_problems": float(len(first)),
        "num_sub_steps": float(sum(r["total"] for r in first)),
        "passed_sub_steps": sum(a[2] for a in per_draw) / num_draws,
    }
    if num_draws > 1:
        metrics["num_draws"] = float(num_draws)
        for d, (sub, main, _) in enumerate(per_draw):
            metrics[f"sub_step_accuracy_draw{d}"] = sub
            metrics[f"main_problem_accuracy_draw{d}"] = main
    generations = [g for r in results for g in r.get("step_generations", {}).values()]
    cap_hits = sum(1 for g in generations if g.get("finish_reason") == "length")
    metrics["num_generations"] = float(len(generations))
    metrics["cap_hit_generations"] = float(cap_hits)
    metrics["cap_hit_rate"] = (cap_hits / len(generations)) if generations else 0.0
    metrics["failed_chains"] = float(sum(1 for r in results if r.get("error")))
    return metrics
