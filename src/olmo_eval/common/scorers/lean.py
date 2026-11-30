"""Lean proof scoring through the same staged-file interface as LiveCodeBench."""

from __future__ import annotations

import json
import math
import shlex
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from olmo_eval.common.execution import StagingExecutionEnvironment
from olmo_eval.common.types import Instance, LMOutput

from .code_execution.scripts import get_script
from .execution import ExecutionScorer, SandboxRequiredError, ScoringIncompleteError

if TYPE_CHECKING:
    from olmo_eval.common.execution import ExecutionEnvironment

    from .code_execution.scripts.lean_comparator import ComparatorConfig, Settings


@dataclass(frozen=True, slots=True)
class LeanComparatorScorer(ExecutionScorer):
    """Check ``instance.question`` against one complete generated Lean file.

    Metadata supplies ``theorem_name``. The environment contains a trusted Lake
    project template, cached dependencies, and a toolchain in ``toolchain/``.
    Template hashes and the compiler version are part of the stored task spec.
    """

    name: str = "lean_comparator"
    environment_dir: str = "/opt/lean-env"
    cache_dir: str = "/tmp/olmo-lean-cache"
    lean_version: str = "4.36.0"
    manifest_sha256: str = "6c5b0f5f9b9962118476e7745221bc6e2dceff6b88d30e4f04bafb2535f57754"
    lakefile_sha256: str = "a8015c87b6c205bc6f8ddc98dd68b13d4215659bd2b620a41f96c319b5182478"
    permitted_axioms: tuple[str, ...] = ("propext", "Quot.sound", "Classical.choice")
    # Preparation failures are unscored; exhausting the candidate budget is zero.
    preparation_timeout: float = 1800.0
    candidate_timeout: float = 900.0
    max_output_len: int = 8000

    async def ascore(
        self, instance: Instance, output: LMOutput, execution_env: ExecutionEnvironment
    ) -> float:
        if not isinstance(execution_env, StagingExecutionEnvironment):
            raise SandboxRequiredError("LeanComparatorScorer requires file staging")
        theorem_name = instance.metadata.get("theorem_name")
        if not isinstance(theorem_name, str) or not theorem_name or not instance.question:
            raise ScoringIncompleteError("Missing trusted Lean statement or theorem_name")
        if not output.extracted_answer or not output.extracted_answer.strip():
            output.metadata["execution_result"] = {"status": "rejected", "reason": "empty answer"}
            return 0.0
        if (
            any(
                not math.isfinite(t) or t <= 0
                for t in (self.preparation_timeout, self.candidate_timeout)
            )
            or self.max_output_len <= 0
        ):
            raise ValueError("Lean timeouts and max_output_len must be positive")

        work_dir = f"/tmp/lean-{uuid.uuid4().hex}"
        quoted = shlex.quote(work_dir)
        settings: Settings = {
            "environment_dir": self.environment_dir,
            "cache_dir": self.cache_dir,
            "lean_version": self.lean_version,
            "manifest_sha256": self.manifest_sha256,
            "lakefile_sha256": self.lakefile_sha256,
            "preparation_timeout": self.preparation_timeout,
            "candidate_timeout": self.candidate_timeout,
            "max_output_len": self.max_output_len,
        }
        config: ComparatorConfig = {
            "challenge_module": "Challenge",
            "solution_module": "Solution",
            "theorem_names": [theorem_name],
            "permitted_axioms": self.permitted_axioms,
        }
        # The wrapper bounds subprocesses itself. An outer deadline leaves the
        # shell alive to clean up if the wrapper cannot finish.
        total_timeout = self.preparation_timeout + self.candidate_timeout
        command = (
            f"cd {quoted} && timeout --kill-after=5s {math.ceil(total_timeout) + 30} "
            f"python3 grade.py; status=$?; rm -rf {quoted}; exit $status"
        )
        result = await execution_env.execute_with_files(
            command,
            {
                f"{work_dir}/grade.py": get_script("lean_comparator"),
                f"{work_dir}/settings.json": json.dumps(settings),
                f"{work_dir}/comparator.json": json.dumps(config),
                f"{work_dir}/Challenge.lean": instance.question,
                f"{work_dir}/Solution.lean": output.extracted_answer,
            },
            timeout=total_timeout + 60,
        )
        # The trusted wrapper emits one JSON object, never raw candidate output.
        output.metadata["execution_result"] = {
            "exit_code": result.exit_code,
            "error": result.error,
            "output": result.output[: self.max_output_len],
        }
        try:
            verdict = json.loads(result.output)
        except (ValueError, TypeError) as exc:
            raise ScoringIncompleteError("No Lean comparator verdict") from exc
        if not isinstance(verdict, dict) or verdict.get("status") not in (
            "accepted",
            "rejected",
            "error",
        ):
            raise ScoringIncompleteError("Malformed Lean comparator verdict")
        output.metadata["execution_result"] = {
            **verdict,
            "exit_code": result.exit_code,
            "error": result.error,
        }
        if (
            not result.success
            or result.exit_code != 0
            or result.error
            or verdict["status"] == "error"
        ):
            raise ScoringIncompleteError(str(verdict.get("reason", "Lean evaluator failed")))
        return float(verdict["status"] == "accepted")
