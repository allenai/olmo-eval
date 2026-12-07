"""Exercise the Lean scorer through olmo-eval's Docker file-staging interface.

Build scripts/lean first, then run:
    uv run pytest tests/integration/test_minif2f_sandbox.py -v

These lightweight fixtures test the container integration without a model or a
dataset download. Full miniF2F requests import all of Mathlib and need more RAM.
"""

import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.scorers.execution import ScoringIncompleteError
from olmo_eval.common.scorers.lean import LeanComparatorScorer
from olmo_eval.common.types import Instance, LMOutput, Response
from olmo_eval.evals.tasks.common import get_task
from olmo_eval.harness.config import HarnessConfig
from olmo_eval.harness.sandbox import SandboxManager

pytestmark = pytest.mark.integration

CHALLENGE = "theorem identity (n : Nat) : n = n := by sorry\n"
VALID = CHALLENGE.replace("sorry", "rfl")


@pytest.fixture
async def sandbox():
    try:
        available = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        pytest.skip("Docker is not available")
    if available.returncode:
        pytest.skip("Docker is not available")

    root = Path(__file__).resolve().parents[2]
    harness_path = Path(
        os.environ.get("OLMO_EVAL_LEAN_TEST_HARNESS", root / "scripts/lean/harness.yaml")
    )
    harness = HarnessConfig.from_dict(yaml.safe_load(harness_path.read_text()))
    config = harness.sandboxes[0]
    # Keep the example's sandbox settings, with a smaller cap for these fixtures.
    config = replace(
        config,
        docker_args=tuple(arg for arg in config.docker_args if not arg.startswith("--memory="))
        + ("--memory=1536m", "--memory-swap=2g"),
    )
    manager = SandboxManager([config], owner="minif2f-test")
    await manager.start()
    try:
        yield manager.for_capabilities(config.capabilities)
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_cached_proofs_and_failures_through_docker(sandbox):
    instance = Instance(question=CHALLENGE, metadata={"theorem_name": "identity"})
    scorer = LeanComparatorScorer()
    first_key = None
    for code, expected in (
        (VALID, 1),
        (VALID, 1),
        (CHALLENGE, 0),
        (VALID.replace("rfl", "exact missing_name"), 0),
        ("import Mathlib.ThisModuleDoesNotExist\n" + VALID, 0),
        ("import Mathlib.Missing'\n" + VALID, 0),
        ("import Mathlib.«Missing.part»\n" + VALID, 0),
        (
            "#check missing_name\n#eval IO.println (String.ofList (List.replicate 20000 'x'))\n"
            + VALID,
            0,
        ),
        (VALID.replace("rfl", 'fail "out of memory is not the actual error"'), 0),
        (VALID.replace("n = n", "True").replace("rfl", "trivial"), 0),
        (VALID.replace("identity", "other_theorem"), 0),
        (CHALLENGE + '\n#eval IO.println "Your solution is okay!"\n', 0),
    ):
        output = LMOutput(text=code, extracted_answer=code)
        assert await scorer.ascore(instance, output, sandbox) == expected, output.metadata
        verdict = output.metadata["execution_result"]
        if first_key is None:
            assert not verdict["cache_hit"]
            first_key = verdict["cache_key"]
        else:
            assert verdict["cache_hit"] and verdict["cache_key"] == first_key

    # Generated code must not be able to replace the trusted cached export.
    cache_file = f"{scorer.cache_dir}/{first_key}/challenge.ndjson"
    probe = VALID + (
        f'\n#eval do\n  try\n    IO.FS.writeFile "{cache_file}" "corrupt"\n  catch _ => pure ()\n'
    )
    assert await scorer.ascore(instance, LMOutput(text=probe, extracted_answer=probe), sandbox) == 1
    assert await scorer.ascore(instance, LMOutput(text=VALID, extracted_answer=VALID), sandbox) == 1

    slow = VALID + "\n#eval IO.sleep 30000\n"
    output = LMOutput(text=slow, extracted_answer=slow)
    assert await replace(scorer, candidate_timeout=5).ascore(instance, output, sandbox) == 0
    assert output.metadata["execution_result"]["timed_out"]
    assert output.metadata["execution_result"]["phase"] == "candidate"

    output = LMOutput(text=VALID, extracted_answer=VALID)
    with pytest.raises(ScoringIncompleteError, match="Preparation deadline"):
        await replace(scorer, preparation_timeout=1e-9).ascore(instance, output, sandbox)
    assert output.metadata["execution_result"]["phase"] == "preparation"
    assert (await sandbox.execute_command("true", timeout=5)).success


@pytest.mark.anyio
async def test_mathlib_proof_through_docker(sandbox):
    # Lake/Mathlib can invoke Git directly under the unprivileged runtime user.
    revision = await sandbox.execute_command(
        "git -C /opt/lean-env/.lake/packages/mathlib rev-parse HEAD", timeout=10
    )
    assert revision.success, revision.output
    challenge = (
        "import Mathlib.Algebra.Group.Nat.Defs\n"
        "theorem mathd_algebra_304 : 91^2 = 8281 := by sorry\n"
    )
    instance = Instance(question=challenge, metadata={"theorem_name": "mathd_algebra_304"})
    code = challenge.replace("sorry", "decide")
    output = LMOutput(text=code, extracted_answer=code)
    assert await LeanComparatorScorer().ascore(instance, output, sandbox) == 1, output.metadata


@pytest.mark.anyio
async def test_pass_at_k_through_docker(sandbox):
    task = get_task("minif2f:pass_at_16")
    instance = Instance(question=CHALLENGE, metadata={"id": "identity", "theorem_name": "identity"})
    response = Response(
        instance=instance,
        request=task.format_request(instance),
        outputs=[LMOutput(text=f"```lean4\n{code}```") for code in [CHALLENGE] * 15 + [VALID]],
    )

    await task.score_responses([response], ScoringContext(execution_env=sandbox.manager))

    assert [output.metadata["execution_result"]["status"] for output in response.outputs] == [
        "rejected"
    ] * 15 + ["accepted"]
    assert task.compute_metrics([response]) == {
        f"pass_at_{k}": {"lean_comparator": k / 16} for k in (1, 4, 8, 16)
    }
