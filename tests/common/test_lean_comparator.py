"""Lean grading contracts without a compiler, network, or containers."""

import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml

from olmo_eval.common.execution import ExecutionResult, ScoringContext, StagingExecutionEnvironment
from olmo_eval.common.scorers.code_execution.scripts import lean_comparator as grader
from olmo_eval.common.scorers.execution import ScoringIncompleteError
from olmo_eval.common.scorers.lean import LeanComparatorScorer
from olmo_eval.common.types import Instance, LMOutput, Response, SamplingParams
from olmo_eval.common.types.base import compute_task_hash
from olmo_eval.evals.tasks.common import get_task
from olmo_eval.harness.config import HarnessConfig


def environment(verdict=None, **kwargs):
    env = AsyncMock(spec=StagingExecutionEnvironment)
    env.is_running = True
    env.execute_with_files.return_value = ExecutionResult(
        success=True, output=json.dumps(verdict or {"status": "accepted"}), **kwargs
    )
    return env


def instance():
    return Instance(
        question="theorem identity (n : Nat) : n = n := by sorry\n",
        metadata={"id": "identity", "theorem_name": "identity"},
    )


@pytest.mark.anyio
async def test_stages_exact_sources_and_config_in_unique_workspaces():
    scorer = LeanComparatorScorer()
    env = environment()
    output = LMOutput(text="raw", extracted_answer="theorem identity : True := by sorry")
    for _ in range(2):
        assert await scorer.ascore(instance(), output, env) == 1
    paths = []
    for call in env.execute_with_files.call_args_list:
        command, files = call.args
        work = str(Path(next(iter(files))).parent).replace("\\", "/")
        paths.append(work)
        assert files[f"{work}/Challenge.lean"] == instance().question
        assert files[f"{work}/Solution.lean"] == output.extracted_answer
        assert json.loads(files[f"{work}/comparator.json"])["permitted_axioms"] == [
            "propext",
            "Quot.sound",
            "Classical.choice",
        ]
        assert (
            json.loads(files[f"{work}/settings.json"])["manifest_sha256"] == scorer.manifest_sha256
        )
        assert "timeout --kill-after=5s" in command
        assert f"rm -rf {work}" in command
    assert paths[0] != paths[1]
    assert output.metadata["execution_result"]["status"] == "accepted"


@pytest.mark.anyio
async def test_rejection_and_empty_answer_score_zero():
    env = environment({"status": "rejected", "reason": "sorryAx"})
    output = LMOutput(text="", extracted_answer="by sorry")
    assert await LeanComparatorScorer().ascore(instance(), output, env) == 0
    assert output.metadata["execution_result"]["reason"] == "sorryAx"
    env.execute_with_files.reset_mock()
    output.extracted_answer = "  "
    assert await LeanComparatorScorer().ascore(instance(), output, env) == 0
    env.execute_with_files.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload", ["not json", "[]", "{}", '{"status":"error","reason":"broken sandbox"}']
)
async def test_no_verdict_or_evaluator_error_never_becomes_zero(payload):
    env = environment()
    env.execute_with_files.return_value = ExecutionResult(success=True, output=payload)
    with pytest.raises(ScoringIncompleteError):
        await LeanComparatorScorer().ascore(
            instance(), LMOutput(text="", extracted_answer="by rfl"), env
        )


@pytest.mark.anyio
async def test_failed_command_cannot_claim_success():
    env = environment(exit_code=137)
    with pytest.raises(ScoringIncompleteError):
        await LeanComparatorScorer().ascore(
            instance(), LMOutput(text="", extracted_answer="by rfl"), env
        )


@pytest.mark.anyio
@pytest.mark.parametrize("field", ["preparation_timeout", "candidate_timeout"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
async def test_invalid_budgets_do_not_start_execution(field, value):
    env = environment()
    with pytest.raises(ValueError, match="timeouts"):
        await LeanComparatorScorer(**{field: value}).ascore(
            instance(), LMOutput(text="", extracted_answer="by rfl"), env
        )
    env.execute_with_files.assert_not_called()


@pytest.mark.anyio
async def test_task_pipeline_scores_each_sample_and_uses_existing_pass_at_one():
    from olmo_eval.runners.io.builders import build_predictions

    task = get_task("minif2f", config_overrides={"sampling_params": SamplingParams(num_samples=2)})
    env = environment()
    env.execute_with_files.side_effect = [
        ExecutionResult(
            True,
            json.dumps(
                {
                    "status": status,
                    "phase": "candidate",
                    "cache_hit": True,
                    "candidate_seconds": 3.0,
                    "timed_out": status == "rejected",
                }
            ),
        )
        for status in ("accepted", "rejected")
    ]
    response = Response(
        instance=instance(),
        request=task.format_request(instance()),
        outputs=[
            LMOutput(text="```lean4\ntheorem identity (n : Nat) : n = n := by rfl```"),
            LMOutput(text="```lean4\ntheorem identity (n : Nat) : n = n := by sorry```"),
        ],
    )
    await task.score_responses([response], ScoringContext(execution_env=env))
    assert env.execute_with_files.call_count == 2
    assert [o.metadata["score:lean_comparator"] for o in response.outputs] == [1, 0]
    assert task.config.metrics[0].compute([response]) == 0.5
    saved = build_predictions([response], task.config.metrics)[0]["model_output"]
    assert [row["execution_result"] for row in saved] == [
        output.metadata["execution_result"] for output in response.outputs
    ]


@pytest.mark.parametrize(
    ("code", "stdout", "stderr", "status"),
    [
        (0, "Your solution is okay!", "", "accepted"),
        (1, "", "error: Illegal axiom detected: 'sorryAx'", "rejected"),
        (
            1,
            "",
            "error: Challenge and solution theorem statement do not match: 'identity'",
            "rejected",
        ),
        (
            1,
            "",
            "error: Solution.lean:1:0: unexpected token\n"
            "error: build failed\nerror: Child exited with 1",
            "rejected",
        ),
        (
            1,
            "",
            "error: Challenge.lean:1:0: unexpected token\n"
            "error: build failed\nerror: Child exited with 1",
            "error",
        ),
        (1, "Your solution is okay!", "error: Child exited with 137", "error"),
        (1, "", "error: Child exited with 1", "error"),
        (
            1,
            "error: Solution.lean:1:0: unknown identifier\n",
            "error: build failed\nerror: Child exited with 1",
            "rejected",
        ),
        (
            1,
            "Exporting #[identity] from Solution\n",
            "PANIC at LeanExport.dumpConstant LeanExport.Basic:254:48: "
            "Constant identity not found in environment.\nerror: Child exited with 134",
            "rejected",
        ),
        (
            1,
            "Exporting #[identity] from Challenge\n",
            "PANIC at LeanExport.dumpConstant LeanExport.Basic:254:48: "
            "Constant identity not found in environment.\nerror: Child exited with 134",
            "error",
        ),
        (1, "Exporting #[identity] from Solution\n", "error: Child exited with 134", "error"),
        (2, "", "error: missing bwrap", "error"),
        (-9, "", "", "error"),
        (
            1,
            "",
            "error: Solution.lean:1:0: object file Mathlib.olean does not exist\n"
            "error: build failed\nerror: Child exited with 1",
            "error",
        ),
    ],
)
def test_pinned_comparator_exit_contract(code, stdout, stderr, status):
    assert grader.classify(code, stdout, stderr)["status"] == status


@pytest.fixture
def staged_grade(tmp_path, monkeypatch):
    base = tmp_path / "environment"
    base.mkdir()
    (base / ".lake/packages").mkdir(parents=True)
    (base / "lakefile.toml").write_text('name = "fixture"\n')
    (base / "lake-manifest.json").write_text('{"packages": []}\n')
    (base / "lean-toolchain").write_text("leanprover/lean4:v4.36.0\n")
    (tmp_path / "Challenge.lean").write_text(instance().question)
    (tmp_path / "Solution.lean").write_text("theorem identity (n : Nat) : n = n := by rfl")
    (tmp_path / "comparator.json").write_text(
        json.dumps(
            {
                "challenge_module": "Challenge",
                "solution_module": "Solution",
                "theorem_names": ["identity"],
                "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"],
            }
        )
    )
    settings = {
        "environment_dir": str(base),
        "cache_dir": str(tmp_path / "cache"),
        "lean_version": "4.36.0",
        "preparation_timeout": 10,
        "candidate_timeout": 3,
        "max_output_len": 1000,
        "manifest_sha256": hashlib.sha256(
            (base / "lake-manifest.json").read_text().encode()
        ).hexdigest(),
        "lakefile_sha256": hashlib.sha256(
            (base / "lakefile.toml").read_text().encode()
        ).hexdigest(),
    }
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    calls = []
    links = {}

    def link(path, target, target_is_directory=False):
        assert target_is_directory
        links[path] = target

    def run(command, cwd, env, timeout, limit, *, export_path=None, diagnostics=None):
        calls.append((command, cwd, timeout))
        if "--version" in command:
            return 0, "Lake version (Lean version 4.36.0)", ""
        assert links[cwd / ".lake/packages"] == base / ".lake/packages"
        assert "COMPARATOR_BWRAP" not in env
        if "comparator" in command:
            assert command[1:4] == ["comparator", "--config", "comparator.json"]
            assert command[4] == "--challenge-from-export"
            assert Path(command[5]).read_text() == "trusted export"
            assert not Path(command[5]).is_relative_to(cwd)
            assert (cwd / "Solution.lean").read_text() == (tmp_path / "Solution.lean").read_text()
        else:
            assert not (cwd / "Solution.lean").exists()
        if export_path:
            export_path.write_text("trusted export")
        return 0, "Your solution is okay!", ""

    monkeypatch.setattr(grader, "run", run)
    monkeypatch.setattr(Path, "symlink_to", link)
    monkeypatch.setattr(grader, "cache_lock", lambda path, deadline: nullcontext())
    return tmp_path, settings, calls


def test_grade_reuses_verified_export_and_isolates_candidate_projects(staged_grade):
    source, settings, calls = staged_grade
    first = grader.grade(source)
    second = grader.grade(source)
    assert first["status"] == second["status"] == "accepted"
    assert not first["cache_hit"] and second["cache_hit"]
    assert first["cache_key"] == second["cache_key"]
    assert sum("build" in cmd for cmd, _, _ in calls) == 1
    assert sum("leanexport" in cmd for cmd, _, _ in calls) == 1
    candidates = [(cwd, timeout) for cmd, cwd, timeout in calls if "comparator" in cmd]
    assert len(candidates) == 2 and candidates[0][0] != candidates[1][0]
    assert all(timeout == settings["candidate_timeout"] for _, timeout in candidates)
    assert all(not cwd.exists() for cmd, cwd, _ in calls if "--version" not in cmd)


@pytest.mark.parametrize(
    "dependency", ["unknown", "tracked", "toolchain", "git_failure", "git_timeout"]
)
@pytest.mark.parametrize(
    ("module", "module_path"),
    [
        ("Mathlib.Missing", "Mathlib/Missing.lean"),
        ("Mathlib.Missing'", "Mathlib/Missing'.lean"),
        ("Mathlib.«Missing.part»", "Mathlib/Missing.part.lean"),
    ],
)
def test_bad_import_is_rejected_only_when_the_module_is_unknown(
    staged_grade, monkeypatch, dependency, module, module_path
):
    source, settings, _ = staged_grade
    base = Path(settings["environment_dir"])
    package = base / ".lake/packages/mathlib"
    package.mkdir()
    manifest = {"packages": [{"name": "mathlib", "rev": "fixture-revision"}]}
    (base / "lake-manifest.json").write_text(json.dumps(manifest))
    settings["manifest_sha256"] = grader.file_hash(base / "lake-manifest.json")
    (source / "settings.json").write_text(json.dumps(settings))
    if dependency == "toolchain":
        module = "Init"
        compiled = base / "toolchain/lib/lean/Init.olean"
        compiled.parent.mkdir(parents=True)
        compiled.touch()
    diagnostic = (
        f"error: Solution.lean: bad import '{module}'\n"
        "error: build failed\nerror: Child exited with 1"
    )
    original = grader.run

    def run(command, *args, **kwargs):
        if "rev-parse" in command:
            return 0, "fixture-revision", ""
        if "ls-tree" in command:
            assert command[-1] == module_path
            if dependency == "git_timeout":
                raise subprocess.TimeoutExpired(command, 3)
            if dependency == "git_failure":
                return 128, "", "unreadable git tree"
            return 0, module_path + "\n" if dependency == "tracked" else "", ""
        if "comparator" in command:
            kwargs["diagnostics"].feed(diagnostic.encode(), stderr=True)
            kwargs["diagnostics"].finish(stderr=True)
            return 1, "", diagnostic
        return original(command, *args, **kwargs)

    monkeypatch.setattr(grader, "run", run)
    verdict = grader.grade(source)
    assert verdict["status"] == ("rejected" if dependency == "unknown" else "error")


@pytest.mark.parametrize("failure", ["permission denied", "out of memory", "no space left"])
def test_invalid_import_does_not_hide_infrastructure_failure(failure):
    diagnostic = (
        f"error: {failure}\nerror: Solution.lean: bad import 'Unknown'\n"
        "error: build failed\nerror: Child exited with 1"
    )
    assert grader.classify(1, "", diagnostic, invalid_imports=True)["status"] == "error"


def test_environment_is_verified_even_on_cache_hits(staged_grade):
    source, settings, calls = staged_grade
    grader.grade(source)
    base = Path(settings["environment_dir"])
    (base / "lakefile.toml").write_text("changed")
    with pytest.raises(ValueError, match="Pinned environment mismatch"):
        grader.grade(source)
    assert sum("comparator" in cmd for cmd, _, _ in calls) == 1


@pytest.mark.parametrize("file", ["challenge.ndjson", "identity.json"])
def test_corrupt_cache_never_reaches_candidate_check(staged_grade, file):
    source, settings, calls = staged_grade
    verdict = grader.grade(source)
    path = Path(settings["cache_dir"]) / verdict["cache_key"] / file
    path.chmod(0o644)
    path.write_text("corrupt")
    with pytest.raises(ValueError):
        grader.grade(source)
    assert sum("comparator" in cmd for cmd, _, _ in calls) == 1


@pytest.mark.parametrize("change", ["source", "axioms", "toolchain", "manifest", "lakefile"])
def test_cache_identity_covers_reference_and_environment(staged_grade, change):
    source, settings, _ = staged_grade
    config = json.loads((source / "comparator.json").read_text())
    reference = (source / "Challenge.lean").read_text()
    version = "Lake version (Lean version 4.36.0)"
    first = grader.cache_identity(reference, settings, config, version)
    if change == "source":
        reference += "\n-- changed reference"
    elif change == "axioms":
        config = {**config, "permitted_axioms": ["propext"]}
    elif change == "toolchain":
        version += " changed build"
    else:
        settings[f"{change}_sha256"] = "changed"
    assert grader.cache_identity(reference, settings, config, version) != first


def test_candidate_deadline_scores_zero_but_preparation_timeout_does_not(staged_grade, monkeypatch):
    source, _, _ = staged_grade
    grader.grade(source)
    original = grader.run

    def timeout(command, *args, **kwargs):
        if "comparator" in command:
            raise subprocess.TimeoutExpired(command, 3, stderr=b"candidate diagnostics")
        return original(command, *args, **kwargs)

    monkeypatch.setattr(grader, "run", timeout)
    verdict = grader.grade(source)
    assert verdict["status"] == "rejected" and verdict["timed_out"]
    assert verdict["phase"] == "candidate"
    assert verdict["output"] == "candidate diagnostics"

    def failed_setup(*args, **kwargs):
        raise subprocess.TimeoutExpired("lake --version", 10)

    monkeypatch.setattr(grader, "run", failed_setup)
    with pytest.raises(subprocess.TimeoutExpired):
        grader.grade(source)


def test_failed_preparation_does_not_publish_a_partial_cache(staged_grade, monkeypatch):
    source, settings, calls = staged_grade
    original = grader.run

    def fail_export(command, *args, **kwargs):
        if "leanexport" in command:
            kwargs["export_path"].write_text("partial export")
            return 1, "", "export failure"
        return original(command, *args, **kwargs)

    monkeypatch.setattr(grader, "run", fail_export)
    with pytest.raises(RuntimeError, match="Trusted challenge preparation failed"):
        grader.grade(source)
    assert not any(path.is_dir() for path in Path(settings["cache_dir"]).iterdir())
    assert not any("comparator" in cmd for cmd, _, _ in calls)


def test_environment_assets_match_scorer_pins():
    root = Path(__file__).resolve().parents[2]
    scorer = LeanComparatorScorer()
    for name, expected in (
        ("lakefile.toml", scorer.lakefile_sha256),
        ("lake-manifest.json", scorer.manifest_sha256),
    ):
        content = (root / "scripts/lean" / name).read_text(encoding="utf-8")
        assert hashlib.sha256(content.encode()).hexdigest() == expected


def test_lean_harness_routes_to_the_task_environment():
    root = Path(__file__).resolve().parents[2]
    config = HarnessConfig.from_dict(
        yaml.safe_load((root / "scripts/lean/harness.yaml").read_text())
    )
    assert config.sandboxes[0].capabilities == get_task("minif2f").config.sandbox_env.capability
    assert config.sandboxes[0].max_concurrency == 1


@pytest.mark.parametrize("field", ["preparation_timeout", "candidate_timeout"])
def test_verifier_settings_are_serialized_into_task_identity(field):
    config = get_task("minif2f").config.to_dict()
    original = compute_task_hash(config)
    scorer = config["metrics"][0]["scorer"]
    assert scorer["lean_version"] == "4.36.0"
    assert scorer["permitted_axioms"] == ("propext", "Quot.sound", "Classical.choice")
    scorer[field] += 1
    assert compute_task_hash(config) != original


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_cache_lock_wait_is_bounded(tmp_path):
    path = tmp_path / "cache.lock"
    with (
        grader.cache_lock(path, time.monotonic() + 2),
        pytest.raises(TimeoutError, match="Preparation deadline"),
        grader.cache_lock(path, time.monotonic() + 0.05),
    ):
        pytest.fail("Concurrent lock unexpectedly acquired")


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX cache permissions")
def test_cache_rejects_a_shared_directory(staged_grade):
    source, settings, _ = staged_grade
    Path(settings["cache_dir"]).mkdir(mode=0o755)
    with pytest.raises(ValueError, match="private and owned"):
        grader.grade(source)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_concurrent_cache_misses_prepare_only_once(staged_grade):
    source, _, _ = staged_grade
    worker = """
import importlib.util
import json
import sys
import time
from pathlib import Path
spec = importlib.util.spec_from_file_location("grader", sys.argv[1])
grader = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = grader
spec.loader.exec_module(grader)
source = Path(sys.argv[2])
def run(command, cwd, env, timeout, limit, *, export_path=None, diagnostics=None):
    if "--version" in command:
        return 0, "Lake version (Lean version 4.36.0)", ""
    if "build" in command:
        with (source / "builds").open("a") as handle:
            handle.write("build\\n")
        time.sleep(0.3)
    if export_path:
        export_path.write_text("trusted export")
    return 0, "", ""
grader.run = run
print(json.dumps(grader.grade(source)))
"""
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", worker, grader.__file__, str(source)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    try:
        results = [process.communicate(timeout=15) for process in workers]
        assert all(process.returncode == 0 for process in workers), results
        verdicts = [json.loads(stdout) for stdout, _ in results]
        assert sorted(verdict["cache_hit"] for verdict in verdicts) == [False, True]
        assert (source / "builds").read_text().splitlines() == ["build"]
    finally:
        for process in workers:
            if process.poll() is None:
                process.kill()
            process.wait()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_subprocess_logs_are_bounded(tmp_path):
    code, stdout, stderr = grader.run(
        [sys.executable, "-c", "import sys; print('x' * 2000000); print('end', file=sys.stderr)"],
        tmp_path,
        dict(os.environ),
        10,
        128,
    )
    assert code == 0
    assert len(stdout.encode()) <= 128
    assert stderr == "end\n"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_main_excludes_child_memory_from_piped_core_dumps():
    program = """
import importlib.util
import subprocess
import sys
spec = importlib.util.spec_from_file_location("grader", sys.argv[1])
grader = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = grader
spec.loader.exec_module(grader)
def inspect(source):
    output = subprocess.check_output(["/bin/cat", "/proc/self/coredump_filter"], text=True)
    return {"status": "accepted", "reason": "fixture", "output": output.strip()}
grader.grade = inspect
grader.main()
"""
    result = subprocess.run(
        [sys.executable, "-c", program, grader.__file__],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    verdict = json.loads(result.stdout)
    assert verdict["status"] == "accepted"
    assert verdict["output"] == "00000000"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_subprocess_deadline_is_enforced(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        grader.run(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path,
            dict(os.environ),
            0.1,
            128,
        )
