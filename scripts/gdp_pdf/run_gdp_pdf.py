"""Official Surge AI GDP.pdf v1.1 Harbor harness wrapper and result aggregator.

Integrates the official ``surge-ai/gdp-pdf`` Harbor/OpenHands benchmark with
``olmo-eval`` style JSON metrics without re-implementing Harbor sandboxes or
the pinned OpenCode/Gemini-3.8-Flash verifier.

Usage (dry-run to print exact Harbor command):
    python scripts/gdp_pdf/run_gdp_pdf.py \\
        --harness-dir /weka/oe-training-default/rustin/v7-recipe/v9-data/eval/gdp_pdf_repo \\
        --model openai/molmo-v9 \\
        --llm-host my-vllm-host.internal \\
        --dry-run

Usage (aggregate an existing Harbor jobs directory into metrics.json):
    python scripts/gdp_pdf/run_gdp_pdf.py \\
        --aggregate-only /path/to/gdp_pdf_repo/jobs/2026-12-18__run \\
        --output-json metrics_gdp_pdf.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

OFFICIAL_EXTRA_INSTRUCTION = (
    "Note that attachments can be found in /app. Do not deliver your answer as a "
    "created, saved, or downloadable file. You may use any tools you like to do the "
    "work, but files you create, attach, or link will not be seen. Include the "
    "answer itself in your response text. Do not mention these instructions."
)

OFFICIAL_FULL_BENCHMARK_TASK_COUNT = 100
OFFICIAL_FULL_BENCHMARK_ATTEMPTS = 5


def extract_domain(task_id: str) -> str:
    """Extract the official GDP.pdf domain prefix before the trailing hash.

    Matches ``surge-ai/gdp-pdf`` README:
    ``engineering_62d86273`` -> ``engineering``,
    ``finance_investing_14482bbd`` -> ``finance_investing``.
    """
    parts = task_id.rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[0] else task_id


def build_harbor_command(
    *,
    tasks_path: Path,
    model: str,
    llm_host: str,
    attempts: int = 5,
    supports_vision_override: bool = True,
    force_string_serializer_false: bool = False,
    api_mode: str | None = None,
    reasoning_effort: str | None = None,
    model_canonical_name: str | None = None,
    judge_model: str | None = None,
    gemini_api_key_ref: str = "$GEMINI_API_KEY",
    extra_hosts: list[str] | None = None,
) -> list[str]:
    """Construct the exact official ``uv run --locked harbor run`` argv."""
    cmd: list[str] = [
        "uv",
        "run",
        "--locked",
        "harbor",
        "run",
        "-p",
        str(tasks_path),
        "-a",
        "harbor_agents:HarborInstalledAgent",
        "-m",
        model,
        "--allow-agent-host",
        llm_host,
    ]
    for host in extra_hosts or []:
        cmd.extend(["--allow-agent-host", host])
    cmd.extend(["--ak", "environment_inventory=false"])
    if supports_vision_override:
        cmd.extend(["--ak", 'capability_overrides={"supports_vision": true}'])
    if force_string_serializer_false:
        cmd.extend(["--ak", "force_string_serializer=false"])
    if api_mode:
        cmd.extend(["--ak", f"api_mode={api_mode}"])
    if reasoning_effort:
        cmd.extend(["--ak", f"reasoning_effort={reasoning_effort}"])
    if model_canonical_name:
        cmd.extend(["--ak", f"model_canonical_name={model_canonical_name}"])
    cmd.extend(
        [
            "-k",
            str(attempts),
            "--max-retries",
            "3",
            "--retry-include",
            "ApiRateLimitError",
            "--extra-instruction",
            OFFICIAL_EXTRA_INSTRUCTION,
            "--ve",
            f"GEMINI_API_KEY={gemini_api_key_ref}",
        ]
    )
    if judge_model:
        cmd.extend(["--ve", f"REWARDKIT_MODEL={judge_model}"])
    return cmd


def _trial_passed_and_reward(result: dict[str, Any]) -> tuple[float, float, bool]:
    """Return ``(passed_0_or_1, criteria_reward, errored)`` per official GDP.pdf rules."""
    if result.get("exception_info"):
        return 0.0, 0.0, True
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    raw_reward = rewards.get("reward")
    if not isinstance(raw_reward, (int, float)):
        return 0.0, 0.0, True
    reward = float(raw_reward)
    passed = 1.0 if reward >= 1.0 - 1e-9 else 0.0
    return passed, reward, False


def discover_expected_tasks(tasks_path: Path) -> list[str]:
    """Return sorted Harbor task IDs under ``tasks_path``.

    Accepts either a directory containing task subdirectories (each with ``task.toml``)
    or a single task directory containing ``task.toml``.
    """
    if not tasks_path.exists():
        raise FileNotFoundError(f"GDP.pdf tasks path not found: {tasks_path}")
    if (tasks_path / "task.toml").is_file():
        return [tasks_path.name]
    tasks = sorted(
        child.name
        for child in tasks_path.iterdir()
        if child.is_dir() and not child.name.startswith(".") and (child / "task.toml").is_file()
    )
    if not tasks:
        raise ValueError(f"No Harbor tasks (subdirs with task.toml) found under: {tasks_path}")
    return tasks


def _task_id_from_dir(trial_dir: Path) -> str:
    # Harbor trial directories are typically `<task_name>__<trial_suffix>`
    name = trial_dir.name
    return name.split("__", 1)[0] if "__" in name else name


def _task_id_from_result(result: dict[str, Any], trial_dir: Path) -> str:
    for key in ("task_name", "task_id"):
        val = result.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return _task_id_from_dir(trial_dir)


def load_expected_tasks_manifest(manifest_path: Path) -> list[str]:
    """Load expected GDP.pdf task IDs from a JSON list/object or newline-delimited manifest file."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"GDP.pdf expected-task manifest not found: {manifest_path}")
    raw = manifest_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"GDP.pdf expected-task manifest is empty: {manifest_path}")
    if manifest_path.suffix.lower() == ".json" or raw.startswith(("[", "{")):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = parsed.get("tasks") or parsed.get("expected_tasks")
        if not isinstance(parsed, list):
            raise ValueError(
                f"Expected JSON list or {{'tasks': [...]}} in {manifest_path}, "
                f"got {type(parsed).__name__}"
            )
        tasks = sorted({str(t).strip() for t in parsed if str(t).strip()})
    else:
        tasks = sorted(
            {ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")}
        )
    if not tasks:
        raise ValueError(f"No task IDs found in manifest: {manifest_path}")
    return tasks


def aggregate_gdp_pdf_results(
    job_dir: Path,
    *,
    expected_attempts: int = OFFICIAL_FULL_BENCHMARK_ATTEMPTS,
    expected_tasks: Iterable[str] | None = None,
    tasks_path: Path | None = None,
    expected_tasks_manifest: Path | None = None,
    allow_incomplete: bool = False,
    sample_mode: bool = False,
    full_benchmark_task_count: int = OFFICIAL_FULL_BENCHMARK_TASK_COUNT,
) -> dict[str, Any]:
    """Aggregate a Harbor GDP.pdf job directory per official scoring conventions.

    Scoring conventions (``surge-ai/gdp-pdf`` README):
    1. A trial passes iff ``exception_info`` is unset and
       ``verifier_result.rewards.reward == 1``.
    2. Task score = pass rate over ``expected_attempts`` (official: 5).
    3. Domain score = unweighted mean of task scores within that domain.
    4. Benchmark score = unweighted mean of all task scores.

    Expected-task manifest & scope enforcement:
    - Official scoring REQUIRES an expected-task manifest via ``tasks_path``,
      ``expected_tasks``, or ``expected_tasks_manifest``. Omitting all three raises
      ``ValueError`` unless both ``sample_mode=True`` and ``allow_incomplete=True`` are
      passed explicitly (in which case ``is_complete`` and ``is_official_benchmark`` are
      always ``False`` and ``evaluation_scope`` is ``"unmanifested_sample"``).
    - Results explicitly distinguish ``evaluation_scope="full_benchmark"`` (manifested run
      covering >= ``full_benchmark_task_count`` [100] tasks at >= 5 attempts per task, with
      ``sample_mode=False``) from ``"sample_subset"`` (e.g. the 2 public sample tasks).
      Official ``metrics["gdp_pdf_score"]`` is emitted ONLY for ``"full_benchmark"``;
      sample runs emit ``metrics["gdp_pdf_sample_score"]`` so sample runs can never be
      confused with official full-benchmark scores.
    """
    if expected_attempts < 1:
        raise ValueError(f"expected_attempts must be >= 1, got {expected_attempts}")
    if full_benchmark_task_count < 1:
        raise ValueError(f"full_benchmark_task_count must be >= 1, got {full_benchmark_task_count}")
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Harbor job directory not found: {job_dir}")

    spec_count = sum(x is not None for x in (expected_tasks, tasks_path, expected_tasks_manifest))
    if spec_count > 1:
        raise ValueError(
            "Pass at most one of expected_tasks, tasks_path, or expected_tasks_manifest."
        )

    expected_task_set: set[str] | None = None
    manifest_source: str | None = None
    if tasks_path is not None:
        expected_task_set = set(discover_expected_tasks(tasks_path))
        manifest_source = f"tasks_path:{tasks_path}"
    elif expected_tasks_manifest is not None:
        expected_task_set = set(load_expected_tasks_manifest(expected_tasks_manifest))
        manifest_source = f"manifest:{expected_tasks_manifest}"
    elif expected_tasks is not None:
        expected_task_set = {str(t).strip() for t in expected_tasks if str(t).strip()}
        if not expected_task_set:
            raise ValueError("expected_tasks must be non-empty when provided.")
        manifest_source = "expected_tasks_iterable"
    else:
        if not (sample_mode and allow_incomplete):
            raise ValueError(
                "Official GDP.pdf scoring requires an expected-task manifest via "
                "tasks_path (--tasks-path), expected_tasks_manifest (--expected-tasks-manifest), "
                "or expected_tasks. For ad-hoc non-official inspection of a sample directory, "
                "pass BOTH sample_mode=True (--sample-mode) and allow_incomplete=True "
                "(--allow-incomplete)."
            )

    by_task: dict[str, list[tuple[float, float, bool]]] = collections.defaultdict(list)
    unscored_by_task: dict[str, list[str]] = collections.defaultdict(list)
    unscored_trial_dirs: list[str] = []
    malformed_result_files: list[str] = []

    trial_dirs = sorted(p for p in job_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    for trial_dir in trial_dirs:
        res_path = trial_dir / "result.json"
        if not res_path.is_file():
            unscored_trial_dirs.append(trial_dir.name)
            unscored_by_task[_task_id_from_dir(trial_dir)].append(trial_dir.name)
            continue
        try:
            data = json.loads(res_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            malformed_result_files.append(trial_dir.name)
            unscored_by_task[_task_id_from_dir(trial_dir)].append(trial_dir.name)
            continue
        if not isinstance(data, dict):
            malformed_result_files.append(trial_dir.name)
            unscored_by_task[_task_id_from_dir(trial_dir)].append(trial_dir.name)
            continue
        task_id = _task_id_from_result(data, trial_dir)
        by_task[task_id].append(_trial_passed_and_reward(data))

    observed_tasks = set(by_task) | set(unscored_by_task)
    all_tasks = sorted(
        (expected_task_set | observed_tasks) if expected_task_set is not None else observed_tasks
    )

    missing_tasks = (
        sorted(expected_task_set - set(by_task)) if expected_task_set is not None else []
    )
    unexpected_tasks = (
        sorted(observed_tasks - expected_task_set) if expected_task_set is not None else []
    )

    under_attempted_tasks: dict[str, dict[str, int]] = {}
    over_attempted_tasks: dict[str, dict[str, int]] = {}
    for task_id in all_tasks:
        completed = len(by_task.get(task_id, []))
        unscored = len(unscored_by_task.get(task_id, []))
        if completed < expected_attempts:
            under_attempted_tasks[task_id] = {
                "completed": completed,
                "expected": expected_attempts,
                "unscored_dirs": unscored,
            }
        elif completed > expected_attempts:
            over_attempted_tasks[task_id] = {
                "completed": completed,
                "expected": expected_attempts,
                "unscored_dirs": unscored,
            }

    total_completed_trials = sum(len(v) for v in by_task.values())
    is_complete = (
        expected_task_set is not None
        and total_completed_trials > 0
        and not unscored_trial_dirs
        and not malformed_result_files
        and not missing_tasks
        and not unexpected_tasks
        and not under_attempted_tasks
        and not over_attempted_tasks
    )

    if unexpected_tasks:
        raise ValueError(
            f"Unexpected task IDs in GDP.pdf job directory ({job_dir}) not in expected tasks: "
            f"unexpected_tasks={len(unexpected_tasks)} ({unexpected_tasks[:5]})"
        )

    if not is_complete and not allow_incomplete:
        problems: list[str] = []
        if total_completed_trials == 0:
            problems.append("no scored trials found")
        if missing_tasks:
            problems.append(f"missing_tasks={len(missing_tasks)} ({missing_tasks[:5]})")
        if under_attempted_tasks:
            sample = list(under_attempted_tasks.items())[:5]
            problems.append(
                f"under_attempted_tasks={len(under_attempted_tasks)} "
                f"(expected={expected_attempts}, sample={sample})"
            )
        if over_attempted_tasks:
            sample = list(over_attempted_tasks.items())[:5]
            problems.append(
                f"over_attempted_tasks={len(over_attempted_tasks)} "
                f"(expected={expected_attempts}, sample={sample})"
            )
        if unscored_trial_dirs:
            problems.append(
                f"unscored_trial_dirs={len(unscored_trial_dirs)} ({unscored_trial_dirs[:5]})"
            )
        if malformed_result_files:
            problems.append(
                f"malformed_result_files={len(malformed_result_files)} "
                f"({malformed_result_files[:5]})"
            )
        raise ValueError(
            "Incomplete or invalid GDP.pdf Harbor job directory "
            f"({job_dir}): {'; '.join(problems)}. "
            "Pass allow_incomplete=True (or --allow-incomplete) to score missing "
            "attempts/tasks strictly as 0.0."
        )

    task_scores: dict[str, dict[str, Any]] = {}
    by_domain: dict[str, list[float]] = collections.defaultdict(list)
    total_errored = 0
    for task_id in all_tasks:
        trials = by_task.get(task_id, [])
        unscored_cnt = len(unscored_by_task.get(task_id, []))
        completed_cnt = len(trials)
        denom = max(expected_attempts, completed_cnt + unscored_cnt)
        pass_rate = sum(p for p, _, _ in trials) / denom
        mean_criteria = sum(r for _, r, _ in trials) / denom
        errored = sum(1 for _, _, e in trials if e)
        missing_attempts = max(0, expected_attempts - completed_cnt)
        domain = extract_domain(task_id)
        task_scores[task_id] = {
            "domain": domain,
            "attempts": completed_cnt,
            "expected_attempts": expected_attempts,
            "missing_attempts": missing_attempts,
            "unscored_trial_dirs": unscored_cnt,
            "denominator": denom,
            "errored": errored,
            "pass_rate": round(pass_rate, 6),
            "mean_criteria_reward": round(mean_criteria, 6),
        }
        by_domain[domain].append(pass_rate)
        total_errored += errored

    domain_scores = {
        dom: round(sum(vals) / len(vals), 6) for dom, vals in sorted(by_domain.items())
    }
    overall = (
        round(sum(t["pass_rate"] for t in task_scores.values()) / len(task_scores), 6)
        if task_scores
        else 0.0
    )
    expected_total_trials = len(task_scores) * expected_attempts
    completion_rate = (
        round(total_completed_trials / expected_total_trials, 6)
        if expected_total_trials > 0
        else 0.0
    )
    if expected_task_set is None:
        evaluation_scope = "unmanifested_sample"
    elif sample_mode:
        evaluation_scope = "sample_subset"
    elif (
        len(expected_task_set) == full_benchmark_task_count
        and expected_attempts == OFFICIAL_FULL_BENCHMARK_ATTEMPTS
    ):
        evaluation_scope = "full_benchmark"
    elif len(expected_task_set) < full_benchmark_task_count:
        evaluation_scope = "sample_subset"
    else:
        evaluation_scope = "non_official_manifest"

    is_official_benchmark = (
        evaluation_scope == "full_benchmark"
        and is_complete
        and total_completed_trials == full_benchmark_task_count * OFFICIAL_FULL_BENCHMARK_ATTEMPTS
    )
    if is_official_benchmark:
        metrics: dict[str, float] = {
            "gdp_pdf_score": overall,
            **{f"domain_{dom}": sc for dom, sc in domain_scores.items()},
        }
    elif evaluation_scope == "full_benchmark":
        metrics = {
            "gdp_pdf_incomplete_score": overall,
            **{f"incomplete_domain_{dom}": sc for dom, sc in domain_scores.items()},
        }
    else:
        metrics = {
            "gdp_pdf_sample_score": overall,
            **{f"sample_domain_{dom}": sc for dom, sc in domain_scores.items()},
        }
    return {
        "benchmark": "gdp_pdf_v1.1",
        "evaluation_scope": evaluation_scope,
        "is_official_benchmark": is_official_benchmark,
        "expected_tasks_manifest_source": manifest_source,
        "official_full_benchmark_task_count": full_benchmark_task_count,
        "job_dir": str(job_dir),
        "is_complete": is_complete,
        "allow_incomplete": allow_incomplete,
        "sample_mode": sample_mode,
        "expected_attempts_per_task": expected_attempts,
        "num_expected_tasks": len(expected_task_set) if expected_task_set is not None else None,
        "num_tasks": len(task_scores),
        "num_trials": total_completed_trials,
        "num_expected_trials": expected_total_trials,
        "completion_rate": completion_rate,
        "num_errored_trials": total_errored,
        "missing_tasks": missing_tasks,
        "unexpected_tasks": unexpected_tasks,
        "under_attempted_tasks": under_attempted_tasks,
        "over_attempted_tasks": over_attempted_tasks,
        "unscored_trial_dirs": unscored_trial_dirs,
        "malformed_result_files": malformed_result_files,
        "metrics": metrics,
        "domain_scores": domain_scores,
        "task_scores": task_scores,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run or aggregate Surge AI GDP.pdf via Harbor.")
    ap.add_argument("--harness-dir", type=Path, help="Path to surge-ai/gdp-pdf checkout.")
    ap.add_argument("--tasks-subdir", default="tasks", help="Subdir of tasks inside harness-dir.")
    ap.add_argument(
        "--tasks-path",
        type=Path,
        default=None,
        help="Harbor tasks directory supplying the expected-task manifest during --aggregate-only.",
    )
    ap.add_argument(
        "--expected-tasks-manifest",
        type=Path,
        default=None,
        help="Path to JSON or newline-delimited expected task IDs manifest for --aggregate-only.",
    )
    ap.add_argument("--model", help="LiteLLM model ID (e.g. openai/molmo-v9).")
    ap.add_argument("--llm-host", help="Allowed API hostname (no scheme/path).")
    ap.add_argument("--attempts", type=int, default=5, help="Attempts per task (-k).")
    ap.add_argument("--api-mode", choices=["auto", "chat", "responses"], default="chat")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--model-canonical-name", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--no-vision-override", action="store_true")
    ap.add_argument("--force-string-serializer-false", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", type=Path, help="Aggregate an existing Harbor job dir.")
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow aggregating incomplete jobs by scoring missing attempts/tasks strictly as 0.0.",
    )
    ap.add_argument(
        "--sample-mode",
        action="store_true",
        help=(
            "Explicitly mark run as a non-official sample/subset "
            "(required with --allow-incomplete when omitting a task manifest)."
        ),
    )
    ap.add_argument("--output-json", type=Path, help="Write aggregated metrics JSON here.")
    args = ap.parse_args()

    if args.aggregate_only:
        resolved_tasks_path = args.tasks_path
        if (
            resolved_tasks_path is None
            and args.expected_tasks_manifest is None
            and args.harness_dir is not None
        ):
            resolved_tasks_path = args.harness_dir / args.tasks_subdir
        summary = aggregate_gdp_pdf_results(
            args.aggregate_only,
            expected_attempts=args.attempts,
            tasks_path=resolved_tasks_path,
            expected_tasks_manifest=args.expected_tasks_manifest,
            allow_incomplete=args.allow_incomplete,
            sample_mode=args.sample_mode,
        )
        text = json.dumps(summary, indent=2) + "\n"
        if args.output_json:
            args.output_json.write_text(text, encoding="utf-8")
        print(text)
        return

    if not (args.harness_dir and args.model and args.llm_host):
        ap.error("--harness-dir, --model, and --llm-host are required unless --aggregate-only")

    tasks_path = args.harness_dir / args.tasks_subdir
    if not tasks_path.exists():
        raise FileNotFoundError(f"GDP.pdf tasks path not found: {tasks_path}")

    gemini_key = "$GEMINI_API_KEY" if args.dry_run else os.environ.get("GEMINI_API_KEY", "")
    if not args.dry_run and not gemini_key:
        raise RuntimeError("GEMINI_API_KEY must be set in environment for GDP.pdf autograder.")

    cmd = build_harbor_command(
        tasks_path=tasks_path,
        model=args.model,
        llm_host=args.llm_host,
        attempts=args.attempts,
        supports_vision_override=not args.no_vision_override,
        force_string_serializer_false=args.force_string_serializer_false,
        api_mode=args.api_mode,
        reasoning_effort=args.reasoning_effort,
        model_canonical_name=args.model_canonical_name,
        judge_model=args.judge_model,
        gemini_api_key_ref=gemini_key,
    )
    if args.dry_run:
        print(f"DRY RUN (cwd={args.harness_dir}):")
        print(" ".join(cmd))
        return

    subprocess.run(cmd, cwd=str(args.harness_dir), check=True)


if __name__ == "__main__":
    main()
