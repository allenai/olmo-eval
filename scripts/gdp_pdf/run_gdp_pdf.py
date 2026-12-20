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
import hashlib
import json
import math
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
# Public sample task IDs released in surge-ai/gdp-pdf v1.1 (the remaining 98 task IDs are
# private/unreleased; any official v1.1 full-benchmark set MUST include these canonical IDs
# AND match an independently pinned canonical v1.1 task-ID set or SHA-256 digest).
OFFICIAL_V1_1_PUBLIC_SAMPLE_TASKS: frozenset[str] = frozenset(
    {"engineering_62d86273", "finance_investing_14482bbd"}
)
# Pinned SHA-256 digest of the sorted newline-delimited canonical 100-task GDP.pdf v1.1 ID set
# (unset until populated from Surge AI's canonical v1.1 release; pass --official-v1-1-manifest
# or --official-v1-1-manifest-sha256 for official full-benchmark verification).
OFFICIAL_V1_1_MANIFEST_SHA256: str | None = None


def compute_task_manifest_sha256(task_ids: Iterable[str]) -> str:
    """Compute canonical SHA-256 digest over sorted unique non-empty task IDs."""
    canon = sorted({str(t).strip() for t in task_ids if str(t).strip()})
    return hashlib.sha256("\n".join(canon).encode("utf-8")).hexdigest()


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


_EXCEPTION_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "exception_type",
        "exc_type",
        "error_type",
        "class",
        "name",
        "exception",
        "error",
        "message",
        "exception_message",
        "exc_message",
        "error_message",
        "traceback",
        "exception_traceback",
        "stacktrace",
        "stack_trace",
        "detail",
        "reason",
        "cause",
    }
)
_NULL_LIKE_STRINGS: frozenset[str] = frozenset({"none", "null", "n/a", "false"})


def _has_meaningful_exception_value(val: Any) -> bool:
    """Return True iff ``val`` contains meaningful non-null, non-empty exception text."""
    if isinstance(val, str):
        s = val.strip()
        return bool(s) and s.lower() not in _NULL_LIKE_STRINGS
    if isinstance(val, list):
        return any(_has_meaningful_exception_value(item) for item in val)
    if isinstance(val, dict):
        return any(_has_meaningful_exception_value(sub_v) for sub_v in val.values())
    return False


def _has_genuine_exception_info(result: dict[str, Any]) -> bool:
    """Return True iff ``result`` records meaningful Harbor trial exception evidence.

    Null-only payloads (e.g. ``{"exception": null}``), empty dicts/strings, placeholder
    ``"null"``/``"none"`` strings, and metadata-only dicts without an exception type,
    message, or traceback return ``False``.
    """
    exc = result.get("exception_info")
    if isinstance(exc, str):
        return _has_meaningful_exception_value(exc)
    if isinstance(exc, dict):
        if not exc:
            return False
        return any(
            isinstance(k, str)
            and k.strip().lower() in _EXCEPTION_EVIDENCE_KEYS
            and _has_meaningful_exception_value(v)
            for k, v in exc.items()
        )
    return False


def _parse_trial_result(
    result: dict[str, Any],
) -> tuple[tuple[float, float, bool] | None, str | None]:
    """Validate and score a single Harbor ``result.json`` payload per official GDP.pdf rules.

    Returns ``((passed_0_or_1, criteria_reward, errored), error_reason)``.
    - Genuine Harbor exceptions (``exception_info`` with meaningful exception evidence) are
      preserved as valid failed attempts ``(0.0, 0.0, True)``.
    - Non-null ``exception_info`` payloads lacking meaningful exception evidence (such as
      ``{"exception": null}``, ``{}``, or empty strings) are rejected as malformed.
    - Empty result objects, missing rewards without an explicit ``exception_info``, boolean
      rewards (``True``/``False``), non-numeric or non-finite values (``NaN``/``Inf``), and
      rewards outside ``[0.0, 1.0]`` are rejected as malformed (returns ``(None, reason)``).
    """
    if not result:
        return None, "empty_result_object"
    if result.get("exception_info") is not None:
        if _has_genuine_exception_info(result):
            return (0.0, 0.0, True), None
        return None, "invalid_exception_info_without_evidence"
    verifier_result = result.get("verifier_result")
    if not isinstance(verifier_result, dict):
        return None, "missing_verifier_result_without_exception"
    rewards = verifier_result.get("rewards")
    if not isinstance(rewards, dict) or "reward" not in rewards:
        return None, "missing_reward_without_exception"
    raw_reward = rewards.get("reward")
    if isinstance(raw_reward, bool) or not isinstance(raw_reward, (int, float)):
        return None, f"invalid_reward_type:{type(raw_reward).__name__}"
    reward = float(raw_reward)
    if not math.isfinite(reward) or reward < 0.0 or reward > 1.0:
        return None, f"reward_out_of_bounds:{raw_reward!r}"
    passed = 1.0 if reward == 1.0 else 0.0
    return (passed, reward, False), None


_PER_TASK_ATTEMPT_KEYS = ("id", "trial_id", "trial_name", "attempt_id", "run_id", "uuid")
_GLOBAL_TRIAL_IDENTITY_KEYS = ("id", "trial_id", "run_id", "uuid")


def _attempt_identities_from_result(
    result: dict[str, Any], trial_dir: Path
) -> tuple[str, dict[str, str], dict[str, str]]:
    """Extract canonical attempt identifier plus alias-normalized per-task and global identities.

    Aliases (``id``, ``trial_id``, ``run_id``, ``uuid`` globally; plus ``trial_name`` and
    ``attempt_id`` per task) are normalized into shared value namespaces (case-folded and
    whitespace-stripped), deduplicated within a single record first. This allows a single
    trial to echo its own identifier across aliases while catching cross-record spoofing
    where one record sets ``trial_id`` and another reuses the same value under ``id``.
    """
    per_task: dict[str, str] = {}
    global_ids: dict[str, str] = {}
    primary: str | None = None
    for key in _PER_TASK_ATTEMPT_KEYS:
        val = result.get(key)
        norm: str | None = None
        if isinstance(val, str) and val.strip():
            norm = val.strip()
        elif isinstance(val, int) and not isinstance(val, bool):
            norm = str(val)
        if norm is not None:
            canon_val = norm.casefold()
            per_task.setdefault(canon_val, key)
            if key in _GLOBAL_TRIAL_IDENTITY_KEYS:
                global_ids.setdefault(canon_val, key)
            if primary is None:
                primary = f"{key}={norm}"
    dir_suffix = (
        trial_dir.name.split("__", 1)[1].strip()
        if "__" in trial_dir.name and trial_dir.name.split("__", 1)[1].strip()
        else trial_dir.name
    )
    if not per_task:
        per_task[dir_suffix.casefold()] = "dir_suffix"
    if primary is None:
        primary = dir_suffix
    return primary, per_task, global_ids


def _validated_pinned_official_sha256() -> str | None:
    """Return the validated repository-pinned SHA-256 digest, or ``None`` if unpinned."""
    raw = (OFFICIAL_V1_1_MANIFEST_SHA256 or "").strip().lower()
    if not raw:
        return None
    if len(raw) != 64 or any(c not in "0123456789abcdef" for c in raw):
        raise ValueError(
            "Invalid module-pinned OFFICIAL_V1_1_MANIFEST_SHA256: "
            f"{OFFICIAL_V1_1_MANIFEST_SHA256!r}"
        )
    return raw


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
    official_v1_1_tasks: Iterable[str] | None = None,
    official_v1_1_manifest: Path | None = None,
    official_v1_1_manifest_sha256: str | None = None,
    allow_incomplete: bool = False,
    sample_mode: bool = False,
    full_benchmark_task_count: int = OFFICIAL_FULL_BENCHMARK_TASK_COUNT,
) -> dict[str, Any]:
    """Aggregate a Harbor GDP.pdf job directory per official scoring conventions.

    Scoring conventions (``surge-ai/gdp-pdf`` README):
    1. A trial passes iff ``exception_info`` is unset and
       ``verifier_result.rewards.reward == 1`` (with ``reward`` strictly finite in ``[0, 1]``
       and not a boolean).
    2. Task score = pass rate over ``expected_attempts`` distinct attempts (official: 5).
    3. Genuine Harbor exceptions (``exception_info`` carrying meaningful type/message/traceback
       evidence) count as failed attempts; null-only exception payloads, empty dicts, or
       malformed ``result.json`` payloads without an explicit exception are rejected.
    4. Domain score = unweighted mean of task scores within that domain.
    5. Benchmark score = unweighted mean of all task scores.

    Official v1.1 manifest verification (independently trusted root):
    - Caller-supplied manifests or digests NEVER self-certify as official.
    - Official ``gdp_pdf_score`` / ``domain_*`` metrics are emitted ONLY when:
      (a) the repository-pinned ``OFFICIAL_V1_1_MANIFEST_SHA256`` constant is set,
      (b) ``expected_task_set`` has exact size 100, contains the canonical public v1.1 task IDs,
          and its SHA-256 digest equals the repository-pinned ``OFFICIAL_V1_1_MANIFEST_SHA256``
          (plus any optional ``official_v1_1_manifest``/``official_v1_1_tasks`` cross-check),
      (c) ``expected_attempts == 5`` with 5 distinct valid attempts per task (alias-normalized
          across ``id``/``trial_id``/``run_id``/``uuid``/``trial_name``/``attempt_id``), zero
          missing, unexpected, unscored, malformed, or duplicate-attempt trials, and
          ``sample_mode=False``.
    """
    if expected_attempts < 1:
        raise ValueError(f"expected_attempts must be >= 1, got {expected_attempts}")
    if full_benchmark_task_count != OFFICIAL_FULL_BENCHMARK_TASK_COUNT:
        raise ValueError(
            f"Official GDP.pdf v1.1 requires exactly {OFFICIAL_FULL_BENCHMARK_TASK_COUNT} tasks; "
            f"overriding full_benchmark_task_count={full_benchmark_task_count} is not permitted "
            "(use sample_mode=True for non-official subsets)."
        )
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Harbor job directory not found: {job_dir}")

    spec_count = sum(x is not None for x in (expected_tasks, tasks_path, expected_tasks_manifest))
    if spec_count > 1:
        raise ValueError(
            "Pass at most one of expected_tasks, tasks_path, or expected_tasks_manifest."
        )
    if official_v1_1_tasks is not None and official_v1_1_manifest is not None:
        raise ValueError("Pass at most one of official_v1_1_tasks or official_v1_1_manifest.")

    # Official trust root MUST come from repository-pinned OFFICIAL_V1_1_MANIFEST_SHA256;
    # runtime caller arguments may only cross-check against it, never override or self-certify.
    pinned_sha = _validated_pinned_official_sha256()
    caller_sha = (official_v1_1_manifest_sha256 or "").strip().lower() or None
    if caller_sha is not None:
        if pinned_sha is None:
            raise ValueError(
                "Cannot verify official GDP.pdf v1.1 manifest via caller-supplied "
                "official_v1_1_manifest_sha256 while module-pinned OFFICIAL_V1_1_MANIFEST_SHA256 "
                "is unset; caller-supplied digests are not independently trusted."
            )
        if caller_sha != pinned_sha:
            raise ValueError(
                "Caller-supplied official_v1_1_manifest_sha256 does not match repository-pinned "
                "OFFICIAL_V1_1_MANIFEST_SHA256."
            )

    canonical_v1_1_set: set[str] | None = None
    canonical_source: str | None = None
    if official_v1_1_manifest is not None or official_v1_1_tasks is not None:
        if pinned_sha is None:
            raise ValueError(
                "Cannot verify official GDP.pdf v1.1 manifest via caller-supplied "
                "official_v1_1_manifest/official_v1_1_tasks while module-pinned "
                "OFFICIAL_V1_1_MANIFEST_SHA256 is unset; official manifest must be "
                "independently pinned."
            )
        if official_v1_1_manifest is not None:
            canonical_v1_1_set = set(load_expected_tasks_manifest(official_v1_1_manifest))
            canonical_source = f"pinned_sha256+official_manifest:{official_v1_1_manifest}"
        else:
            assert official_v1_1_tasks is not None
            canonical_v1_1_set = {str(t).strip() for t in official_v1_1_tasks if str(t).strip()}
            canonical_source = "pinned_sha256+official_v1_1_tasks"
        if compute_task_manifest_sha256(canonical_v1_1_set) != pinned_sha:
            raise ValueError(
                "official_v1_1_tasks/manifest does not match repository-pinned "
                "OFFICIAL_V1_1_MANIFEST_SHA256."
            )
    elif pinned_sha is not None:
        canonical_source = "pinned_sha256"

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
    seen_attempt_ids: dict[str, set[str]] = collections.defaultdict(set)
    seen_task_identities: dict[str, dict[str, tuple[str, str]]] = collections.defaultdict(dict)
    seen_global_trial_identities: dict[str, tuple[str, str]] = {}
    unscored_by_task: dict[str, list[str]] = collections.defaultdict(list)
    unscored_trial_dirs: list[str] = []
    malformed_result_files: list[str] = []
    malformed_result_reasons: dict[str, str] = {}
    duplicate_attempt_trials: list[str] = []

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
            malformed_result_reasons[trial_dir.name] = "json_decode_error"
            unscored_by_task[_task_id_from_dir(trial_dir)].append(trial_dir.name)
            continue
        if not isinstance(data, dict):
            malformed_result_files.append(trial_dir.name)
            malformed_result_reasons[trial_dir.name] = f"not_dict:{type(data).__name__}"
            unscored_by_task[_task_id_from_dir(trial_dir)].append(trial_dir.name)
            continue
        task_id = _task_id_from_result(data, trial_dir)
        parsed_trial, err_reason = _parse_trial_result(data)
        if parsed_trial is None:
            malformed_result_files.append(trial_dir.name)
            malformed_result_reasons[trial_dir.name] = err_reason or "malformed_result"
            unscored_by_task[task_id].append(trial_dir.name)
            continue
        att_id, task_identities, global_identities = _attempt_identities_from_result(
            data, trial_dir
        )
        dup_reasons: list[str] = []
        for canon_val, key in task_identities.items():
            if canon_val in seen_task_identities[task_id]:
                prev_dir, prev_key = seen_task_identities[task_id][canon_val]
                dup_reasons.append(
                    f"task_{key}={canon_val} (conflicts with {prev_key} in {prev_dir})"
                )
        for canon_val, key in global_identities.items():
            if canon_val in seen_global_trial_identities:
                prev_dir, prev_key = seen_global_trial_identities[canon_val]
                dup_reasons.append(
                    f"global_{key}={canon_val} (conflicts with {prev_key} in {prev_dir})"
                )
        if dup_reasons:
            duplicate_attempt_trials.append(f"{trial_dir.name} ({', '.join(dup_reasons)})")
            unscored_by_task[task_id].append(trial_dir.name)
            continue
        seen_attempt_ids[task_id].add(att_id)
        for canon_val, key in task_identities.items():
            seen_task_identities[task_id][canon_val] = (trial_dir.name, key)
        for canon_val, key in global_identities.items():
            seen_global_trial_identities[canon_val] = (trial_dir.name, key)
        by_task[task_id].append(parsed_trial)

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
        and not duplicate_attempt_trials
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
        if duplicate_attempt_trials:
            problems.append(
                f"duplicate_attempt_trials={len(duplicate_attempt_trials)} "
                f"({duplicate_attempt_trials[:5]})"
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
            "distinct_attempts": len(seen_attempt_ids.get(task_id, set())),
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

    manifest_sha256 = (
        compute_task_manifest_sha256(expected_task_set) if expected_task_set is not None else None
    )
    official_manifest_verified = False
    if (
        pinned_sha is not None
        and expected_task_set is not None
        and len(expected_task_set) == OFFICIAL_FULL_BENCHMARK_TASK_COUNT
        and expected_attempts == OFFICIAL_FULL_BENCHMARK_ATTEMPTS
        and OFFICIAL_V1_1_PUBLIC_SAMPLE_TASKS.issubset(expected_task_set)
        and manifest_sha256 == pinned_sha
    ):
        if canonical_v1_1_set is not None:
            official_manifest_verified = (
                len(canonical_v1_1_set) == OFFICIAL_FULL_BENCHMARK_TASK_COUNT
                and OFFICIAL_V1_1_PUBLIC_SAMPLE_TASKS.issubset(canonical_v1_1_set)
                and expected_task_set == canonical_v1_1_set
            )
        else:
            official_manifest_verified = True

    if expected_task_set is None:
        evaluation_scope = "unmanifested_sample"
    elif sample_mode:
        evaluation_scope = "sample_subset"
    elif official_manifest_verified:
        evaluation_scope = "full_benchmark"
    elif len(expected_task_set) < OFFICIAL_FULL_BENCHMARK_TASK_COUNT:
        evaluation_scope = "sample_subset"
    else:
        evaluation_scope = "non_official_manifest"

    is_official_benchmark = (
        evaluation_scope == "full_benchmark"
        and official_manifest_verified
        and is_complete
        and total_completed_trials
        == OFFICIAL_FULL_BENCHMARK_TASK_COUNT * OFFICIAL_FULL_BENCHMARK_ATTEMPTS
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
        "official_manifest_verified": official_manifest_verified,
        "official_canonical_source": canonical_source or ("pinned_sha256" if pinned_sha else None),
        "expected_tasks_manifest_source": manifest_source,
        "expected_tasks_manifest_sha256": manifest_sha256,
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
        "malformed_result_reasons": malformed_result_reasons,
        "duplicate_attempt_trials": duplicate_attempt_trials,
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
    ap.add_argument(
        "--official-v1-1-manifest",
        type=Path,
        default=None,
        help=(
            "Optional local canonical 100-task GDP.pdf v1.1 manifest to cross-check against "
            "the repository-pinned OFFICIAL_V1_1_MANIFEST_SHA256."
        ),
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
            official_v1_1_manifest=args.official_v1_1_manifest,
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
