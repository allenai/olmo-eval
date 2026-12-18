"""Unit tests for the GDP.pdf Harbor wrapper and official scoring aggregator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "gdp_pdf" / "run_gdp_pdf.py"
_SPEC = importlib.util.spec_from_file_location("run_gdp_pdf", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def _write_trial(
    job_dir: Path,
    dir_name: str,
    task_name: str,
    *,
    reward: float | None = 1.0,
    exception_info: dict | None = None,
) -> None:
    d = job_dir / dir_name
    d.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "task_name": task_name,
        "exception_info": exception_info,
        "verifier_result": {"rewards": {} if reward is None else {"reward": reward}},
    }
    (d / "result.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_tasks_dir(root: Path, task_ids: list[str]) -> Path:
    tasks_dir = root / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for tid in task_ids:
        td = tasks_dir / tid
        td.mkdir()
        (td / "task.toml").write_text("[task]\nname = 'test'\n", encoding="utf-8")
    return tasks_dir


def test_extract_domain() -> None:
    assert _MOD.extract_domain("engineering_62d86273") == "engineering"
    assert _MOD.extract_domain("finance_investing_14482bbd") == "finance_investing"
    assert _MOD.extract_domain("legal_compliance_abcd1234") == "legal_compliance"


def test_discover_expected_tasks(tmp_path: Path) -> None:
    tasks_dir = _make_tasks_dir(tmp_path, ["finance_investing_14482bbd", "engineering_62d86273"])
    assert _MOD.discover_expected_tasks(tasks_dir) == [
        "engineering_62d86273",
        "finance_investing_14482bbd",
    ]
    assert _MOD.discover_expected_tasks(tasks_dir / "engineering_62d86273") == [
        "engineering_62d86273"
    ]


def test_build_harbor_command_flags() -> None:
    cmd = _MOD.build_harbor_command(
        tasks_path=Path("/tmp/gdp/tasks"),
        model="openai/molmo-v9",
        llm_host="vllm.internal",
        attempts=5,
        supports_vision_override=True,
        api_mode="chat",
    )
    assert cmd[:4] == ["uv", "run", "--locked", "harbor"]
    assert "--allow-agent-host" in cmd
    assert "vllm.internal" in cmd
    assert 'capability_overrides={"supports_vision": true}' in cmd
    assert "environment_inventory=false" in cmd
    assert "-k" in cmd and cmd[cmd.index("-k") + 1] == "5"
    assert _MOD.OFFICIAL_EXTRA_INSTRUCTION in cmd


def test_aggregate_gdp_pdf_results_complete(tmp_path: Path) -> None:
    tasks_dir = _make_tasks_dir(tmp_path, ["engineering_62d86273", "finance_investing_14482bbd"])
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    # engineering: 2 passes, 1 partial (fail), 1 errored (fail), 1 zero (fail) -> 2/5
    _write_trial(job_dir, "engineering_62d86273__t1", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t2", "engineering_62d86273", reward=0.8)
    _write_trial(
        job_dir,
        "engineering_62d86273__t3",
        "engineering_62d86273",
        reward=1.0,
        exception_info={"type": "TimeoutError"},
    )
    _write_trial(job_dir, "engineering_62d86273__t4", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t5", "engineering_62d86273", reward=0.0)

    # finance_investing: 5/5 passes -> 1.0
    for i in range(1, 6):
        _write_trial(
            job_dir,
            f"finance_investing_14482bbd__t{i}",
            "finance_investing_14482bbd",
            reward=1.0,
        )

    summary = _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5, tasks_path=tasks_dir)
    assert summary["is_complete"] is True
    assert summary["completion_rate"] == pytest.approx(1.0)
    assert summary["num_tasks"] == 2
    assert summary["num_expected_tasks"] == 2
    assert summary["num_trials"] == 10
    assert summary["num_errored_trials"] == 1
    assert summary["domain_scores"]["engineering"] == pytest.approx(0.4)
    assert summary["domain_scores"]["finance_investing"] == pytest.approx(1.0)
    assert summary["metrics"]["gdp_pdf_score"] == pytest.approx(0.7)


def test_aggregate_fails_closed_on_under_attempted_and_scores_zero_when_allowed(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    # Only 2 passing attempts out of expected 5 (would falsely score 1.0 without completeness check)
    _write_trial(job_dir, "engineering_62d86273__t1", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t2", "engineering_62d86273", reward=1.0)

    with pytest.raises(ValueError, match="under_attempted_tasks"):
        _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5)

    summary = _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5, allow_incomplete=True)
    assert summary["is_complete"] is False
    assert summary["completion_rate"] == pytest.approx(0.4)
    assert "engineering_62d86273" in summary["under_attempted_tasks"]
    assert summary["task_scores"]["engineering_62d86273"]["missing_attempts"] == 3
    # 2 passes / 5 expected attempts = 0.4, NOT 2/2 = 1.0
    assert summary["metrics"]["gdp_pdf_score"] == pytest.approx(0.4)


def test_aggregate_fails_closed_on_missing_expected_task(tmp_path: Path) -> None:
    tasks_dir = _make_tasks_dir(
        tmp_path,
        [
            "engineering_62d86273",
            "finance_investing_14482bbd",
            "legal_compliance_deadbeef",
        ],
    )
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    for i in range(1, 6):
        _write_trial(
            job_dir,
            f"engineering_62d86273__t{i}",
            "engineering_62d86273",
            reward=1.0,
        )

    with pytest.raises(ValueError, match="missing_tasks"):
        _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5, tasks_path=tasks_dir)

    summary = _MOD.aggregate_gdp_pdf_results(
        job_dir, expected_attempts=5, tasks_path=tasks_dir, allow_incomplete=True
    )
    assert summary["is_complete"] is False
    assert summary["missing_tasks"] == [
        "finance_investing_14482bbd",
        "legal_compliance_deadbeef",
    ]
    assert summary["num_tasks"] == 3
    assert summary["domain_scores"]["engineering"] == pytest.approx(1.0)
    assert summary["domain_scores"]["finance_investing"] == pytest.approx(0.0)
    assert summary["domain_scores"]["legal_compliance"] == pytest.approx(0.0)
    # 1 task @ 1.0 + 2 missing tasks @ 0.0 -> 1/3
    assert summary["metrics"]["gdp_pdf_score"] == pytest.approx(1.0 / 3.0)


def test_aggregate_fails_closed_on_unscored_and_malformed_trial_dirs(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    _write_trial(job_dir, "engineering_62d86273__t1", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t2", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t3", "engineering_62d86273", reward=1.0)
    # Crashed trial dir with no result.json
    (job_dir / "engineering_62d86273__t4").mkdir()
    # Corrupted trial dir with malformed result.json
    d5 = job_dir / "engineering_62d86273__t5"
    d5.mkdir()
    (d5 / "result.json").write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="unscored_trial_dirs"):
        _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5)

    summary = _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5, allow_incomplete=True)
    assert summary["is_complete"] is False
    assert summary["unscored_trial_dirs"] == ["engineering_62d86273__t4"]
    assert summary["malformed_result_files"] == ["engineering_62d86273__t5"]
    assert summary["metrics"]["gdp_pdf_score"] == pytest.approx(0.6)


def test_aggregate_fails_closed_on_over_attempted_and_empty_job(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no scored trials found"):
        _MOD.aggregate_gdp_pdf_results(empty_dir, expected_attempts=5)

    over_dir = tmp_path / "over"
    over_dir.mkdir()
    for i in range(1, 7):
        _write_trial(
            over_dir,
            f"engineering_62d86273__t{i}",
            "engineering_62d86273",
            reward=1.0 if i <= 3 else 0.0,
        )
    with pytest.raises(ValueError, match="over_attempted_tasks"):
        _MOD.aggregate_gdp_pdf_results(over_dir, expected_attempts=5)

    summary = _MOD.aggregate_gdp_pdf_results(over_dir, expected_attempts=5, allow_incomplete=True)
    assert summary["is_complete"] is False
    assert "engineering_62d86273" in summary["over_attempted_tasks"]
    # 3 passes / 6 actual trials (denom = max(5, 6)) = 0.5
    assert summary["metrics"]["gdp_pdf_score"] == pytest.approx(0.5)


def test_aggregate_rejects_unexpected_task_even_with_allow_incomplete(tmp_path: Path) -> None:
    tasks_dir = _make_tasks_dir(tmp_path, ["engineering_62d86273"])
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    for i in range(1, 6):
        _write_trial(
            job_dir,
            f"engineering_62d86273__t{i}",
            "engineering_62d86273",
            reward=1.0,
        )
    _write_trial(
        job_dir,
        "finance_investing_14482bbd__t1",
        "finance_investing_14482bbd",
        reward=1.0,
    )
    with pytest.raises(ValueError, match="Unexpected task IDs"):
        _MOD.aggregate_gdp_pdf_results(
            job_dir, expected_attempts=5, tasks_path=tasks_dir, allow_incomplete=True
        )
