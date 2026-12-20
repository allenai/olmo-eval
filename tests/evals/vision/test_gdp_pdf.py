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


def _canonical_v1_1_fixture_ids() -> list[str]:
    """Build a 100-task canonical fixture set with both public v1.1 tasks plus 98 domain IDs."""
    return sorted(
        ["engineering_62d86273", "finance_investing_14482bbd"]
        + [f"domain{i % 10}_{i:08x}" for i in range(98)]
    )


def _write_trial(
    job_dir: Path,
    dir_name: str,
    task_name: str,
    *,
    reward: float | bool | str | None = 1.0,
    exception_info: dict | str | None = None,
    trial_id: str | None = None,
) -> None:
    d = job_dir / dir_name
    d.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "task_name": task_name,
        "exception_info": exception_info,
        "verifier_result": {"rewards": {} if reward is None else {"reward": reward}},
    }
    if trial_id is not None:
        payload["trial_id"] = trial_id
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


def test_discover_expected_tasks_and_manifest_loaders(tmp_path: Path) -> None:
    tasks_dir = _make_tasks_dir(tmp_path, ["finance_investing_14482bbd", "engineering_62d86273"])
    assert _MOD.discover_expected_tasks(tasks_dir) == [
        "engineering_62d86273",
        "finance_investing_14482bbd",
    ]
    assert _MOD.discover_expected_tasks(tasks_dir / "engineering_62d86273") == [
        "engineering_62d86273"
    ]

    m_json = tmp_path / "tasks.json"
    m_json.write_text(
        json.dumps({"tasks": ["finance_investing_14482bbd", "engineering_62d86273"]}),
        encoding="utf-8",
    )
    assert _MOD.load_expected_tasks_manifest(m_json) == [
        "engineering_62d86273",
        "finance_investing_14482bbd",
    ]

    m_txt = tmp_path / "tasks.txt"
    m_txt.write_text(
        "# comment\nfinance_investing_14482bbd\nengineering_62d86273\n",
        encoding="utf-8",
    )
    assert _MOD.load_expected_tasks_manifest(m_txt) == [
        "engineering_62d86273",
        "finance_investing_14482bbd",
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


def test_aggregate_requires_manifest_for_single_task_5_attempt_run(tmp_path: Path) -> None:
    """Regression test: omitting tasks_path/expected_tasks on a 1-task, 5-attempt run MUST
    NEVER return is_complete=True or an official 100% benchmark score."""
    job_dir = tmp_path / "single_task_job"
    job_dir.mkdir()
    for i in range(1, 6):
        _write_trial(
            job_dir,
            f"engineering_62d86273__t{i}",
            "engineering_62d86273",
            reward=1.0,
        )

    with pytest.raises(ValueError, match="expected-task manifest"):
        _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5)

    # Even with allow_incomplete=True alone (without explicit sample_mode=True), still fail closed!
    with pytest.raises(ValueError, match="expected-task manifest"):
        _MOD.aggregate_gdp_pdf_results(job_dir, expected_attempts=5, allow_incomplete=True)

    # Explicit sample_mode=True + allow_incomplete=True marks unmanifested_sample & incomplete
    summary = _MOD.aggregate_gdp_pdf_results(
        job_dir, expected_attempts=5, allow_incomplete=True, sample_mode=True
    )
    assert summary["is_complete"] is False
    assert summary["is_official_benchmark"] is False
    assert summary["evaluation_scope"] == "unmanifested_sample"
    assert "gdp_pdf_score" not in summary["metrics"]
    assert summary["metrics"]["gdp_pdf_sample_score"] == pytest.approx(1.0)


def test_aggregate_distinguishes_sample_subset_vs_full_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2-task manifested run -> complete sample_subset, NOT official full_benchmark!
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

    sample_summary = _MOD.aggregate_gdp_pdf_results(
        job_dir, expected_attempts=5, tasks_path=tasks_dir
    )
    assert sample_summary["is_complete"] is True
    assert sample_summary["evaluation_scope"] == "sample_subset"
    assert sample_summary["is_official_benchmark"] is False
    assert "gdp_pdf_score" not in sample_summary["metrics"]
    assert sample_summary["metrics"]["gdp_pdf_sample_score"] == pytest.approx(0.7)
    assert sample_summary["domain_scores"]["engineering"] == pytest.approx(0.4)
    assert sample_summary["domain_scores"]["finance_investing"] == pytest.approx(1.0)

    # Full 100-task run verified against pinned canonical v1.1 manifest -> official full_benchmark!
    full_ids = _canonical_v1_1_fixture_ids()
    full_manifest = tmp_path / "official_100.json"
    full_manifest.write_text(json.dumps(full_ids), encoding="utf-8")
    full_job = tmp_path / "full_job"
    full_job.mkdir()
    for tid in full_ids:
        for k in range(1, 6):
            _write_trial(full_job, f"{tid}__t{k}", tid, reward=1.0 if k <= 3 else 0.0)

    # Without pinning canonical v1.1 identity, even 100 tasks stays non_official_manifest!
    unpinned_summary = _MOD.aggregate_gdp_pdf_results(
        full_job, expected_attempts=5, expected_tasks_manifest=full_manifest
    )
    assert unpinned_summary["is_complete"] is True
    assert unpinned_summary["official_manifest_verified"] is False
    assert unpinned_summary["is_official_benchmark"] is False
    assert unpinned_summary["evaluation_scope"] == "non_official_manifest"
    assert "gdp_pdf_score" not in unpinned_summary["metrics"]

    # Without repository-pinned OFFICIAL_V1_1_MANIFEST_SHA256, caller self-certification MUST fail!
    with pytest.raises(ValueError, match="independently pinned"):
        _MOD.aggregate_gdp_pdf_results(
            full_job,
            expected_attempts=5,
            expected_tasks_manifest=full_manifest,
            official_v1_1_manifest=full_manifest,
        )

    # With repository-pinned OFFICIAL_V1_1_MANIFEST_SHA256 -> official full_benchmark!
    full_sha = _MOD.compute_task_manifest_sha256(full_ids)
    monkeypatch.setattr(_MOD, "OFFICIAL_V1_1_MANIFEST_SHA256", full_sha)
    full_summary = _MOD.aggregate_gdp_pdf_results(
        full_job,
        expected_attempts=5,
        expected_tasks_manifest=full_manifest,
        official_v1_1_manifest=full_manifest,
    )
    assert full_summary["is_complete"] is True
    assert full_summary["official_manifest_verified"] is True
    assert full_summary["evaluation_scope"] == "full_benchmark"
    assert full_summary["is_official_benchmark"] is True
    assert full_summary["num_expected_tasks"] == 100
    assert full_summary["num_trials"] == 500
    assert full_summary["metrics"]["gdp_pdf_score"] == pytest.approx(0.6)


def test_aggregate_fails_closed_on_under_attempted_and_scores_zero_when_allowed(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    _write_trial(job_dir, "engineering_62d86273__t1", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t2", "engineering_62d86273", reward=1.0)

    with pytest.raises(ValueError, match="under_attempted_tasks"):
        _MOD.aggregate_gdp_pdf_results(
            job_dir, expected_attempts=5, expected_tasks=["engineering_62d86273"]
        )

    summary = _MOD.aggregate_gdp_pdf_results(
        job_dir,
        expected_attempts=5,
        expected_tasks=["engineering_62d86273"],
        allow_incomplete=True,
    )
    assert summary["is_complete"] is False
    assert summary["is_official_benchmark"] is False
    assert summary["evaluation_scope"] == "sample_subset"
    assert summary["completion_rate"] == pytest.approx(0.4)
    assert "engineering_62d86273" in summary["under_attempted_tasks"]
    assert summary["task_scores"]["engineering_62d86273"]["missing_attempts"] == 3
    assert summary["metrics"]["gdp_pdf_sample_score"] == pytest.approx(0.4)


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
    assert summary["metrics"]["gdp_pdf_sample_score"] == pytest.approx(1.0 / 3.0)


def test_aggregate_fails_closed_on_unscored_and_malformed_trial_dirs(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    _write_trial(job_dir, "engineering_62d86273__t1", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t2", "engineering_62d86273", reward=1.0)
    _write_trial(job_dir, "engineering_62d86273__t3", "engineering_62d86273", reward=1.0)
    (job_dir / "engineering_62d86273__t4").mkdir()
    d5 = job_dir / "engineering_62d86273__t5"
    d5.mkdir()
    (d5 / "result.json").write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="unscored_trial_dirs"):
        _MOD.aggregate_gdp_pdf_results(
            job_dir, expected_attempts=5, expected_tasks=["engineering_62d86273"]
        )

    summary = _MOD.aggregate_gdp_pdf_results(
        job_dir,
        expected_attempts=5,
        expected_tasks=["engineering_62d86273"],
        allow_incomplete=True,
    )
    assert summary["is_complete"] is False
    assert summary["unscored_trial_dirs"] == ["engineering_62d86273__t4"]
    assert summary["malformed_result_files"] == ["engineering_62d86273__t5"]
    assert summary["metrics"]["gdp_pdf_sample_score"] == pytest.approx(0.6)


def test_aggregate_fails_closed_on_over_attempted_and_empty_job(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no scored trials found"):
        _MOD.aggregate_gdp_pdf_results(
            empty_dir, expected_attempts=5, expected_tasks=["engineering_62d86273"]
        )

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
        _MOD.aggregate_gdp_pdf_results(
            over_dir, expected_attempts=5, expected_tasks=["engineering_62d86273"]
        )

    summary = _MOD.aggregate_gdp_pdf_results(
        over_dir,
        expected_attempts=5,
        expected_tasks=["engineering_62d86273"],
        allow_incomplete=True,
    )
    assert summary["is_complete"] is False
    assert "engineering_62d86273" in summary["over_attempted_tasks"]
    assert summary["metrics"]["gdp_pdf_sample_score"] == pytest.approx(0.5)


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


def test_aggregate_never_emits_official_metric_on_incomplete_empty_oversized_or_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Official `gdp_pdf_score` / `domain_*` keys MUST ONLY be emitted for complete runs
    verified against repository-pinned canonical v1.1 100-task identity & 5 distinct attempts."""
    tasks_100 = _canonical_v1_1_fixture_ids()
    pinned_sha = _MOD.compute_task_manifest_sha256(tasks_100)
    monkeypatch.setattr(_MOD, "OFFICIAL_V1_1_MANIFEST_SHA256", pinned_sha)

    # 1. Empty job dir with pinned canonical 100-task manifest under allow_incomplete=True
    empty_dir = tmp_path / "empty_official"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no scored trials found"):
        _MOD.aggregate_gdp_pdf_results(
            empty_dir,
            expected_attempts=5,
            expected_tasks=tasks_100,
            official_v1_1_manifest_sha256=pinned_sha,
        )

    s_empty = _MOD.aggregate_gdp_pdf_results(
        empty_dir,
        expected_attempts=5,
        expected_tasks=tasks_100,
        official_v1_1_manifest_sha256=pinned_sha,
        allow_incomplete=True,
    )
    assert s_empty["is_complete"] is False
    assert s_empty["is_official_benchmark"] is False
    assert s_empty["evaluation_scope"] == "full_benchmark"
    assert s_empty["num_trials"] == 0
    assert "gdp_pdf_score" not in s_empty["metrics"]
    assert not any(k.startswith("domain_") for k in s_empty["metrics"])
    assert s_empty["metrics"]["gdp_pdf_incomplete_score"] == 0.0
    assert s_empty["metrics"]["incomplete_domain_engineering"] == 0.0

    # 2. Partial official 100-task run (1 task scored, 99 missing) under allow_incomplete=True
    partial_dir = tmp_path / "partial_official"
    partial_dir.mkdir()
    for a in range(1, 6):
        _write_trial(partial_dir, f"{tasks_100[0]}__t{a}", tasks_100[0], reward=1.0)
    s_part = _MOD.aggregate_gdp_pdf_results(
        partial_dir,
        expected_attempts=5,
        expected_tasks=tasks_100,
        official_v1_1_manifest_sha256=pinned_sha,
        allow_incomplete=True,
    )
    assert s_part["is_complete"] is False
    assert s_part["is_official_benchmark"] is False
    assert "gdp_pdf_score" not in s_part["metrics"]
    assert s_part["metrics"]["gdp_pdf_incomplete_score"] == pytest.approx(0.01)

    # 3. Oversized manifest (101 tasks, all 5 attempts complete) -> NOT official full_benchmark!
    tasks_101 = tasks_100 + ["engineering_deadbeef"]
    over_man_dir = tmp_path / "oversized_manifest"
    over_man_dir.mkdir()
    for tid in tasks_101:
        for a in range(1, 6):
            _write_trial(over_man_dir, f"{tid}__t{a}", tid, reward=1.0)
    s_over_man = _MOD.aggregate_gdp_pdf_results(
        over_man_dir,
        expected_attempts=5,
        expected_tasks=tasks_101,
        official_v1_1_manifest_sha256=pinned_sha,
    )
    assert s_over_man["is_complete"] is True
    assert s_over_man["is_official_benchmark"] is False
    assert s_over_man["evaluation_scope"] == "non_official_manifest"
    assert "gdp_pdf_score" not in s_over_man["metrics"]
    assert s_over_man["metrics"]["gdp_pdf_sample_score"] == pytest.approx(1.0)

    # 4. Non-standard oversized attempts (100 tasks x 6 attempts) -> NOT official full_benchmark!
    over_att_dir = tmp_path / "oversized_attempts"
    over_att_dir.mkdir()
    for tid in tasks_100:
        for a in range(1, 7):
            _write_trial(over_att_dir, f"{tid}__t{a}", tid, reward=1.0)
    s_over_att = _MOD.aggregate_gdp_pdf_results(
        over_att_dir,
        expected_attempts=6,
        expected_tasks=tasks_100,
        official_v1_1_manifest_sha256=pinned_sha,
    )
    assert s_over_att["is_complete"] is True
    assert s_over_att["is_official_benchmark"] is False
    assert s_over_att["evaluation_scope"] == "non_official_manifest"
    assert "gdp_pdf_score" not in s_over_att["metrics"]
    assert s_over_att["metrics"]["gdp_pdf_sample_score"] == pytest.approx(1.0)

    # 5. Exact pinned canonical 100 tasks x 5 distinct attempts -> ONLY case emitting gdp_pdf_score!
    ok_dir = tmp_path / "complete_official"
    ok_dir.mkdir()
    for tid in tasks_100:
        for a in range(1, 6):
            _write_trial(ok_dir, f"{tid}__t{a}", tid, reward=1.0)
    s_ok = _MOD.aggregate_gdp_pdf_results(
        ok_dir,
        expected_attempts=5,
        expected_tasks=tasks_100,
        official_v1_1_manifest_sha256=pinned_sha,
    )
    assert s_ok["is_complete"] is True
    assert s_ok["official_manifest_verified"] is True
    assert s_ok["is_official_benchmark"] is True
    assert s_ok["evaluation_scope"] == "full_benchmark"
    assert s_ok["metrics"]["gdp_pdf_score"] == pytest.approx(1.0)
    assert s_ok["metrics"]["domain_engineering"] == pytest.approx(1.0)

    # 6. Same 100x5 dir with sample_mode=True -> NEVER emits gdp_pdf_score!
    s_samp = _MOD.aggregate_gdp_pdf_results(
        ok_dir,
        expected_attempts=5,
        expected_tasks=tasks_100,
        official_v1_1_manifest_sha256=pinned_sha,
        sample_mode=True,
    )
    assert s_samp["is_official_benchmark"] is False
    assert s_samp["evaluation_scope"] == "sample_subset"
    assert "gdp_pdf_score" not in s_samp["metrics"]


def test_adversarial_invented_ids_same_size_substitution_and_empty_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial controls: 100 invented IDs, caller self-certification, same-size 1-task swap,
    missing canonical public IDs, and 500 empty `{}` result objects MUST ALL be rejected."""
    canon_ids = _canonical_v1_1_fixture_ids()
    canon_sha = _MOD.compute_task_manifest_sha256(canon_ids)

    # A. 100 invented task IDs x 5 synthetic trials (no pinned official v1.1 identity)
    invented_ids = [f"fake_domain_{i:04d}" for i in range(100)]
    inv_dir = tmp_path / "invented_100"
    inv_dir.mkdir()
    for tid in invented_ids:
        for k in range(1, 6):
            _write_trial(inv_dir, f"{tid}__t{k}", tid, reward=1.0)
    s_inv = _MOD.aggregate_gdp_pdf_results(
        inv_dir, expected_attempts=5, expected_tasks=invented_ids
    )
    assert s_inv["is_official_benchmark"] is False
    assert s_inv["official_manifest_verified"] is False
    assert s_inv["evaluation_scope"] == "non_official_manifest"
    assert "gdp_pdf_score" not in s_inv["metrics"]

    # Caller trying to self-certify via official_v1_1_manifest_sha256 while unpinned MUST raise!
    fake_sha = _MOD.compute_task_manifest_sha256(invented_ids)
    with pytest.raises(ValueError, match="not independently trusted"):
        _MOD.aggregate_gdp_pdf_results(
            inv_dir,
            expected_attempts=5,
            expected_tasks=invented_ids,
            official_v1_1_manifest_sha256=fake_sha,
        )

    # Even if OFFICIAL_V1_1_MANIFEST_SHA256 were pinned to invented IDs lacking the 2 public tasks:
    monkeypatch.setattr(_MOD, "OFFICIAL_V1_1_MANIFEST_SHA256", fake_sha)
    s_inv_pinned = _MOD.aggregate_gdp_pdf_results(
        inv_dir,
        expected_attempts=5,
        expected_tasks=invented_ids,
    )
    assert s_inv_pinned["is_official_benchmark"] is False
    assert s_inv_pinned["official_manifest_verified"] is False
    assert "gdp_pdf_score" not in s_inv_pinned["metrics"]

    # Pin the canonical v1.1 digest in the module for the remaining substitution/empty-obj checks.
    monkeypatch.setattr(_MOD, "OFFICIAL_V1_1_MANIFEST_SHA256", canon_sha)

    # Caller passing a mismatched digest against the repository-pinned digest MUST raise!
    with pytest.raises(ValueError, match="does not match repository-pinned"):
        _MOD.aggregate_gdp_pdf_results(
            inv_dir,
            expected_attempts=5,
            expected_tasks=invented_ids,
            official_v1_1_manifest_sha256=fake_sha,
        )

    # B. Same-size (100-task) substitution: swap 1 of 100 tasks against pinned canonical v1.1 set
    swapped_ids = sorted(canon_ids[:-1] + ["domain0_ffffffff"])
    swap_dir = tmp_path / "swapped_100"
    swap_dir.mkdir()
    for tid in swapped_ids:
        for k in range(1, 6):
            _write_trial(swap_dir, f"{tid}__t{k}", tid, reward=1.0)
    s_swap = _MOD.aggregate_gdp_pdf_results(
        swap_dir,
        expected_attempts=5,
        expected_tasks=swapped_ids,
        official_v1_1_tasks=canon_ids,
        official_v1_1_manifest_sha256=canon_sha,
    )
    assert s_swap["is_official_benchmark"] is False
    assert s_swap["official_manifest_verified"] is False
    assert s_swap["evaluation_scope"] == "non_official_manifest"
    assert "gdp_pdf_score" not in s_swap["metrics"]

    # C. 500 empty `{}` result objects MUST NOT qualify as official or complete!
    empty_obj_dir = tmp_path / "empty_result_objs"
    empty_obj_dir.mkdir()
    for tid in canon_ids:
        for k in range(1, 6):
            td = empty_obj_dir / f"{tid}__t{k}"
            td.mkdir()
            (td / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed_result_files=500"):
        _MOD.aggregate_gdp_pdf_results(
            empty_obj_dir,
            expected_attempts=5,
            expected_tasks=canon_ids,
            official_v1_1_manifest_sha256=canon_sha,
        )
    s_eobj = _MOD.aggregate_gdp_pdf_results(
        empty_obj_dir,
        expected_attempts=5,
        expected_tasks=canon_ids,
        official_v1_1_manifest_sha256=canon_sha,
        allow_incomplete=True,
    )
    assert s_eobj["is_complete"] is False
    assert s_eobj["is_official_benchmark"] is False
    assert s_eobj["num_trials"] == 0
    assert len(s_eobj["malformed_result_files"]) == 500
    assert "gdp_pdf_score" not in s_eobj["metrics"]


def test_adversarial_invalid_rewards_missing_reward_and_duplicate_attempts(tmp_path: Path) -> None:
    """Reject bool rewards, out-of-[0,1] rewards, NaN/Inf, missing rewards without exception,
    and duplicated attempt IDs; preserve genuine Harbor exceptions as failed attempts."""
    tid = "engineering_62d86273"

    # Invalid rewards: bool, >1, <0, NaN, Inf, string, missing reward without exception
    bad_cases: list[tuple[str, dict]] = [
        ("bool_true", {"task_name": tid, "verifier_result": {"rewards": {"reward": True}}}),
        ("bool_false", {"task_name": tid, "verifier_result": {"rewards": {"reward": False}}}),
        ("gt_one", {"task_name": tid, "verifier_result": {"rewards": {"reward": 1.2}}}),
        ("negative", {"task_name": tid, "verifier_result": {"rewards": {"reward": -0.1}}}),
        ("string_num", {"task_name": tid, "verifier_result": {"rewards": {"reward": "1.0"}}}),
        ("missing_reward_no_exc", {"task_name": tid, "verifier_result": {"rewards": {}}}),
        ("empty_exc_no_reward", {"task_name": tid, "exception_info": {}, "verifier_result": {}}),
    ]
    for label, payload in bad_cases:
        jdir = tmp_path / f"bad_{label}"
        jdir.mkdir()
        for k in range(1, 5):
            _write_trial(jdir, f"{tid}__t{k}", tid, reward=1.0)
        d5 = jdir / f"{tid}__t5"
        d5.mkdir()
        (d5 / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="malformed_result_files"):
            _MOD.aggregate_gdp_pdf_results(jdir, expected_attempts=5, expected_tasks=[tid])
        s = _MOD.aggregate_gdp_pdf_results(
            jdir, expected_attempts=5, expected_tasks=[tid], allow_incomplete=True
        )
        assert s["is_complete"] is False, f"{label} unexpectedly marked complete!"
        assert len(s["malformed_result_files"]) == 1, f"{label} not flagged malformed!"

    # Non-finite rewards (NaN / Inf) checked directly via _parse_trial_result
    for non_fin in (float("nan"), float("inf"), float("-inf")):
        parsed, reason = _MOD._parse_trial_result(
            {"task_name": tid, "verifier_result": {"rewards": {"reward": non_fin}}}
        )
        assert parsed is None and reason is not None and "reward_out_of_bounds" in reason

    # Genuine Harbor exception (non-empty exception_info) IS preserved as valid failed attempt!
    exc_dir = tmp_path / "genuine_exception"
    exc_dir.mkdir()
    for k in range(1, 5):
        _write_trial(exc_dir, f"{tid}__t{k}", tid, reward=1.0)
    _write_trial(
        exc_dir,
        f"{tid}__t5",
        tid,
        reward=None,
        exception_info={"type": "AgentTimeoutError", "message": "60m timeout"},
    )
    s_exc = _MOD.aggregate_gdp_pdf_results(exc_dir, expected_attempts=5, expected_tasks=[tid])
    assert s_exc["is_complete"] is True
    assert s_exc["num_errored_trials"] == 1
    assert s_exc["task_scores"][tid]["pass_rate"] == pytest.approx(0.8)

    # Repeated attempt IDs across distinct trial dirs MUST be rejected!
    dup_dir = tmp_path / "dup_attempts"
    dup_dir.mkdir()
    for k in range(1, 5):
        _write_trial(dup_dir, f"{tid}__t{k}", tid, reward=1.0, trial_id=f"attempt_{k}")
    # 5th dir reuses attempt_1!
    _write_trial(dup_dir, f"{tid}__t5", tid, reward=1.0, trial_id="attempt_1")
    with pytest.raises(ValueError, match="duplicate_attempt_trials"):
        _MOD.aggregate_gdp_pdf_results(dup_dir, expected_attempts=5, expected_tasks=[tid])
    s_dup = _MOD.aggregate_gdp_pdf_results(
        dup_dir, expected_attempts=5, expected_tasks=[tid], allow_incomplete=True
    )
    assert s_dup["is_complete"] is False
    assert len(s_dup["duplicate_attempt_trials"]) == 1
    assert s_dup["task_scores"][tid]["distinct_attempts"] == 4
    assert s_dup["task_scores"][tid]["pass_rate"] == pytest.approx(0.8)


def test_aggregate_blocks_task_count_override_near_one_rewards_and_cross_key_duplicate_ids(
    tmp_path: Path,
) -> None:
    """Negative controls for the three remaining GDP.pdf audit findings:
    1. Overriding `full_benchmark_task_count` (e.g. to 2) MUST raise ValueError
       and never qualify as official.
    2. Near-one rewards (`0.9999999999`, `0.9999999995`) MUST NOT score as passed
       (`== 1.0` strictly).
    3. Duplicate trial identities across secondary keys (`trial_name`, `attempt_id`, `id`)
       OR across distinct tasks (`trial_id` reused on task B) MUST be rejected.
    """
    sample_2 = sorted(_MOD.OFFICIAL_V1_1_PUBLIC_SAMPLE_TASKS)
    sha_2 = _MOD.compute_task_manifest_sha256(sample_2)
    j_ov = tmp_path / "override_2"
    j_ov.mkdir()
    for tid in sample_2:
        for k in range(1, 6):
            _write_trial(j_ov, f"{tid}__t{k}", tid, reward=1.0, trial_id=f"{tid}_id_{k}")
    with pytest.raises(ValueError, match="overriding full_benchmark_task_count"):
        _MOD.aggregate_gdp_pdf_results(
            j_ov,
            expected_attempts=5,
            expected_tasks=sample_2,
            official_v1_1_manifest_sha256=sha_2,
            full_benchmark_task_count=2,
        )

    # 2. Near-one rewards MUST score 0.0 (only exact 1 / 1.0 passes!)
    tid = "engineering_62d86273"
    j_near = tmp_path / "near_one"
    j_near.mkdir()
    for k, rw in enumerate([1, 1.0, 0.9999999999, 0.9999999995, 0.999999], start=1):
        _write_trial(j_near, f"{tid}__t{k}", tid, reward=rw, trial_id=f"near_{k}")
    s_near = _MOD.aggregate_gdp_pdf_results(j_near, expected_attempts=5, expected_tasks=[tid])
    assert s_near["is_complete"] is True
    assert s_near["task_scores"][tid]["pass_rate"] == pytest.approx(0.4)
    assert s_near["task_scores"][tid]["mean_criteria_reward"] > 0.999

    # 3a. Secondary identity key collision within same task (distinct trial_id, SAME attempt_id!)
    j_sec = tmp_path / "dup_secondary_key"
    j_sec.mkdir()
    for k in range(1, 6):
        d = j_sec / f"{tid}__t{k}"
        d.mkdir()
        payload = {
            "task_name": tid,
            "trial_id": f"unique_tid_{k}",
            "attempt_id": 1 if k in (1, 5) else k,
            "verifier_result": {"rewards": {"reward": 1.0}},
        }
        (d / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate_attempt_trials"):
        _MOD.aggregate_gdp_pdf_results(j_sec, expected_attempts=5, expected_tasks=[tid])

    # 3b. Cross-task global trial_id / UUID reuse MUST also be rejected!
    tid2 = "finance_investing_14482bbd"
    j_glob = tmp_path / "dup_global_trial_id"
    j_glob.mkdir()
    for k in range(1, 6):
        _write_trial(j_glob, f"{tid}__t{k}", tid, reward=1.0, trial_id=f"shared_uuid_{k}")
        # Reuse shared_uuid_1 on tid2!
        _write_trial(
            j_glob,
            f"{tid2}__t{k}",
            tid2,
            reward=1.0,
            trial_id="shared_uuid_1" if k == 1 else f"tid2_uuid_{k}",
        )
    with pytest.raises(ValueError, match="duplicate_attempt_trials"):
        _MOD.aggregate_gdp_pdf_results(j_glob, expected_attempts=5, expected_tasks=[tid, tid2])
    s_glob = _MOD.aggregate_gdp_pdf_results(
        j_glob, expected_attempts=5, expected_tasks=[tid, tid2], allow_incomplete=True
    )
    assert s_glob["is_complete"] is False
    assert len(s_glob["duplicate_attempt_trials"]) == 1
    assert "global_trial_id=shared_uuid_1" in s_glob["duplicate_attempt_trials"][0]


def test_aggregate_blocks_cross_alias_duplicate_ids_null_exceptions_and_self_certified_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression tests for the three final GDP.pdf audit findings:
    1. Duplicate identity appearing under `trial_id` in one record and `id` in another (on a
       full 500-trial run!) MUST be caught and blocked from official scoring.
    2. A single trial legitimately echoing its own UUID under both `id` and `trial_id` MUST pass.
    3. Null-only / metadata-only exception payloads (`{"exception": null}`, `{"type": null}`,
       `{"occurred_at": "..."}`, `"null"`) MUST NOT count as completed failed attempts.
    4. Caller-supplied `official_v1_1_tasks` / `official_v1_1_manifest` / digest CANNOT
       self-certify official `gdp_pdf_score` when `OFFICIAL_V1_1_MANIFEST_SHA256` is unset.
    """
    canon_ids = _canonical_v1_1_fixture_ids()
    canon_sha = _MOD.compute_task_manifest_sha256(canon_ids)

    # 4. Self-certified manifest MUST raise when OFFICIAL_V1_1_MANIFEST_SHA256 is None!
    assert _MOD.OFFICIAL_V1_1_MANIFEST_SHA256 is None
    j_self = tmp_path / "self_cert_500"
    j_self.mkdir()
    for tid in canon_ids:
        for k in range(1, 6):
            _write_trial(j_self, f"{tid}__t{k}", tid, reward=1.0, trial_id=f"{tid}_uid_{k}")
    with pytest.raises(ValueError, match="independently pinned"):
        _MOD.aggregate_gdp_pdf_results(
            j_self,
            expected_attempts=5,
            expected_tasks=canon_ids,
            official_v1_1_tasks=canon_ids,
        )

    # Now pin OFFICIAL_V1_1_MANIFEST_SHA256 in module code to test 500-trial official path.
    monkeypatch.setattr(_MOD, "OFFICIAL_V1_1_MANIFEST_SHA256", canon_sha)

    # 1. Cross-alias duplicate on a 500-trial fixture: record 0 uses `trial_id`, another uses `id`!
    j_alias = tmp_path / "cross_alias_500"
    j_alias.mkdir()
    for ti, tid in enumerate(canon_ids):
        for k in range(1, 6):
            d = j_alias / f"{tid}__t{k}"
            d.mkdir()
            payload: dict = {
                "task_name": tid,
                "exception_info": None,
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
            if ti == 0 and k == 1:
                payload["trial_id"] = "CROSS-ALIAS-DUP-001"
            elif ti == 1 and k == 1:
                # Same identity under `id` with different case -> MUST be caught!
                payload["id"] = "cross-alias-dup-001"
            else:
                payload["trial_id"] = f"unique_{ti}_{k}"
            (d / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate_attempt_trials"):
        _MOD.aggregate_gdp_pdf_results(j_alias, expected_attempts=5, expected_tasks=canon_ids)
    s_alias = _MOD.aggregate_gdp_pdf_results(
        j_alias, expected_attempts=5, expected_tasks=canon_ids, allow_incomplete=True
    )
    assert s_alias["is_complete"] is False
    assert s_alias["is_official_benchmark"] is False
    assert "gdp_pdf_score" not in s_alias["metrics"]
    assert len(s_alias["duplicate_attempt_trials"]) == 1
    assert "global_id=cross-alias-dup-001" in s_alias["duplicate_attempt_trials"][0]

    # 2. Same-record self-echoing (`id == trial_id` on one record) MUST pass cleanly!
    tid0 = canon_ids[0]
    j_echo = tmp_path / "same_record_echo"
    j_echo.mkdir()
    for k in range(1, 6):
        d = j_echo / f"{tid0}__t{k}"
        d.mkdir()
        uid = f"trial-uuid-{k}"
        payload = {
            "task_name": tid0,
            "id": uid,
            "trial_id": uid,
            "exception_info": None,
            "verifier_result": {"rewards": {"reward": 1.0}},
        }
        (d / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    s_echo = _MOD.aggregate_gdp_pdf_results(j_echo, expected_attempts=5, expected_tasks=[tid0])
    assert s_echo["is_complete"] is True
    assert s_echo["duplicate_attempt_trials"] == []

    # 3. Null-only / meaningless exception payloads MUST NEVER count as completed failed attempts!
    bad_exc_payloads: list[tuple[str, object]] = [
        ("null_exception_key", {"exception": None}),
        ("null_type_empty_msg", {"type": None, "message": ""}),
        ("whitespace_traceback", {"traceback": "   ", "exception_type": None}),
        ("timestamp_only", {"occurred_at": "2026-12-20T06:00:00Z", "exception_type": None}),
        ("unrelated_key", {"unrelated": "something"}),
        ("nested_null_dict", {"exception": {"type": None, "message": "   "}}),
        ("literal_null_str", "null"),
        ("whitespace_str", "   "),
    ]
    for label, bad_exc in bad_exc_payloads:
        j_exc = tmp_path / f"null_exc_{label}"
        j_exc.mkdir()
        for k in range(1, 5):
            _write_trial(j_exc, f"{tid0}__t{k}", tid0, reward=1.0, trial_id=f"{label}_{k}")
        d5 = j_exc / f"{tid0}__t5"
        d5.mkdir()
        (d5 / "result.json").write_text(
            json.dumps(
                {
                    "task_name": tid0,
                    "trial_id": f"{label}_5",
                    "exception_info": bad_exc,
                    "verifier_result": None,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="malformed_result_files"):
            _MOD.aggregate_gdp_pdf_results(j_exc, expected_attempts=5, expected_tasks=[tid0])
        s_bad = _MOD.aggregate_gdp_pdf_results(
            j_exc, expected_attempts=5, expected_tasks=[tid0], allow_incomplete=True
        )
        assert s_bad["is_complete"] is False, f"{label} should not be complete"
        assert s_bad["num_errored_trials"] == 0, f"{label} should not count as errored trial"
        assert s_bad["malformed_result_reasons"][f"{tid0}__t5"] == (
            "invalid_exception_info_without_evidence"
        )
