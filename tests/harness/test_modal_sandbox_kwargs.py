"""OLMO_MODAL_SANDBOX_KWARGS request/limit pairs and OLMO_MODAL_APP_PREFIX."""

import pytest

from olmo_eval.harness.sandbox import executor


def test_scalar_kwargs_unchanged(monkeypatch):
    monkeypatch.setenv("OLMO_MODAL_SANDBOX_KWARGS", '{"cpu": 4, "memory": 16384}')
    assert executor._env_modal_sandbox_kwargs() == {"cpu": 4, "memory": 16384}


def test_request_limit_pairs_become_tuples(monkeypatch):
    monkeypatch.setenv("OLMO_MODAL_SANDBOX_KWARGS", '{"cpu": [1, 4], "memory": [4096, 16384]}')
    assert executor._env_modal_sandbox_kwargs() == {"cpu": (1.0, 4.0), "memory": (4096, 16384)}


@pytest.mark.parametrize(
    "bad", ['{"cpu": [4, 1]}', '{"cpu": [0, 4]}', '{"memory": [1, 2, 3]}', '{"cpu": [true, 4]}']
)
def test_bad_pairs_refused(monkeypatch, bad):
    monkeypatch.setenv("OLMO_MODAL_SANDBOX_KWARGS", bad)
    with pytest.raises(ValueError):
        executor._env_modal_sandbox_kwargs()


def test_unset(monkeypatch):
    monkeypatch.delenv("OLMO_MODAL_SANDBOX_KWARGS", raising=False)
    assert executor._env_modal_sandbox_kwargs() is None


def test_app_prefix(monkeypatch):
    monkeypatch.setenv("OLMO_MODAL_APP_PREFIX", "h290 c18/swe r0")
    name = executor._get_modal_app_name()
    assert name.startswith("h290-c18-swe-r0-") and len(name) <= 61
    monkeypatch.delenv("OLMO_MODAL_APP_PREFIX")
    assert executor._get_modal_app_name().startswith("swerex-")


def test_fractional_memory_refused(monkeypatch):
    monkeypatch.setenv("OLMO_MODAL_SANDBOX_KWARGS", '{"memory": [0.25, 0.75]}')
    with pytest.raises(ValueError):
        executor._env_modal_sandbox_kwargs()


def test_json_null_is_unset(monkeypatch):
    monkeypatch.setenv("OLMO_MODAL_SANDBOX_KWARGS", "null")
    assert executor._env_modal_sandbox_kwargs() is None


def test_manager_uses_the_app_prefix(monkeypatch):
    from olmo_eval.harness.sandbox.config import SandboxConfig, SandboxMode
    from olmo_eval.harness.sandbox.manager import SandboxManager

    monkeypatch.setenv("OLMO_MODAL_APP_PREFIX", "h290-cell")
    manager = SandboxManager(
        [SandboxConfig(image="python:3.11-slim", mode=SandboxMode.MODAL)], owner="t"
    )
    assert manager._modal_app_name.startswith("h290-cell-")
