"""``OLMO_EVAL_PROVIDER_INIT_TIMEOUT`` sets the async runner's provider init timeout."""

from olmo_eval.runners.asynq.monitoring import (
    DEFAULT_PROVIDER_INIT_TIMEOUT_SECONDS,
    PROVIDER_INIT_TIMEOUT_ENV,
    provider_init_timeout_seconds,
)


def test_default_when_unset(monkeypatch):
    monkeypatch.delenv(PROVIDER_INIT_TIMEOUT_ENV, raising=False)
    assert provider_init_timeout_seconds() == DEFAULT_PROVIDER_INIT_TIMEOUT_SECONDS


def test_env_override(monkeypatch):
    monkeypatch.setenv(PROVIDER_INIT_TIMEOUT_ENV, "3600")
    assert provider_init_timeout_seconds() == 3600.0


def test_invalid_env_falls_back(monkeypatch):
    for raw in ("soon", "0", "-5"):
        monkeypatch.setenv(PROVIDER_INIT_TIMEOUT_ENV, raw)
        assert provider_init_timeout_seconds() == DEFAULT_PROVIDER_INIT_TIMEOUT_SECONDS
