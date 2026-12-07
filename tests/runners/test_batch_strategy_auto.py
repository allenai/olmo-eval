"""The ``auto`` batching strategy the default preset uses."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from olmo_eval.common.types import ProviderKind
from olmo_eval.harness.config import HarnessConfig, ProviderConfig
from olmo_eval.harness.presets import get_harness_preset
from olmo_eval.runners.asynq.batching import (
    AUTO_STREAMING_MAX_IN_FLIGHT,
    BatchConfig,
    BatchStrategy,
    get_strategy,
)
from olmo_eval.runners.asynq.runtime import apply_worker_configs
from olmo_eval.runners.asynq.workers import inference_worker


def test_auto_streams_on_vllm_server_with_256_in_flight() -> None:
    resolved, limit = BatchConfig.auto().resolve("vllm_server", None)

    assert resolved == BatchConfig.streaming()
    assert limit == AUTO_STREAMING_MAX_IN_FLIGHT == 256


def test_a_set_limit_wins_over_the_auto_one() -> None:
    resolved, limit = BatchConfig.auto().resolve("vllm_server", 64)

    assert resolved.strategy == BatchStrategy.STREAMING
    assert limit == 64


@pytest.mark.parametrize("kind", sorted(str(k) for k in ProviderKind if k != "vllm_server"))
@pytest.mark.parametrize("limit", [None, 16])
def test_auto_stays_batched_on_every_other_provider(kind: str, limit: int | None) -> None:
    resolved, resolved_limit = BatchConfig.auto().resolve(kind, limit)

    assert resolved == BatchConfig.batched()
    assert resolved_limit == limit
    resolved.validate_for_provider(kind)


@pytest.mark.parametrize("limit", [None, 16])
def test_auto_stays_batched_on_an_external_vllm_server(limit: int | None) -> None:
    resolved, resolved_limit = BatchConfig.auto().resolve("vllm_server", limit, external=True)

    assert resolved == BatchConfig.batched()
    assert resolved_limit == limit


@pytest.mark.parametrize("config", [BatchConfig.batched(), BatchConfig.streaming()])
@pytest.mark.parametrize("limit", [None, 16])
def test_explicit_settings_pass_through(config: BatchConfig, limit: int | None) -> None:
    assert config.resolve("vllm_server", limit) == (config, limit)


def test_auto_keeps_its_other_settings() -> None:
    config = BatchConfig(strategy=BatchStrategy.AUTO, chunk_size=16, chunk_timeout=1.0)

    resolved, _ = config.resolve("sglang", None)

    assert (resolved.chunk_size, resolved.chunk_timeout) == (16, 1.0)


def test_auto_round_trips_and_is_accepted_for_any_provider() -> None:
    config = BatchConfig.auto()

    assert BatchConfig.from_dict(config.to_dict()) == config
    config.validate_for_provider("sglang")
    with pytest.raises(ValueError, match="only supports batched"):
        BatchConfig.streaming().validate_for_provider("sglang")


def test_an_unresolved_auto_config_cannot_run() -> None:
    with pytest.raises(ValueError, match="Resolve an auto batch config"):
        get_strategy(BatchConfig.auto())


@pytest.mark.parametrize("preset", ["default", "helmet"])
def test_the_default_preset_runs_vllm_server_as_the_h293_runs_did(preset: str) -> None:
    """On vllm_server the default resolves to the settings H293's s256 and c64pl1 runs set.

    Those runs passed ``batching.strategy=streaming``, ``provider.max_concurrency=256``
    and ``max_concurrency=256`` for generation, and 64 loglikelihood requests in flight.
    """
    config = get_harness_preset(preset)
    assert config.batching == BatchConfig.auto()

    resolved, limit = config.batching.resolve(str(config.provider.kind), None)

    assert str(config.provider.kind) == "vllm_server"
    assert resolved.strategy == BatchStrategy.STREAMING
    assert limit == 256
    assert config.loglikelihood_concurrency == 64


def test_the_default_preset_keeps_sglang_batched_with_its_profile_sizing() -> None:
    config = get_harness_preset("default")
    assert config.batching is not None

    resolved, limit = config.batching.resolve("sglang", None)

    # chunk_size stays "auto", so the worker still sizes batches from the SGLang profile.
    assert resolved == BatchConfig.batched()
    assert limit is None


@pytest.mark.parametrize(
    "config",
    [
        BatchConfig(strategy=BatchStrategy.AUTO, chunk_size=1024),
        BatchConfig(strategy=BatchStrategy.AUTO, max_batch_sequences=512),
    ],
)
def test_a_set_batch_size_keeps_auto_batched(config: BatchConfig) -> None:
    """``-H default -o batching.chunk_size=N`` still means batches of N."""
    resolved, limit = config.resolve("vllm_server", None)

    assert resolved.strategy == BatchStrategy.BATCHED
    assert (resolved.chunk_size, resolved.max_batch_sequences) == (
        config.chunk_size,
        config.max_batch_sequences,
    )
    assert limit is None


def _run_worker(monkeypatch: pytest.MonkeyPatch, config: HarnessConfig) -> dict[str, Any]:
    """Run the worker with its strategy and harness faked; return what they were given."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr("olmo_eval.common.logging.configure_logging", Mock())
    monkeypatch.setattr(
        "olmo_eval.common.logging.configure_worker_logging", Mock(return_value=Mock())
    )
    strategy = SimpleNamespace(run=AsyncMock())

    def get_strategy(batch_config: BatchConfig, **_: Any) -> SimpleNamespace:
        seen["batching"] = batch_config
        return strategy

    def make_harness(harness_config: HarnessConfig) -> SimpleNamespace:
        seen["provider"] = harness_config.provider
        return SimpleNamespace(
            provider=SimpleNamespace(), initialize_reporters=Mock(), cleanup=AsyncMock()
        )

    monkeypatch.setattr("olmo_eval.runners.asynq.batching.get_strategy", get_strategy)
    monkeypatch.setattr("olmo_eval.harness.Harness", make_harness)
    init: Any = Mock()
    inference_worker("w0", [], Mock(), Mock(), config.to_dict(), 1, init_queue=init)
    strategy.run.assert_awaited_once()
    seen["run_limit"] = strategy.run.await_args.args[3]
    seen["reported"] = init.put.call_args.args[0].harness_config
    return seen


def test_the_worker_streams_the_default_preset_at_256_on_vllm_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = get_harness_preset("default").with_provider(
        ProviderConfig(kind="vllm_server", model="m")
    )

    seen = _run_worker(monkeypatch, config)

    assert seen["batching"].strategy == BatchStrategy.STREAMING
    assert seen["run_limit"] == 256
    assert seen["provider"].max_concurrency == 256
    # The run records the limit the worker chose, so a replayed config streams at 256.
    recorded = apply_worker_configs(config, {"w0": seen["reported"]})
    assert recorded.batching is not None
    assert recorded.batching.strategy == BatchStrategy.STREAMING
    assert recorded.provider.max_concurrency == 256


def test_the_worker_keeps_a_set_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    config = get_harness_preset("default").with_provider(
        ProviderConfig(kind="vllm_server", model="m", max_concurrency=48)
    )

    seen = _run_worker(monkeypatch, config)

    assert seen["run_limit"] == 48
    assert apply_worker_configs(config, {"w0": seen["reported"]}).provider.max_concurrency == 48


def test_the_worker_keeps_an_external_vllm_server_batched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = get_harness_preset("default").with_provider(
        ProviderConfig(kind="vllm_server", model="m", base_url="http://shared:8000/v1")
    )

    seen = _run_worker(monkeypatch, config)

    assert seen["batching"].strategy == BatchStrategy.BATCHED
    assert seen["run_limit"] != AUTO_STREAMING_MAX_IN_FLIGHT
    assert seen["provider"].max_concurrency != AUTO_STREAMING_MAX_IN_FLIGHT
