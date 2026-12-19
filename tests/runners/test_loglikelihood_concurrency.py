"""The harness's separate limit on loglikelihood requests in flight."""

from __future__ import annotations

import asyncio
import logging
import queue
from typing import Any

import pytest

from olmo_eval.common.types import Instance, LMOutput, LMRequest, RequestType
from olmo_eval.harness.config import HarnessConfig, ProviderConfig
from olmo_eval.runners.asynq.batching import BatchConfig, StreamingStrategy
from olmo_eval.runners.asynq.processing import process_batch_per_request, process_items
from olmo_eval.runners.asynq.types import QueueItem, ResultItem

_WAIT_SECONDS = 60  # far longer than any run takes; it only bounds a hang


class _Provider:
    """Counts requests in flight by type; loglikelihood requests wait for ``release``."""

    def __init__(self, max_concurrency: int | None = None) -> None:
        self.max_concurrency = max_concurrency
        self.release = asyncio.Event()
        self.in_flight = {RequestType.LOGLIKELIHOOD: 0, RequestType.COMPLETION: 0}
        self.peak = dict(self.in_flight)
        self.peak_total = 0
        self.generated_beside_loglikelihood = 0
        self.calls: list[int] = []

    def describe_request(self, request: LMRequest, params: Any) -> None:
        return None

    async def _run(self, requests: list[LMRequest], kind: RequestType) -> list[list[LMOutput]]:
        self.calls.append(len(requests))
        self.in_flight[kind] += len(requests)
        self.peak[kind] = max(self.peak[kind], self.in_flight[kind])
        self.peak_total = max(self.peak_total, sum(self.in_flight.values()))
        if kind == RequestType.LOGLIKELIHOOD:
            await self.release.wait()
        else:
            if self.in_flight[RequestType.LOGLIKELIHOOD]:
                self.generated_beside_loglikelihood += len(requests)
            for _ in range(3):  # stay in flight while others get their turn
                await asyncio.sleep(0)
        self.in_flight[kind] -= len(requests)
        return [[LMOutput(text=str(request.prompt))] for request in requests]

    async def alogprobs(self, requests: list[LMRequest], params: Any) -> list[list[LMOutput]]:
        return await self._run(requests, RequestType.LOGLIKELIHOOD)

    async def agenerate(self, requests: list[LMRequest], params: Any) -> list[list[LMOutput]]:
        return await self._run(requests, RequestType.COMPLETION)


class _Harness:
    def __init__(self, provider: _Provider, kind: str, limit: int | None) -> None:
        self.provider = provider
        self.config = HarnessConfig(
            name="default",
            provider=ProviderConfig(kind=kind),
            loglikelihood_concurrency=limit,
        )

    def _apply_config(self, request: LMRequest) -> LMRequest:
        return request

    def flush_metrics(self, batch_hash: str) -> None:
        return None


def _item(idx: int, kind: RequestType) -> QueueItem:
    if kind == RequestType.LOGLIKELIHOOD:
        request = LMRequest(request_type=kind, prompt=f"q{idx}", continuations=(" a", " b"))
    else:
        request = LMRequest(request_type=kind, prompt=f"q{idx}")
    return QueueItem(
        model_name="m",
        task_id="t",
        instance_idx=idx,
        instance=Instance(question=f"q{idx}"),
        request=request,
    )


def _items(loglikelihood: int, completion: int = 0) -> list[QueueItem]:
    return [_item(i, RequestType.LOGLIKELIHOOD) for i in range(loglikelihood)] + [
        _item(loglikelihood + i, RequestType.COMPLETION) for i in range(completion)
    ]


async def _release_when(provider: _Provider, ready: Any) -> None:
    while not ready():
        await asyncio.sleep(0)
    provider.release.set()


def test_the_limit_is_optional_positive_and_serialized_only_when_set() -> None:
    config = HarnessConfig(name="h")
    assert "loglikelihood_concurrency" not in config.to_dict()

    limited = HarnessConfig(name="h", loglikelihood_concurrency=64)
    assert limited.to_dict()["loglikelihood_concurrency"] == 64
    assert HarnessConfig.from_dict(limited.to_dict()) == limited

    for bad in (0, -1, 2.5, "64"):
        with pytest.raises(ValueError, match="loglikelihood_concurrency"):
            HarnessConfig(name="h", loglikelihood_concurrency=bad)  # type: ignore[arg-type]


def test_streaming_holds_loglikelihood_to_its_limit_and_lends_the_rest_to_generation() -> None:
    """Held-back loglikelihood requests do not take slots generation could use.

    Loglikelihood requests stay in flight until every generation request has run, so
    the run only ends if generation got slots while loglikelihood filled its limit.
    """

    async def run() -> _Provider:
        provider = _Provider()
        items: queue.Queue[QueueItem | None] = queue.Queue()
        for item in _items(loglikelihood=10, completion=6):
            items.put(item)
        items.put(None)
        release = asyncio.create_task(
            _release_when(provider, lambda: provider.generated_beside_loglikelihood == 6)
        )
        await asyncio.wait_for(
            StreamingStrategy(BatchConfig.streaming()).run(
                items,  # type: ignore[arg-type]
                _Harness(provider, "vllm_server", limit=3),  # type: ignore[arg-type]
                queue.Queue(),  # type: ignore[arg-type]
                max_concurrency=8,
                worker_logger=logging.getLogger(__name__),
                total_instances=16,
            ),
            _WAIT_SECONDS,
        )
        await release
        return provider

    provider = asyncio.run(run())
    assert provider.peak[RequestType.LOGLIKELIHOOD] == 3
    assert provider.peak_total <= 8


def test_streaming_without_a_limit_uses_the_overall_one() -> None:
    async def run() -> _Provider:
        provider = _Provider()
        items: queue.Queue[QueueItem | None] = queue.Queue()
        for item in _items(loglikelihood=10):
            items.put(item)
        items.put(None)
        release = asyncio.create_task(
            _release_when(provider, lambda: provider.in_flight[RequestType.LOGLIKELIHOOD] == 8)
        )
        await asyncio.wait_for(
            StreamingStrategy(BatchConfig.streaming()).run(
                items,  # type: ignore[arg-type]
                _Harness(provider, "vllm_server", limit=None),  # type: ignore[arg-type]
                queue.Queue(),  # type: ignore[arg-type]
                max_concurrency=8,
                worker_logger=logging.getLogger(__name__),
                total_instances=10,
            ),
            _WAIT_SECONDS,
        )
        await release
        return provider

    assert asyncio.run(run()).peak[RequestType.LOGLIKELIHOOD] == 8


@pytest.mark.parametrize(
    ("provider_limit", "limit", "expected_peak"),
    [(8, 3, 3), (2, 3, 2), (8, None, 8)],
)
def test_per_request_dispatch_takes_the_lower_limit(
    provider_limit: int, limit: int | None, expected_peak: int
) -> None:
    async def run() -> _Provider:
        provider = _Provider(max_concurrency=provider_limit)
        release = asyncio.create_task(
            _release_when(
                provider, lambda: provider.in_flight[RequestType.LOGLIKELIHOOD] == expected_peak
            )
        )
        await asyncio.wait_for(
            process_batch_per_request(
                _items(loglikelihood=10),
                _Harness(provider, "vllm_server", limit),  # type: ignore[arg-type]
                queue.Queue(),  # type: ignore[arg-type]
            ),
            _WAIT_SECONDS,
        )
        await release
        return provider

    assert asyncio.run(run()).peak[RequestType.LOGLIKELIHOOD] == expected_peak


def test_the_limit_leaves_generation_alone() -> None:
    async def run() -> _Provider:
        provider = _Provider(max_concurrency=8)
        await asyncio.wait_for(
            process_batch_per_request(
                _items(loglikelihood=0, completion=10),
                _Harness(provider, "vllm_server", limit=3),  # type: ignore[arg-type]
                queue.Queue(),  # type: ignore[arg-type]
            ),
            _WAIT_SECONDS,
        )
        return provider

    assert asyncio.run(run()).peak[RequestType.COMPLETION] == 8


@pytest.mark.parametrize(
    ("kind", "size", "expected_calls"),
    [
        # A server provider keeps a batch over the limit within it, request by request.
        ("vllm_server", 10, [1] * 10),
        # A batch within the limit still goes as one call.
        ("vllm_server", 3, [3]),
        # An in-process engine batches inside the engine, so it gets the whole batch.
        ("vllm", 10, [10]),
    ],
)
def test_a_batch_over_the_limit_goes_request_by_request_on_server_providers(
    kind: str, size: int, expected_calls: list[int]
) -> None:
    async def run() -> tuple[_Provider, queue.Queue[ResultItem]]:
        provider = _Provider(max_concurrency=8)
        results: queue.Queue[ResultItem] = queue.Queue()
        provider.release.set()
        await asyncio.wait_for(
            process_items(
                _items(loglikelihood=size),
                _Harness(provider, kind, limit=3),  # type: ignore[arg-type]
                results,  # type: ignore[arg-type]
                show_progress=False,
            ),
            _WAIT_SECONDS,
        )
        return provider, results

    provider, results = asyncio.run(run())
    assert provider.calls == expected_calls
    assert provider.peak[RequestType.LOGLIKELIHOOD] <= max(3, max(expected_calls))
    assert results.qsize() == size


def test_streaming_writes_one_metrics_record_per_chunk_of_finished_items() -> None:
    """Streaming groups metrics as batched mode does, instead of one record per request."""
    from olmo_eval.runners.asynq.batching.streaming import METRICS_FLUSH_ITEMS

    flushed: list[str] = []

    class Recording(_Harness):
        def flush_metrics(self, batch_hash: str) -> None:
            flushed.append(batch_hash)

    total = 2 * METRICS_FLUSH_ITEMS + 5

    async def run() -> None:
        provider = _Provider()
        provider.release.set()
        items: queue.Queue[QueueItem | None] = queue.Queue()
        for item in _items(loglikelihood=0, completion=total):
            items.put(item)
        items.put(None)
        await asyncio.wait_for(
            StreamingStrategy(BatchConfig.streaming()).run(
                items,  # type: ignore[arg-type]
                Recording(provider, "vllm_server", limit=None),  # type: ignore[arg-type]
                queue.Queue(),  # type: ignore[arg-type]
                max_concurrency=256,
                worker_logger=logging.getLogger(__name__),
                total_instances=total,
            ),
            _WAIT_SECONDS,
        )

    asyncio.run(run())
    # Two full groups and the five left over at the end.
    assert len(flushed) == 3
