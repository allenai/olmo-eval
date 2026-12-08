"""Batching strategies for async evaluation processing.

This module provides configurable batching strategies that control how
items are grouped and sent to the inference provider.

Strategies:
    - batched: Process items in chunks with continuous dispatch
    - streaming: No batching, stream directly to provider (all-at-once)
    - auto: streaming on vllm_server, batched elsewhere (the default preset's)

Example:
    >>> from olmo_eval.runners.asynq.batching import BatchConfig, get_strategy
    >>> config = BatchConfig.batched(chunk_size=256)
    >>> strategy = get_strategy(config)
"""

from .base import BatchingStrategy
from .batched import BatchedStrategy
from .config import (
    AUTO_STREAMING_MAX_IN_FLIGHT,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_TIMEOUT,
    BatchConfig,
    BatchStrategy,
)
from .streaming import StreamingStrategy


def get_strategy(
    config: BatchConfig,
    max_batch_sequences: int | None = None,
    per_request: bool = False,
) -> BatchingStrategy:
    """Factory to get strategy implementation.

    Args:
        config: Batch configuration specifying strategy and parameters.
        max_batch_sequences: Budget of expanded samples per batch.
        per_request: Return each request's result as soon as it finishes; only for
            providers that dispatch requests one by one
            (:meth:`BatchConfig.dispatches_per_request`).

    Returns:
        Configured batching strategy instance.

    Raises:
        ValueError: If strategy is not recognized.
    """
    strategies = {
        BatchStrategy.BATCHED: BatchedStrategy,
        BatchStrategy.STREAMING: StreamingStrategy,
    }

    strategy_cls = strategies.get(config.strategy)
    if config.strategy == BatchStrategy.AUTO:
        raise ValueError("Resolve an auto batch config for its provider before running it")
    if strategy_cls is None:
        raise ValueError(
            f"Unknown batch strategy: {config.strategy}. Available: {list(strategies.keys())}"
        )

    return strategy_cls(config, max_batch_sequences=max_batch_sequences, per_request=per_request)


__all__ = [
    # Config
    "BatchConfig",
    "BatchStrategy",
    "AUTO_STREAMING_MAX_IN_FLIGHT",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_TIMEOUT",
    # Strategies
    "BatchingStrategy",
    "BatchedStrategy",
    "StreamingStrategy",
    # Factory
    "get_strategy",
]
