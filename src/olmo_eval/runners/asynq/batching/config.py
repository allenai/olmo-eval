"""Batch processing configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, ClassVar, Literal


class BatchStrategy(StrEnum):
    """Available batching strategies."""

    BATCHED = "batched"  # Process in chunks with continuous dispatch
    STREAMING = "streaming"  # Stream items directly to provider
    AUTO = "auto"  # Streaming on a vllm_server the run starts, batched everywhere else


# Default values
DEFAULT_CHUNK_SIZE = 64
DEFAULT_CHUNK_TIMEOUT = 5.0
# Requests a vllm_server worker keeps in flight when ``auto`` picks streaming and no limit
# is set. In throughput benchmarks, generation ran 1.8-3.3x faster at 256 than at the old 32 on
# workloads with many requests, from 0.6B to 32B and on H100 and B300. The provider's HTTP
# clients hold at most 100 connections, so at most 100 of these reach the server at once,
# in those runs as now; 128, 256 and 512 ran equally fast, and 64 was slower.
AUTO_STREAMING_MAX_IN_FLIGHT = 256


@dataclass(frozen=True)
class BatchConfig:
    """Configuration for batch processing.

    Attributes:
        strategy: Batching strategy to use.
        chunk_size: Maximum items per batch.
        chunk_timeout: Seconds to wait for batch to fill before processing partial.
        max_batch_sequences: Optional budget counting expanded samples, retained on replay.
    """

    # Providers that only support sequential (LLM() is not thread-safe)
    _SEQUENTIAL_ONLY: ClassVar[frozenset[str]] = frozenset(
        {"sglang", "vllm", "hf", "olmo_core", "olmo_core_vlm"}
    )

    # Providers ``auto`` streams to. Others keep batched: in-process engines need it, and
    # API providers keep their own request limits.
    _AUTO_STREAMING: ClassVar[frozenset[str]] = frozenset({"vllm_server"})

    strategy: BatchStrategy = BatchStrategy.BATCHED
    chunk_size: int | Literal["auto"] = "auto"
    chunk_timeout: float = DEFAULT_CHUNK_TIMEOUT
    max_batch_sequences: int | None = None

    @property
    def resolved_chunk_size(self) -> int:
        """Automatic batching keeps the historical size unless a provider recommends more."""
        return DEFAULT_CHUNK_SIZE if self.chunk_size == "auto" else self.chunk_size

    def __post_init__(self) -> None:
        if self.max_batch_sequences is not None and (
            type(self.max_batch_sequences) is not int or self.max_batch_sequences < 1
        ):
            raise ValueError("max_batch_sequences must be a positive integer or None")
        if self.chunk_size != "auto" and (type(self.chunk_size) is not int or self.chunk_size < 1):
            raise ValueError("chunk_size must be 'auto' or a positive integer")

    def validate_for_provider(self, provider_kind: str) -> None:
        """Validate that this batching config is compatible with the provider.

        Args:
            provider_kind: The provider type (e.g., "vllm", "vllm_server").

        Raises:
            ValueError: If the batching strategy is not supported by the provider.
        """
        if provider_kind in self._SEQUENTIAL_ONLY and self.strategy == BatchStrategy.STREAMING:
            raise ValueError(
                f"Provider '{provider_kind}' only supports batched processing. "
                f"Use vllm_server for streaming."
            )

    def resolve(
        self, provider_kind: str, max_concurrency: int | None, *, external: bool = False
    ) -> tuple[BatchConfig, int | None]:
        """The strategy and request limit a worker runs with on ``provider_kind``.

        An ``auto`` config streams on a vllm_server the run starts itself, with
        ``AUTO_STREAMING_MAX_IN_FLIGHT`` requests in flight unless ``max_concurrency`` sets a
        limit. It is batched on every other provider, on an ``external`` server (one given
        by ``base_url``, which other clients may share), and wherever a chunk size or batch
        sequence budget is set, since only batches use them. Any other config, and
        ``max_concurrency``, pass through.
        """
        if self.strategy != BatchStrategy.AUTO:
            return self, max_concurrency
        sized = self.chunk_size != "auto" or self.max_batch_sequences is not None
        if provider_kind not in self._AUTO_STREAMING or external or sized:
            return replace(self, strategy=BatchStrategy.BATCHED), max_concurrency
        limit = max_concurrency if max_concurrency is not None else AUTO_STREAMING_MAX_IN_FLIGHT
        return replace(self, strategy=BatchStrategy.STREAMING), limit

    @classmethod
    def dispatches_per_request(cls, provider_kind: str) -> bool:
        """Whether the provider already sends a batch's requests one at a time.

        In-process engines batch inside the engine, so splitting a batch would cost throughput.
        """
        return provider_kind not in cls._SEQUENTIAL_ONLY

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        data: dict[str, Any] = {
            "strategy": str(self.strategy),
            "chunk_size": self.chunk_size,
            "chunk_timeout": self.chunk_timeout,
        }
        if self.max_batch_sequences is not None:
            data["max_batch_sequences"] = self.max_batch_sequences
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchConfig:
        """Create from dictionary."""
        strategy = data.get("strategy", BatchStrategy.BATCHED)
        if isinstance(strategy, str):
            strategy = BatchStrategy(strategy)
        return cls(
            strategy=strategy,
            chunk_size=data.get("chunk_size", "auto"),
            chunk_timeout=data.get("chunk_timeout", DEFAULT_CHUNK_TIMEOUT),
            max_batch_sequences=data.get("max_batch_sequences"),
        )

    @classmethod
    def batched(cls, chunk_size: int | Literal["auto"] = "auto") -> BatchConfig:
        """Create batched config with continuous dispatch within each chunk."""
        return cls(strategy=BatchStrategy.BATCHED, chunk_size=chunk_size)

    @classmethod
    def streaming(cls) -> BatchConfig:
        """Create streaming config (items sent directly to provider)."""
        return cls(strategy=BatchStrategy.STREAMING)

    @classmethod
    def auto(cls) -> BatchConfig:
        """Create a config that picks its strategy by provider; see :meth:`resolve`."""
        return cls(strategy=BatchStrategy.AUTO)
