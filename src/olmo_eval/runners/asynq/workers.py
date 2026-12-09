"""Worker processes for evaluation runners."""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from olmo_eval.common.logging import get_logger
from olmo_eval.inference.gpu_planner import resolve_visible_devices, tensor_parallel_for
from olmo_eval.runners.asynq.runtime import resolved_worker_config
from olmo_eval.runners.asynq.types import (
    WORKER_FATAL,
    ResultItem,
    WorkerReady,
)
from olmo_eval.upload.provenance import package_versions

if TYPE_CHECKING:
    from olmo_eval.inference.providers.sglang import SGLangProvider

logger = get_logger(__name__)

# vLLM finds its torch.distributed port by binding port 0 and closing the socket, then
# binds the number again later. In between, another worker starting at the same time, or
# any outgoing connection (whose source port comes from the same ephemeral range), can
# take it, and the engine fails with DistNetworkError. With VLLM_PORT set, vLLM scans
# upward from it instead. Each run draws a random block of ports below the ephemeral range
# (choose_vllm_port_base), and each worker in it scans from its own offset in that block,
# so the workers of a run, which start together, never probe the same port. Two runs that
# share a network namespace (not on Beaker, where each job has its own) draw the same block
# 1 time in 15, and if they start together they are then likely to clash: with tensor
# parallelism vLLM picks the port seconds before it binds it. The failed run exits and is
# retried.
VLLM_PORT_LOW = 20000
VLLM_PORT_HIGH = 32000  # below Linux's ephemeral range (32768-60999)
VLLM_PORTS_PER_GPU = 100
VLLM_PORTS_PER_RUN = 8 * VLLM_PORTS_PER_GPU
VLLM_PORT_BASE_ENV = "OLMO_EVAL_VLLM_PORT_BASE"


def choose_vllm_port_base() -> int:
    """This run's block of vLLM ports, drawn once and inherited by its worker processes.

    Drawn from the OS's randomness: tasks seed the `random` module, so it would give every
    run the same block.
    """
    if VLLM_PORT_BASE_ENV not in os.environ:
        blocks = (VLLM_PORT_HIGH - VLLM_PORT_LOW) // VLLM_PORTS_PER_RUN
        block = random.SystemRandom().randrange(blocks)
        os.environ[VLLM_PORT_BASE_ENV] = str(VLLM_PORT_LOW + VLLM_PORTS_PER_RUN * block)
    return int(os.environ[VLLM_PORT_BASE_ENV])


def set_vllm_port(gpu_ids: list[int], provider_kind: str) -> None:
    """Point this worker's in-process vLLM engine at its own ports in the run's block.

    Workers of a run own disjoint GPUs, so the lowest GPU ID identifies the worker. Only the
    in-process `vllm` provider is affected; a VLLM_PORT already in the environment is kept.
    """
    if provider_kind != "vllm" or not gpu_ids or "VLLM_PORT" in os.environ:
        return
    base = choose_vllm_port_base()  # drawn here if this process started no workers itself
    span = VLLM_PORT_HIGH - VLLM_PORT_LOW
    offset = (base - VLLM_PORT_LOW + VLLM_PORTS_PER_GPU * min(gpu_ids)) % span
    os.environ["VLLM_PORT"] = str(VLLM_PORT_LOW + offset)


def inference_worker(
    worker_id: str,
    gpu_ids: list[int],
    item_queue: mp.Queue,
    result_queue: mp.Queue,
    harness_config_dict: dict[str, Any],
    total_instances: int,
    init_queue: mp.Queue | None = None,
    output_dir: str | None = None,
    num_workers: int = 1,
    start_event: Any | None = None,
    per_request: bool = False,
) -> None:
    """Worker process that initializes a harness and processes items.

    Processes items in streaming chunks for balanced latency and throughput.
    COMPLETION/LOGLIKELIHOOD requests are batched, CHAT requests use async
    concurrency.

    Args:
        worker_id: Unique worker identifier.
        gpu_ids: GPU IDs to use (sets CUDA_VISIBLE_DEVICES).
        item_queue: Queue of QueueItems (None signals shutdown).
        result_queue: Queue to put ResultItems.
        harness_config_dict: Serialized HarnessConfig.
        total_instances: Total number of instances across all workers.
        init_queue: Optional queue for reporting initialization times.
        output_dir: Output directory for persisting logs (e.g., vLLM server logs).
        num_workers: Number of parallel workers sharing the work.
        start_event: Optional event used to hold all ready workers at a start gate.
        per_request: Return each request's result as it finishes where the provider
            allows it, instead of when its batch ends.
    """
    import sys

    from olmo_eval.common.logging import configure_logging, configure_worker_logging

    configure_logging()

    worker_logger = configure_worker_logging(worker_id)

    from olmo_eval.harness import Harness, HarnessConfig

    harness_config = HarnessConfig.from_dict(harness_config_dict)
    provider_config = harness_config.provider
    model_name = provider_config.model

    try:
        if gpu_ids:
            os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visible_devices(gpu_ids)

        provider_kind = str(provider_config.kind)
        set_vllm_port(gpu_ids, provider_kind)
        tokenizer = provider_config.tokenizer
        max_model_len = provider_config.max_model_len
        from olmo_eval.runners.asynq.batching import BatchConfig

        # Picked before the provider starts: an ``auto`` strategy also sets its request limit.
        batch_config, max_concurrency = (harness_config.batching or BatchConfig()).resolve(
            provider_kind,
            provider_config.max_concurrency or harness_config.max_concurrency,
            external=bool(provider_config.base_url),
        )
        provider_kwargs = dict(provider_config.kwargs) if provider_config.kwargs else {}

        load_format = provider_kwargs.get("load_format")
        extra_loader_config = provider_kwargs.get("model_loader_extra_config")

        from olmo_eval.launch.config import get_model_short_name

        short_name = get_model_short_name(model_name)
        worker_logger.info(f"Initializing provider: {provider_kind}")
        worker_logger.info(f"  Model: {short_name}")
        if tokenizer:
            worker_logger.info(f"  Tokenizer: {tokenizer}")
        if gpu_ids:
            worker_logger.info(f"  GPUs: {gpu_ids}")

        init_start = time.time()

        has_tools = harness_config.has_tools
        enable_auto_tool_choice = has_tools and provider_kind == "vllm_server"

        # Set log_dir for vllm_server provider - matches metrics naming convention
        log_dir = None
        if provider_kind == "vllm_server" and output_dir:
            safe_model = model_name.replace("/", "_").replace("\\", "_")
            log_dir = os.path.join(output_dir, "logs", f"vllm_server_{safe_model}")

        # Map worker allocation to each engine without forwarding unrelated options.
        engine_overrides: dict[str, Any] = {}
        if provider_kind in ("vllm", "vllm_server"):
            engine_overrides = dict(
                tensor_parallel_size=tensor_parallel_for(gpu_ids, provider_config.kwargs),
                load_format=load_format,
                model_loader_extra_config=extra_loader_config,
                enable_auto_tool_choice=enable_auto_tool_choice or None,
                log_dir=log_dir,
            )
        elif provider_kind == "sglang":
            engine_overrides = dict(
                tensor_parallel_size=len(gpu_ids) if gpu_ids else None,
            )

        harness_config = harness_config.with_provider_overrides(
            max_model_len=max_model_len,
            max_concurrency=max_concurrency,
            tokenizer=tokenizer,
            **engine_overrides,
        )

        # Update metrics config with runtime values (output_dir, provider_kind, model_name)
        if harness_config.metrics is not None and harness_config.metrics.enabled:
            updated_metrics = harness_config.metrics.with_output_dir(
                output_dir or ""
            ).with_metadata(
                provider_kind=provider_kind,
                model_name=model_name,
            )
            harness_config = harness_config.with_metrics(updated_metrics)

        harness = Harness(harness_config)

        # Force provider creation to catch import errors early
        _ = harness.provider

        # Validate scaffold requirements early to fail fast
        if harness_config.scaffold:
            from olmo_eval.harness.scaffolds import validate_scaffold

            validate_scaffold(harness_config.scaffold)

        init_time = time.time() - init_start
        worker_logger.info(f"Provider ready ({init_time:.1f}s)")

        try:
            # Configure agent trace output if using the openai_agents scaffold
            if harness_config.scaffold == "openai_agents" and output_dir:
                from olmo_eval.harness.scaffolds.tracing import configure_trace_output

                configure_trace_output(output_dir)

            # Initialize scaffold resources (e.g., sandbox manager) before processing
            if harness_config.scaffold:
                asyncio.run(harness.scaffold.initialize(harness_config))

            from olmo_eval.runners.asynq.batching import get_strategy

            batch_config.validate_for_provider(provider_kind)
            max_batch_sequences = batch_config.max_batch_sequences
            if batch_config.chunk_size == "auto":
                if provider_kind == "sglang" and max_batch_sequences is None:
                    max_batch_sequences = cast(
                        "SGLangProvider", harness.provider
                    ).recommended_batch_sequences
                batch_config = replace(
                    batch_config,
                    chunk_size=max_batch_sequences or batch_config.resolved_chunk_size,
                    max_batch_sequences=max_batch_sequences,
                )
            strategy = get_strategy(
                batch_config,
                max_batch_sequences=max_batch_sequences,
                per_request=per_request and batch_config.dispatches_per_request(provider_kind),
            )
            profile = (
                cast("SGLangProvider", harness.provider).profile_report
                if provider_kind == "sglang"
                else None
            )
            packages = (
                {
                    key: value
                    for key, value in package_versions().items()
                    if key in {"sglang", "olmo-sglang", "flash-linear-attention"}
                }
                if provider_kind == "sglang"
                else None
            )
            harness_config = resolved_worker_config(
                harness_config, batch_config, profile=profile, packages=packages
            )
            harness.config = harness_config
            # Reporters must see the resolved model hash, not the requested auto profile.
            harness.initialize_reporters()
            if provider_kind == "sglang" and output_dir:
                profile_dir = Path(output_dir) / "runtime"
                profile_dir.mkdir(parents=True, exist_ok=True)
                report = dict(
                    cast("SGLangProvider", harness.provider).profile_report,
                    batch_size=batch_config.chunk_size,
                    max_batch_sequences=max_batch_sequences,
                )
                (profile_dir / f"sglang-profile-{worker_id}.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )

            concurrency_str = max_concurrency or "unlimited"
            loglikelihood_str = (
                f", loglikelihood_max_in_flight={harness_config.loglikelihood_concurrency}"
                if harness_config.loglikelihood_concurrency is not None
                and batch_config.dispatches_per_request(provider_kind)
                else ""
            )
            if batch_config.strategy == "streaming":
                worker_logger.info(
                    f"Inference worker ready (strategy={batch_config.strategy}, "
                    f"max_in_flight={concurrency_str}{loglikelihood_str})"
                )
            else:
                worker_logger.info(
                    f"Inference worker ready (strategy={batch_config.strategy}, "
                    f"chunk_size={batch_config.chunk_size}{loglikelihood_str})"
                )

            if init_queue is not None:
                init_queue.put(WorkerReady(worker_id, init_time, harness_config.to_dict()))

            if start_event is not None:
                start_event.wait()

            asyncio.run(
                strategy.run(
                    item_queue,
                    harness,
                    result_queue,
                    max_concurrency,
                    worker_logger,
                    total_instances,
                    num_workers,
                )
            )

            worker_logger.info("Processing complete")
        finally:
            # Clean up harness resources (including sandbox manager)
            asyncio.run(harness.cleanup())
            # Clean up provider
            close_fn = getattr(harness.provider, "close", None)
            if callable(close_fn):
                close_fn()

    except Exception as e:
        import traceback

        worker_logger.error(f"Worker process failed: {e}")
        worker_logger.error(traceback.format_exc())
        result_queue.put(
            ResultItem(
                model_name=model_name,
                task_id=WORKER_FATAL,
                instance_idx=-1,
                instance=None,
                request=None,
                outputs=[],
                error=f"Worker process crashed: {e}",
            )
        )
        sys.exit(1)


__all__ = [
    "inference_worker",
]
