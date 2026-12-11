"""Inline SGLang provider for text and image-conditioned generation."""

from __future__ import annotations

import asyncio
import math
import os
import sys
import threading
from collections.abc import Coroutine
from concurrent.futures import Future
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Literal, TypeVar

from jinja2 import TemplateError

from olmo_eval.common.images import resolve_images
from olmo_eval.common.logging import get_logger
from olmo_eval.common.types import (
    PROMPT_OPENS_THINK_KEY,
    THINK_CLOSED_KEY,
    LMOutput,
    LMRequest,
    LogProbEntry,
    RequestType,
    SamplingParams,
)
from olmo_eval.inference.base import InferenceProvider
from olmo_eval.inference.errors import CONTEXT_OVERFLOW_KEY, REQUEST_ERROR_KEY
from olmo_eval.inference.hf_cache import refresh_hf_cache
from olmo_eval.inference.providers.sglang_profiles import prepare_profile
from olmo_eval.inference.request_utils import (
    chat_messages_for_request,
    prompt_opens_think,
    think_close_token_id,
    think_closed,
)

logger = get_logger(__name__)

_T = TypeVar("_T")

# Keep this allowlist aligned with the pinned olmo-sglang arithmetic options.
# Record exact startup values (None means unset), rather than duplicating the
# plugin's defaults or claiming that an automatic/per-layer choice is resolved.
_ARITHMETIC_ENVIRONMENT = (
    "OLMO_SGLANG_CORE_COMPAT",
    "OLMO_SGLANG_ROUNDING_KERNELS",
    "OLMO_SGLANG_ROUTING_KERNELS",
    "OLMO_SGLANG_ROUTING_TAIL",
    "OLMO_SGLANG_ROUTER_INPUT",
    "OLMO_SGLANG_SHARED_ADD_NORM",
    "OLMO_SGLANG_KDA_PROJECTIONS",
    "OLMO_SGLANG_KDA_GATE_PROJECTIONS",
    "OLMO_SGLANG_MOE_PROJECTIONS",
    "OLMO_SGLANG_SAMPLER",
)


def _require_original_logprobs() -> None:
    """Establish raw model logprobs before plugins can import the sampler."""
    value = os.environ.setdefault("SGLANG_RETURN_ORIGINAL_LOGPROB", "1")
    if value.lower() not in ("1", "true"):
        raise ValueError(
            "SGLangProvider requires raw model logprobs: set "
            "SGLANG_RETURN_ORIGINAL_LOGPROB=1 before starting the worker."
        )
    for name in (
        "sglang.srt.layers.sampler",
        "sglang.srt.speculative.standalone_worker_v2",
    ):
        module = sys.modules.get(name)
        if (
            module is not None
            and getattr(module, "SGLANG_RETURN_ORIGINAL_LOGPROB", None) is not True
        ):
            raise RuntimeError(
                f"{name} was already imported without raw model logprobs. "
                "Restart the worker with SGLANG_RETURN_ORIGINAL_LOGPROB=1; "
                "changing the environment after import cannot repair its cached convention."
            )


@dataclass
class _PreparedBatch:
    """A generate call's requests, prepared for one engine call."""

    params: SamplingParams
    grouped: list[list[LMOutput]]
    prepared: list[tuple[dict[str, Any], dict[str, Any]]]
    positions: list[int]
    engine_kwargs: dict[str, Any]


def _require_cuda() -> None:
    """Fail before plugin registration when the worker has no usable CUDA device."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "SGLangProvider requires a usable CUDA device, but torch.cuda.is_available() "
            "is False. SGLang rolls back to CPU, after which model registration fails on "
            "missing fused kernels and reports an AttributeError that hides this cause. "
            "Run the worker in a CUDA runtime with the GPU driver visible."
        )


class SGLangProvider(InferenceProvider):
    """Run generation with a locally installed SGLang engine.

    Install the `sglang` extra in a compatible GPU runtime. Continuation likelihood
    scoring and tool requests are not supported by this provider.
    """

    def __init__(
        self,
        model_name: str,
        *,
        tokenizer: str | None = None,
        revision: str | None = None,
        force_download: bool = False,
        trust_remote_code: bool = False,
        dtype: str = "auto",
        max_model_len: int | None = None,
        max_concurrency: int | None = None,
        tensor_parallel_size: int | None = None,
        add_bos_token: bool | None = None,
        model_registration: str | None = None,
        enable_multimodal: bool = False,
        prompt_format: Literal["chat", "document"] = "chat",
        profile: str = "auto",
        startup_timeout: float | None = None,
        skip_special_tokens: bool | None = None,
        **kwargs: Any,
    ) -> None:
        # The runner reads startup_timeout from the provider config to extend its wait for workers
        # to initialize (a slow weight load from network storage). The in-process engine has no
        # startup timeout of its own, and sglang.Engine rejects unknown arguments, so drop it here.
        del startup_timeout
        super().__init__(model_name)
        if prompt_format not in ("chat", "document"):
            raise ValueError("prompt_format must be 'chat' or 'document'")
        if prompt_format == "document" and (not enable_multimodal or add_bos_token is not None):
            raise ValueError(
                "Document prompts require enable_multimodal and processor-owned BOS/EOS"
            )
        if enable_multimodal and kwargs.get("language_model_only"):
            raise ValueError("enable_multimodal conflicts with language_model_only")
        if kwargs.get("skip_tokenizer_init"):
            raise ValueError("SGLangProvider requires tokenizer initialization for chat and stops")
        if tensor_parallel_size is not None:
            if "tp_size" in kwargs and kwargs["tp_size"] != tensor_parallel_size:
                raise ValueError("tensor_parallel_size and tp_size must agree")
            kwargs["tp_size"] = tensor_parallel_size
        if force_download:
            refresh_hf_cache(
                model_name,
                revision=revision,
                cache_dir=kwargs.get("download_dir"),
                force_download=True,
            )
            if tokenizer and tokenizer != model_name:
                refresh_hf_cache(
                    tokenizer,
                    revision=revision,
                    cache_dir=kwargs.get("download_dir"),
                    force_download=True,
                )
        _require_original_logprobs()
        _require_cuda()
        if model_registration:
            module, name = model_registration.split(":", 1)
            getattr(import_module(module), name)()
        options: dict[str, Any] = dict(
            kwargs, model_path=model_name, dtype=dtype, trust_remote_code=trust_remote_code
        )
        for key, value in (
            ("tokenizer_path", tokenizer),
            ("revision", revision),
            ("context_length", max_model_len),
            ("max_running_requests", max_concurrency),
        ):
            if value is not None:
                options[key] = value
        if enable_multimodal:
            options["enable_multimodal"] = True
        self.profile_report = prepare_profile(profile, options, model_registration)
        options = {**self.profile_report["defaults"], **options}
        self.profile_report["arithmetic_environment"] = {
            name: os.environ.get(name) for name in _ARITHMETIC_ENVIRONMENT
        }
        logger.info("SGLang profile: %s", self.profile_report)
        self._add_bos_token = add_bos_token
        # None keeps SGLang's default (special tokens dropped from the text). False keeps
        # them, for a model whose reasoning tags are special tokens (Qwen4's <think> and
        # </think>): without them the scorers cannot tell a trace from its answer.
        self._skip_special_tokens = skip_special_tokens
        self.prompt_format = prompt_format
        self.supports_images = enable_multimodal
        sglang = import_module("sglang")
        _require_original_logprobs()
        self.engine = sglang.Engine(**options)
        self.recommended_batch_sequences: int | None = (
            options["max_running_requests"]
            if self.profile_report["selected"] != "generic"
            else None
        )
        self.profile_report["effective_options"] = {
            key: options[key]
            for key in (
                "max_running_requests",
                "max_total_tokens",
                "max_mamba_cache_size",
                "mem_fraction_static",
                "disable_radix_cache",
                "chunked_prefill_size",
                "cuda_graph_backend_decode",
                "cuda_graph_max_bs_decode",
                "cuda_graph_bs_decode",
                "cuda_graph_backend_prefill",
                "mamba_radix_cache_strategy",
                "context_length",
                "attention_backend",
                "sampling_backend",
                "moe_runner_backend",
                "moe_a2a_backend",
            )
            if key in options
        }
        # ServerArgs resolves defaults that were omitted from the constructor,
        # including the generic/fallback path. Avoid importing GPU modules here.
        server_args = getattr(self.engine.tokenizer_manager, "server_args", None)
        for key in (
            "attention_backend",
            "sampling_backend",
            "disable_radix_cache",
            "moe_runner_backend",
            "moe_a2a_backend",
        ):
            value = getattr(server_args, key, None)
            if type(value) in (str, bool, int, float):
                self.profile_report["effective_options"][key] = value
        if self.recommended_batch_sequences is not None:
            # Persist resolved capacity as well as requested settings; state pools
            # can lower admission. Older runtimes may not expose this diagnostic.
            try:
                info = self.engine.get_server_info()
                states = info.get("internal_states", []) if isinstance(info, dict) else []
                if len(states) == 1 and isinstance(states[0], dict):
                    memory = states[0].get("memory_usage")
                    if isinstance(memory, dict):
                        self.profile_report["engine_memory"] = memory
                    capacity = states[0].get("effective_max_running_requests_per_dp")
                    if type(capacity) is int and capacity > 0:
                        self.recommended_batch_sequences = min(
                            self.recommended_batch_sequences, capacity
                        )
                        self.profile_report["effective_max_running_requests"] = capacity
            except Exception:
                logger.debug("Resolved SGLang capacity unavailable", exc_info=True)
        # The request-length caps the engine derives from its KV pool decide what a request
        # generates; the engine keeps them from startup, so reading them makes no server call.
        scheduler_info = getattr(self.engine, "scheduler_info", None)
        if isinstance(scheduler_info, dict):
            for key in ("max_total_num_tokens", "max_req_input_len"):
                value = scheduler_info.get(key)
                if type(value) is int and value > 0:
                    self.profile_report[key] = value
        self._closed = False
        self._think_close_id: int | None = None
        self._think_close_id_known = False
        self._capacity_checked = False
        self._previous_batch: tuple[int, int, int, int] | None = None
        self._loop_lock = threading.Lock()
        self._loop_thread: threading.Thread | None = None

    def _on_engine_loop(self, coroutine: Coroutine[Any, Any, _T]) -> Future[_T]:
        """Run a coroutine on the engine's event loop, from any thread but that loop's.

        SGLang binds its tokenizer manager to ``engine.loop``, and ``Engine.generate`` drives
        that loop with ``run_until_complete``, so two threads calling it at once fail with
        "this event loop is already running". One daemon thread instead runs the loop for the
        provider's lifetime and every later engine call is submitted to it, so concurrent
        calls reach the scheduler together and are batched there. Startup calls that ran
        before this thread existed (``get_server_info``) used the same loop.
        """
        with self._loop_lock:
            if self._loop_thread is None:
                thread = threading.Thread(
                    target=self.engine.loop.run_forever, name="sglang-engine-loop", daemon=True
                )
                thread.start()
                self._loop_thread = thread
        return asyncio.run_coroutine_threadsafe(coroutine, self.engine.loop)

    def _server_info(self) -> dict[str, Any]:
        """The fields of ``Engine.get_server_info()`` that the capacity hint reads.

        ``Engine.get_server_info`` drives ``engine.loop`` itself, which fails while the
        provider's thread runs that loop, so ask the tokenizer manager on the loop instead.
        """
        manager = self.engine.tokenizer_manager
        states = self._on_engine_loop(manager.get_internal_state()).result()
        return {"dp_size": getattr(manager.server_args, "dp_size", 1), "internal_states": states}

    def get_tokenizer(self) -> Any:
        """Return the engine's tokenizer."""
        return self.engine.tokenizer_manager.tokenizer

    def _validate_request(self, request: LMRequest) -> None:
        if request.tools or request.request_type == RequestType.LOGLIKELIHOOD:
            raise NotImplementedError("SGLangProvider supports text and chat generation only")
        if request.images and not self.supports_images:
            raise NotImplementedError("Image requests require enable_multimodal=True")
        if request.request_type == RequestType.CHAT and not request.messages:
            raise ValueError("CHAT requests require messages")

    def _think_close_token_id(self) -> int | None:
        """The id of ``</think>`` when the tokenizer holds it as one token, looked up once."""
        if not self._think_close_id_known:
            self._think_close_id = think_close_token_id(self.get_tokenizer())
            self._think_close_id_known = True
        return self._think_close_id

    def _format_prompt(self, request: LMRequest) -> str:
        self._validate_request(request)
        if request.request_type == RequestType.CHAT:
            return self.get_tokenizer().apply_chat_template(
                list(request.messages), tokenize=False, add_generation_prompt=True
            )
        return request.prompt

    def _prepare_multimodal_request(self, request: LMRequest) -> tuple[list[int], list[Any] | None]:
        """Resolve lazy images in the worker and let the model processor own their layout."""
        images = list(resolve_images(request.images) or ())
        if request.images and not images:
            raise ValueError("The image request resolved to no images")
        processor = self.engine.tokenizer_manager.processor
        tokenizer = self.get_tokenizer()
        messages = chat_messages_for_request(request)
        if any(not isinstance(m.get("content", "") or "", str) for m in messages):
            raise NotImplementedError(
                "Supply plain text messages and attach images via LMRequest.images"
            )
        if self.prompt_format == "document":
            build_ids = getattr(processor, "document_prompt_ids", None)
            if not callable(build_ids):
                raise NotImplementedError("The model processor must implement document_prompt_ids")
            texts = [m.get("content", "") for m in messages if m.get("content")]
            ids = build_ids(texts[0] if texts else "", num_images=len(images))
            # Core's plain-document format encodes later turns separately with
            # a leading space; joining before tokenization can change boundaries.
            for text in texts[1:]:
                ids.extend(tokenizer.encode(" " + text, add_special_tokens=False))
        else:
            if processor is None:
                raise NotImplementedError("The engine did not load a multimodal processor")
            chat = []
            attached = False
            for message in messages:
                content = [{"type": "text", "text": message.get("content", "") or ""}]
                if message.get("role") == "user" and not attached:
                    content = [{"type": "image", "image": image} for image in images] + content
                    attached = True
                chat.append({**message, "content": content})
            if images and not attached:
                raise ValueError("An image chat request requires a user turn")
            text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(text, add_special_tokens=False)
            # Match Core/Molmo2: the template may already contain the boundary.
            # Use the same rule for image and text-only rows in multimodal mode.
            if self._add_bos_token is not False:
                bos = tokenizer.bos_token_id
                if bos is None:
                    bos = tokenizer.eos_token_id
                if bos is not None and (not ids or ids[0] != bos):
                    ids.insert(0, bos)
        return ids, images or None

    def _prepare_request(self, request: LMRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        self._validate_request(request)
        if self.supports_images:
            ids, images = self._prepare_multimodal_request(request)
            return {"input_ids": ids, "image_data": images}, {
                "input_token_ids": ids,
                "num_images": len(images or ()),
                "prompt_format": self.prompt_format,
            }
        prompt = self._format_prompt(request)
        # The generation starts inside a trace the prompt opened, with no opening tag.
        opens_think = prompt_opens_think(prompt)
        recorded = (
            {PROMPT_OPENS_THINK_KEY: opens_think} if opens_think or request.record_thinking else {}
        )
        if self._add_bos_token is False:
            ids = self.get_tokenizer().encode(prompt, add_special_tokens=False)
            return {"input_ids": ids}, recorded
        return {"prompt": prompt}, recorded

    def _build_sampling_params(self, params: SamplingParams) -> dict[str, Any]:
        if params.truncate_prompt_tokens is not None or params.truncation_side is not None:
            raise NotImplementedError("SGLangProvider does not support prompt truncation")
        if params.fit_max_tokens_to_context:
            raise NotImplementedError("SGLangProvider does not support fitting tokens to context")
        if params.num_samples < 1:
            raise ValueError("num_samples must be positive")
        if params.logprobs is not None and params.logprobs < 0:
            raise NotImplementedError("SGLangProvider requires a nonnegative top-logprob count")
        return {
            "max_new_tokens": params.max_tokens,
            "temperature": params.temperature if params.do_sample else 0.0,
            "top_p": params.top_p if params.do_sample and params.top_p is not None else 1.0,
            "top_k": params.top_k if params.do_sample and params.top_k is not None else -1,
            "stop": list(params.stop_sequences or ()),
            "n": 1,
            **(
                {"skip_special_tokens": self._skip_special_tokens}
                if getattr(self, "_skip_special_tokens", None) is not None
                else {}
            ),
        }

    def _consider_larger_batches(self, outputs: list[LMOutput], params: SamplingParams) -> None:
        """Offer one conservative hint using resolved pools, never raw free VRAM."""
        if self._capacity_checked:
            return
        if params.max_tokens is None or len(outputs) < 16:
            self._previous_batch = None
            return
        prompt_lengths = [output.metadata.get("prompt_tokens") for output in outputs]
        if any(type(length) is not int or length <= 0 for length in prompt_lengths):
            self._previous_batch = None
            return
        if any(output.metadata.get("num_retractions", 0) for output in outputs):
            self._previous_batch = None
            return
        longest_prompt = max(prompt_lengths)
        batch = (len(outputs), params.num_samples, params.max_tokens, longest_prompt)
        previous = self._previous_batch
        self._previous_batch = batch
        if previous is None or previous[:3] != batch[:3]:
            return
        self._capacity_checked = True
        # Telemetry is optional across SGLang versions. A failed diagnostic must
        # never discard successful generations or turn into an inference retry.
        try:
            info = self._server_info()
        except Exception:
            logger.debug("SGLang capacity diagnostic unavailable", exc_info=True)
            return
        if not isinstance(info, dict) or info.get("dp_size", 1) != 1:
            return
        states = info.get("internal_states")
        if not isinstance(states, list) or len(states) != 1 or not isinstance(states[0], dict):
            return
        state = states[0]
        # Do not use the requested server_args limit: KDA state pools can lower it.
        capacity = state.get("effective_max_running_requests_per_dp")
        memory = state.get("memory_usage")
        if not isinstance(memory, dict):
            return
        tokens = memory.get("token_capacity")
        if type(capacity) is not int or type(tokens) is not int:
            return
        sequences = len(outputs)
        target = 2 * sequences
        # Reserve half the token pool, using the largest observed expanded prompt
        # and the full output cap, rather than the often much shorter actual output.
        token_budget = target * (max(longest_prompt, previous[3]) + params.max_tokens)
        if capacity < target or tokens < 2 * token_budget:
            return
        chunk_size = target // params.num_samples
        logger.warning(
            "Consider increasing concurrency: repeated SGLang calls supplied %d sequences, "
            "but the effective engine limit is %d and the token-cache capacity is %d. "
            "Try adding '-o batching.chunk_size=%d' after your existing --harness argument. "
            "This supplies up to %d sequences at %d sample(s) per example. "
            "Benchmark throughput and peak memory; this is capacity headroom, not a "
            "guarantee of a speedup or sufficient transient memory. Settings are unchanged.",
            sequences,
            capacity,
            tokens,
            chunk_size,
            target,
            params.num_samples,
        )

    def generate(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        """Generate completions and retain sampled-token probabilities and engine metadata."""
        batch = self._prepare_batch(requests, sampling_params)
        if batch is None:
            return []
        outputs = self._on_engine_loop(self.engine.async_generate(**batch.engine_kwargs)).result()
        return self._finish_batch(batch, outputs)

    def _prepare_batch(
        self, requests: list[LMRequest], sampling_params: SamplingParams | None
    ) -> _PreparedBatch | None:
        """Validate and render the requests; None when there is nothing to send."""
        params = self._default_sampling_params(sampling_params)
        if self._closed:
            raise RuntimeError("SGLangProvider is closed")
        sampling = self._build_sampling_params(params)
        _require_original_logprobs()
        if not requests:
            return None
        grouped: list[list[LMOutput]] = [[] for _ in requests]
        prepared = []
        positions = []
        first_error: Exception | None = None
        for index, request in enumerate(requests):
            try:
                item = self._prepare_request(request)
            except (ValueError, TypeError, OSError, TemplateError, NotImplementedError) as error:
                first_error = first_error or error
                grouped[index] = [
                    LMOutput(text="", metadata={REQUEST_ERROR_KEY: str(error)})
                    for _ in range(params.num_samples)
                ]
            else:
                prepared.append(item)
                positions.append(index)
        if not prepared:
            assert first_error is not None
            raise first_error
        inputs = {
            key: [item[0][key] for item in prepared for _ in range(params.num_samples)]
            for key in prepared[0][0]
        }
        if "image_data" in inputs and not any(inputs["image_data"]):
            del inputs["image_data"]
        return _PreparedBatch(
            params=params,
            grouped=grouped,
            prepared=prepared,
            positions=positions,
            engine_kwargs={
                **inputs,
                "sampling_params": sampling,
                "return_logprob": True,
                "top_logprobs_num": params.logprobs if params.logprobs is not None else 1,
            },
        )

    def _finish_batch(self, batch: _PreparedBatch, outputs: Any) -> list[list[LMOutput]]:
        """Convert the engine's completions and place them back in request order."""
        params, grouped, prepared = batch.params, batch.grouped, batch.prepared
        if not isinstance(outputs, list) or len(outputs) != len(prepared) * params.num_samples:
            raise RuntimeError("SGLang returned an unexpected number of completions")
        converted = [self._convert_output(output) for output in outputs]
        if all(REQUEST_ERROR_KEY in output.metadata for output in converted):
            raise RuntimeError(
                f"SGLang aborted every generation: {converted[0].metadata[REQUEST_ERROR_KEY]}"
            )
        for offset, position in enumerate(batch.positions):
            samples = converted[offset * params.num_samples : (offset + 1) * params.num_samples]
            failures = [
                o.metadata[REQUEST_ERROR_KEY] for o in samples if REQUEST_ERROR_KEY in o.metadata
            ]
            overflow = bool(failures) and all(
                o.metadata.get(CONTEXT_OVERFLOW_KEY, False)
                for o in samples
                if REQUEST_ERROR_KEY in o.metadata
            )
            for output in samples:
                output.metadata.update(prepared[offset][1])
                if output.metadata.get(PROMPT_OPENS_THINK_KEY):
                    # Whether that trace closed, from the text and the generated ids.
                    closed = think_closed(
                        output.text or "",
                        output.metadata.get("output_token_ids"),
                        self._think_close_token_id(),
                    )
                    if closed is not None:
                        output.metadata[THINK_CLOSED_KEY] = closed
                if failures:
                    # The scorer expects the complete requested sample budget.
                    # Mark the whole request, including any successful samples,
                    # rather than silently scoring an incomplete pass@k panel.
                    output.metadata[REQUEST_ERROR_KEY] = str(failures[0])
                    if overflow:
                        output.metadata[CONTEXT_OVERFLOW_KEY] = True
            grouped[position] = samples
        self._consider_larger_batches(
            [o for o in converted if REQUEST_ERROR_KEY not in o.metadata], params
        )
        return grouped

    def _convert_output(self, output: dict[str, Any]) -> LMOutput:
        metadata = dict(output["meta_info"])
        finish_reason = metadata.get("finish_reason")
        reason = finish_reason.get("type") if isinstance(finish_reason, dict) else finish_reason
        if reason == "abort":
            # Failed requests are unscored; retain diagnostics, not partial
            # probability arrays in every result-queue payload.
            metadata.pop("output_token_logprobs", None)
            metadata.pop("output_top_logprobs", None)
            message = f"SGLang aborted generation: {finish_reason}"
            metadata.update(
                {
                    REQUEST_ERROR_KEY: message,
                    "finish_reason": "abort",
                    "sglang_finish_reason": finish_reason,
                }
            )
            # Only classify explicit length diagnostics, never generic aborts.
            if any(
                s in message.lower()
                for s in ("context length", "context overflow", "input length", "prompt length")
            ):
                metadata[CONTEXT_OVERFLOW_KEY] = True
            return LMOutput(text=output.get("text", ""), metadata=metadata)
        # The harness counts cap hits from the normalized string, while replay
        # diagnostics still need SGLang's matched token or length detail.
        metadata.update(finish_reason=reason, sglang_finish_reason=finish_reason)
        sampled = metadata.pop("output_token_logprobs")
        if len(sampled) != metadata["completion_tokens"]:
            raise RuntimeError("SGLang sampled logprobs do not cover every generated token")
        top = metadata.pop("output_top_logprobs", [])
        if top and len(top) != len(sampled):
            raise RuntimeError("SGLang top-logprobs do not align with sampled tokens")
        logprobs: list[LogProbEntry] = []
        for index, (logprob, token_id, *token_text) in enumerate(sampled):
            if not math.isfinite(float(logprob)):
                raise RuntimeError("SGLang returned a non-finite sampled-token logprob")
            entry: LogProbEntry = {
                "token": token_text[0]
                if token_text and token_text[0] is not None
                else self.get_tokenizer().decode([token_id]),
                "logprob": float(logprob),
                "token_id": token_id,
            }
            if top:
                entry["top_logprobs"] = [
                    {"token": self.get_tokenizer().decode([item[1]]), "logprob": float(item[0])}
                    for item in top[index]
                ]
            logprobs.append(entry)
        token_ids = [item[1] for item in sampled]
        metadata.update(
            output_token_ids=token_ids,
            sum_logits=sum(entry["logprob"] for entry in logprobs),
            num_tokens=len(logprobs),
            num_tokens_all=metadata["completion_tokens"],
            sglang_return_original_logprob="1",
        )
        return LMOutput(text=output["text"], logprobs=logprobs, metadata=metadata)

    def describe_request(
        self, request: LMRequest, sampling_params: SamplingParams | None = None
    ) -> dict[str, Any]:
        """Record the effective engine request settings."""
        params = self._default_sampling_params(sampling_params)
        self._validate_request(request)
        sampling = self._build_sampling_params(params)
        return {
            "provider": type(self).__name__,
            "mode": "generate",
            "endpoint": "engine.generate",
            "input_mode": "input_ids"
            if self.supports_images or self._add_bos_token is False
            else "text",
            **(
                {"prompt_format": self.prompt_format, "images_attached": bool(request.images)}
                if self.supports_images
                else {}
            ),
            "generation_kwargs": {
                "max_gen_toks": sampling["max_new_tokens"],
                "temperature": sampling["temperature"],
                "do_sample": params.do_sample and params.temperature > 0,
                "top_p": sampling["top_p"],
                "top_k": sampling["top_k"],
                "num_samples": params.num_samples,
                "logprobs": params.logprobs if params.logprobs is not None else 1,
            },
            "stop_sequences": sampling["stop"],
            "sglang_return_original_logprob": "1",
            "serving_profile": {
                "selected": self.profile_report["selected"],
                "effective_options": dict(self.profile_report["effective_options"]),
            },
        }

    def logprobs(
        self, requests: list[LMRequest], sampling_params: SamplingParams | None = None
    ) -> list[list[LMOutput]]:
        """Reject continuation scoring until its token-boundary contract is implemented."""
        raise NotImplementedError("SGLangProvider does not yet support continuation scoring")

    async def agenerate(
        self, requests: list[LMRequest], sampling_params: SamplingParams | None = None
    ) -> list[list[LMOutput]]:
        """Generate without blocking the harness loop; concurrent calls share engine batches.

        Each call awaits its own engine request instead of holding a thread, so a scaffold's
        concurrent conversations are all in the engine at once. Rendering and conversion run
        in worker threads, as ``generate`` did here before.
        """
        batch = await asyncio.to_thread(self._prepare_batch, requests, sampling_params)
        if batch is None:
            return []
        outputs = await asyncio.wrap_future(
            self._on_engine_loop(self.engine.async_generate(**batch.engine_kwargs))
        )
        return await asyncio.to_thread(self._finish_batch, batch, outputs)

    def close(self) -> None:
        """Release engine processes when the evaluation worker finishes."""
        if not self._closed:
            self.engine.shutdown()
            with self._loop_lock:
                thread, self._loop_thread = self._loop_thread, None
            if thread is not None:
                self.engine.loop.call_soon_threadsafe(self.engine.loop.stop)
                thread.join(timeout=30)
            self._closed = True

    def shutdown(self) -> None:
        """Release engine processes and GPU memory."""
        self.close()
