"""vLLM provider."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from olmo_eval.common.debug import is_debug_provider, is_debug_requests
from olmo_eval.common.types import (
    CONTEXT_CUT_TOKENS_KEY,
    PROMPT_OPENS_THINK_KEY,
    THINK_CLOSED_KEY,
    LMOutput,
    LMRequest,
    LogProbEntry,
    RequestType,
    SamplingParams,
)
from olmo_eval.inference.base import InferenceProvider
from olmo_eval.inference.hf_cache import refresh_hf_cache
from olmo_eval.inference.providers.vllm_server import _replace_context_text
from olmo_eval.inference.request_utils import (
    prompt_opens_think,
    think_close_token_id,
    think_closed,
)
from olmo_eval.inference.tokenizer_utils import (
    encode_context_and_continuation,
    rolling_token_windows,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from vllm import LLM
    from vllm.outputs import RequestOutput


def _configure_vllm_logger(worker_id: str | None) -> None:
    """Configure vLLM's logger to include worker_id in output.

    Args:
        worker_id: Worker identifier to include in log format, or None to use default format.
    """
    vllm_logger = logging.getLogger("vllm")

    # Remove existing handlers to avoid duplicates
    for handler in vllm_logger.handlers[:]:
        vllm_logger.removeHandler(handler)

    handler = logging.StreamHandler()
    if worker_id:
        handler.setFormatter(
            logging.Formatter(
                f"%(asctime)s [{worker_id}] [%(levelname)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    vllm_logger.addHandler(handler)
    vllm_logger.setLevel(logging.INFO)
    vllm_logger.propagate = False


def _get_token_string(logprob_obj: Any, token_id: int, tokenizer: Any = None) -> str:
    """Extract token string from vLLM logprob object."""
    if hasattr(logprob_obj, "decoded_token"):
        return logprob_obj.decoded_token
    if tokenizer is not None:
        return tokenizer.decode([token_id])
    return str(token_id)


def _coerce_logprob_to_num(logprob: Any) -> float:
    """Handle both old (float) and new (Logprob object) vLLM versions."""
    return getattr(logprob, "logprob", logprob)


def _convert_logprobs(
    vllm_logprobs: list[dict[int, Any]] | None,
    tokenizer: Any = None,
) -> list[LogProbEntry] | None:
    """Convert vLLM logprobs format to standard format.

    Works with both old (float) and new (Logprob object) vLLM versions.
    """
    if vllm_logprobs is None:
        return None

    result: list[LogProbEntry] = []
    for token_logprobs in vllm_logprobs:
        if not token_logprobs:
            continue
        # vLLM returns dict of {token_id: LogprobInfo}, take first (chosen) token
        token_id, logprob_obj = next(iter(token_logprobs.items()))
        token_str = _get_token_string(logprob_obj, token_id, tokenizer)
        logprob_val = _coerce_logprob_to_num(logprob_obj)
        result.append(
            {
                "token": token_str,
                "logprob": logprob_val,
                "token_id": int(token_id),
                "bytes": list(token_str.encode("utf-8")),
            }
        )

    return result


def _raw_visible_prefix(raw: str, visible: str, special_tokens: list[str]) -> str | None:
    """Keep a raw token decode through the visible prefix actually returned."""
    if not special_tokens:
        return None
    pattern = re.compile(
        "|".join(
            re.escape(token)
            for token in sorted(special_tokens, key=lambda token: len(token), reverse=True)
        )
    )
    if not pattern.sub("", raw).startswith(visible):
        return None
    remaining = len(visible)
    position = 0
    for marker in pattern.finditer(raw):
        size = marker.start() - position
        if remaining <= size:
            return raw[: position + remaining]
        remaining -= size
        position = marker.end()
    return raw[: position + remaining]


def rewrite_reasoning_markers(
    token_ids: Sequence[int], tokenizer: Any, open_id: int, close_id: int
) -> str:
    """Decode ``token_ids``, spelling the two reasoning markers ``<think>`` and ``</think>``.

    Every other run of ids decodes as vLLM's default does, skipping special tokens.
    """
    parts: list[str] = []
    run: list[int] = []
    for token_id in token_ids:
        if token_id in (open_id, close_id):
            if run:
                parts.append(tokenizer.decode(run, skip_special_tokens=True))
                run = []
            parts.append("<think>" if token_id == open_id else "</think>")
        else:
            run.append(token_id)
    if run:
        parts.append(tokenizer.decode(run, skip_special_tokens=True))
    return "".join(parts)


class VLLMProvider(InferenceProvider):
    """Provider using vLLM for high-throughput inference."""

    # Defaults for providers built without __init__ (tests); __init__ sets both from its kwargs.
    _chat_template_kwargs: dict[str, Any] = {}  # noqa: RUF012 - read only
    _reasoning_markers: tuple[str, str] | None = None

    supports_rolling_logprobs = True

    def __init__(
        self,
        model_name: str,
        tokenizer: str | None = None,
        attention_backend: str | None = None,
        worker_id: str | None = None,
        force_download: bool = False,
        **engine_kwargs,
    ) -> None:
        """Initialize the provider.

        Args:
            model_name: HuggingFace model identifier or local path.
            tokenizer: Tokenizer path/identifier. If not specified, uses the model path.
            attention_backend: Attention backend to use (e.g., "FLASHINFER", "FLASH_ATTN").
                If not specified, vLLM will auto-select based on available backends.
            worker_id: Optional worker identifier for logging. If provided, vLLM logs
                will include this identifier.
            force_download: Force-refresh Hugging Face model/tokenizer cache entries
                before initializing vLLM.
            **engine_kwargs: Additional arguments passed to vLLM LLM engine.
        """
        # Extra arguments for the tokenizer's chat template (e.g. {"enable_thinking": True} or
        # {"reasoning_effort": "high"}), applied to every chat prompt. vLLM's LLM rejects unknown
        # arguments, so take it, and the runner's startup_timeout, out before building the engine.
        self._chat_template_kwargs = dict(engine_kwargs.pop("chat_template_kwargs", None) or {})
        engine_kwargs.pop("startup_timeout", None)
        # A model whose reasoning sits between two special tokens other than <think> and </think>
        # (Gemma 4: "<|channel>" and "<channel|>") names them here, as [open, close]; generated
        # text then carries <think> and </think> in their place, so reasoning is handled as usual.
        markers = engine_kwargs.pop("reasoning_markers", None)
        self._reasoning_markers = (
            (markers[0], markers[1]) if markers and len(markers) == 2 else None
        )
        if markers and self._reasoning_markers is None:
            raise ValueError("reasoning_markers takes two tokens: [open, close]")

        # Set vLLM logging level - DEBUG if OLMO_EVAL_DEBUG_PROVIDER=1, otherwise WARNING
        if is_debug_provider():
            os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
        else:
            os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

        # Configure vLLM logger with worker_id if provided
        if worker_id:
            _configure_vllm_logger(worker_id)

        try:
            from vllm import LLM
        except ImportError as e:
            import traceback

            logger.error(f"Failed to import vllm: {e}")
            logger.error(traceback.format_exc())
            raise ImportError("vllm is required for VLLMProvider") from e

        super().__init__(model_name)
        self._worker_id = worker_id
        if force_download:
            model_revision = engine_kwargs.get("revision")
            cache_dir = engine_kwargs.get("download_dir") or engine_kwargs.get("cache_dir")
            token = engine_kwargs.get("token")
            refresh_hf_cache(
                model_name,
                revision=model_revision,
                cache_dir=cache_dir,
                token=token,
                force_download=True,
            )
            if tokenizer and tokenizer != model_name:
                tokenizer_revision = engine_kwargs.get("tokenizer_revision") or model_revision
                refresh_hf_cache(
                    tokenizer,
                    revision=tokenizer_revision,
                    cache_dir=cache_dir,
                    token=token,
                    force_download=True,
                )

        engine_kwargs.setdefault("gpu_memory_utilization", 0.8)

        # Configure attention backend if specified (e.g., FLASHINFER, FLASH_ATTN)
        if attention_backend:
            engine_kwargs.setdefault("attention_backend", attention_backend)

        # Use separate tokenizer if specified
        if tokenizer:
            engine_kwargs.setdefault("tokenizer", tokenizer)

        # Disable tqdm loading bar by default, enable with --debug-provider
        engine_kwargs.setdefault("use_tqdm_on_load", is_debug_provider())

        # Extract add_bos_token before passing to LLM (not a valid vLLM EngineArgs parameter).
        # When False, prompts will be pre-tokenized without special tokens and passed as token IDs,
        # matching the old framework's behavior (tokenizer(text, add_special_tokens=False)).
        self._add_bos_token: bool | None = engine_kwargs.pop("add_bos_token", None)

        self.llm: LLM = LLM(model=model_name, **engine_kwargs)
        self._closed = False

    def close(self) -> None:
        """Release the engine core when the evaluation worker finishes."""
        if not self._closed:
            self.llm.llm_engine.engine_core.shutdown()
            self._closed = True

    @property
    def max_length(self) -> int:
        """Get the maximum model context length."""
        if not hasattr(self, "_max_length"):
            self._max_length = self.llm.llm_engine.model_config.max_model_len
        return self._max_length

    def get_tokenizer(self) -> Any:
        """Get the tokenizer for this provider."""
        return self.llm.get_tokenizer()

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Encode context and continuation separately (robust to non-additive tokenization).

        Matches lm_eval behavior: trailing spaces from context are moved to continuation
        before tokenization to ensure consistent token boundaries.
        """
        tokenizer = self.llm.get_tokenizer()

        # Match lm_eval behavior: move trailing spaces from context to continuation
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = tokenizer.encode(context + continuation, add_special_tokens=False)
        context_enc = tokenizer.encode(context, add_special_tokens=False)
        continuation_enc = whole_enc[len(context_enc) :]

        return context_enc, continuation_enc

    def _build_sampling_params(self, params: SamplingParams) -> Any:
        """Convert SamplingParams to vLLM SamplingParams."""
        from vllm import SamplingParams as VLLMSamplingParams

        # Handle do_sample=False (greedy decoding)
        temperature = 0.0 if not params.do_sample else params.temperature
        top_p = None if not params.do_sample else params.top_p
        top_k = None if not params.do_sample else params.top_k

        # vLLM natively accepts max_tokens=None as "generate to the context limit",
        # matching our uncapped contract, so pass it through unchanged.
        kwargs: dict[str, Any] = {
            "max_tokens": params.max_tokens,
            "n": params.num_samples,
        }

        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if top_k is not None:
            kwargs["top_k"] = top_k
        if params.stop_sequences:
            kwargs["stop"] = list(params.stop_sequences)
        # Always request logprobs (default to 1) for metrics computation
        kwargs["logprobs"] = params.logprobs if params.logprobs is not None else 1

        return VLLMSamplingParams(**kwargs)

    def _format_prompt(self, request: LMRequest) -> str:
        """Format an LMRequest into the text prompt expected by inline vLLM."""
        if request.request_type == RequestType.CHAT and request.messages:
            tokenizer = self.llm.get_tokenizer()
            if not hasattr(tokenizer, "apply_chat_template"):
                raise ValueError("CHAT requests require a tokenizer with apply_chat_template")
            return tokenizer.apply_chat_template(
                list(request.messages),
                tokenize=False,
                add_generation_prompt=True,
                **self._chat_template_kwargs,
            )

        return request.prompt

    #: How many times to recount and cut a ContextFit text. A cut can merge or
    #: split tokens at its edge, so one pass may leave the prompt a token over.
    _CONTEXT_FIT_PASSES = 3

    def _fit_context(self, request: LMRequest, max_tokens: int | None) -> tuple[LMRequest, int]:
        """Cut the end of the request's ContextFit text until the prompt fits.

        As ``VLLMServerProvider._fit_context`` does: the prompt is counted as sent against
        the smaller of ``max_prompt_tokens`` and the window's room for ``max_tokens``.
        Returns the request to send and how many tokens of the text were cut.
        """
        fit = request.context_fit
        if fit is None:
            return request, 0
        room = self.max_length - (max_tokens or 0)
        budget = room if fit.max_prompt_tokens is None else min(fit.max_prompt_tokens, room)
        tokenizer = self.llm.get_tokenizer()
        add_special_tokens = self._add_bos_token is not False

        text, cut_tokens = fit.text, 0
        for _ in range(self._CONTEXT_FIT_PASSES):
            prompt = self._format_prompt(request)
            prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
            if prompt_tokens <= budget or not text:
                break
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)[
                "offset_mapping"
            ]
            overflow = min(prompt_tokens - budget, len(offsets))
            kept = text[: offsets[-overflow][0]] if overflow < len(offsets) else ""
            request = _replace_context_text(request, text, kept)
            text, cut_tokens = kept, cut_tokens + overflow
        return request, cut_tokens

    def generate(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        params = self._default_sampling_params(sampling_params)
        if params.truncate_prompt_tokens is not None or params.truncation_side is not None:
            logger.warning(
                "truncate_prompt_tokens or truncation_side has been set in the params, "
                "but is not supported for the VLLMProvider and will not be used."
            )
        vllm_params = self._build_sampling_params(params)

        fitted = [self._fit_context(req, params.max_tokens) for req in requests]
        prompt_strs = [self._format_prompt(req) for req, _ in fitted]

        if is_debug_requests():
            for i, prompt in enumerate(prompt_strs):
                logger.info(f"Prompt {i}:\n{prompt}")

        # When add_bos_token=False, pre-tokenize without special tokens and pass token IDs.
        # This bypasses vLLM's internal tokenization, matching the old framework behavior of
        # calling tokenizer(text, add_special_tokens=False) before passing to vLLM.
        if self._add_bos_token is False:
            tokenizer = self.llm.get_tokenizer()
            vllm_prompts: list = [
                {"prompt_token_ids": tokenizer.encode(p, add_special_tokens=False)}
                for p in prompt_strs
            ]
        else:
            vllm_prompts = prompt_strs

        # Disable tqdm progress bar - we use our own worker-scoped logging
        outputs: list[RequestOutput] = self.llm.generate(vllm_prompts, vllm_params, use_tqdm=False)

        tokenizer = self.llm.get_tokenizer()
        added_vocab = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else {}
        harmony_starts = {
            added_vocab[token] for token in ("<|channel|>", "<|start|>") if token in added_vocab
        }
        special_tokens = set(getattr(tokenizer, "all_special_tokens", []))
        special_tokens.update(
            str(token)
            for token in getattr(tokenizer, "added_tokens_decoder", {}).values()
            if token.special
        )
        # The default decode skips special tokens, so a special ``</think>`` shows only
        # in the generated ids.
        close_token_id = think_close_token_id(tokenizer)
        marker_ids: tuple[int, int] | None = None
        if self._reasoning_markers is not None:
            ids = tuple(tokenizer.convert_tokens_to_ids(token) for token in self._reasoning_markers)
            if any(i is None or i == getattr(tokenizer, "unk_token_id", None) for i in ids):
                raise ValueError(f"reasoning_markers {self._reasoning_markers} are not tokens")
            marker_ids = (ids[0], ids[1])
        results: list[list[LMOutput]] = []
        for output, (_, cut_tokens), prompt, request in zip(
            outputs, fitted, prompt_strs, requests, strict=True
        ):
            # The generation starts inside a trace the prompt opened, with no opening tag.
            opens_think = prompt_opens_think(prompt)
            request_outputs: list[LMOutput] = []
            for completion in output.outputs:
                logprobs = _convert_logprobs(completion.logprobs)

                # Compute metadata from logprobs
                metadata: dict[str, Any] = {}
                if logprobs:
                    sum_logits = sum(entry.get("logprob", 0.0) for entry in logprobs)
                    num_tokens = len(logprobs)
                    metadata = {
                        "sum_logits": sum_logits,
                        "num_tokens": num_tokens,
                        "num_tokens_all": num_tokens,
                    }

                metadata["finish_reason"] = completion.finish_reason
                metadata["completion_tokens"] = len(completion.token_ids)
                if completion.token_ids and completion.token_ids[0] in harmony_starts:
                    # vLLM's default decoder drops Harmony's reserved delimiters.
                    # Keep them for opt-in parsing; baseline text stays unchanged.
                    raw_text = tokenizer.decode(completion.token_ids, skip_special_tokens=False)
                    stop_reason = getattr(completion, "stop_reason", None)
                    if completion.finish_reason == "stop" and isinstance(stop_reason, str):
                        # Stop strings match the visible decode, and can also occur
                        # inside raw delimiter spellings or span removed delimiters.
                        truncated = _raw_visible_prefix(
                            raw_text, completion.text, list(special_tokens)
                        )
                        if truncated is None:
                            metadata["response_parser_error"] = (
                                "Cannot align Harmony token decode with returned completion text"
                            )
                        else:
                            raw_text = truncated
                    metadata["text_with_special_tokens"] = raw_text
                if cut_tokens:
                    metadata[CONTEXT_CUT_TOKENS_KEY] = cut_tokens
                if opens_think or request.record_thinking:
                    metadata[PROMPT_OPENS_THINK_KEY] = opens_think
                text = completion.text
                if marker_ids is not None and not isinstance(
                    getattr(completion, "stop_reason", None), str
                ):
                    # A stop string matches the visible decode, so leave such outputs as returned.
                    text = rewrite_reasoning_markers(completion.token_ids, tokenizer, *marker_ids)
                if opens_think:
                    closed = think_closed(text, completion.token_ids, close_token_id)
                    if closed is not None:
                        metadata[THINK_CLOSED_KEY] = closed

                request_outputs.append(
                    LMOutput(
                        text=text,
                        logprobs=logprobs,
                        metadata=metadata,
                    )
                )
            results.append(request_outputs)

        return results

    def describe_request(
        self,
        request: LMRequest,
        sampling_params: SamplingParams | None = None,
    ) -> dict[str, Any] | None:
        params = self._default_sampling_params(sampling_params)
        trace = super().describe_request(request, sampling_params)
        if trace is None:
            return None

        if request.request_type == RequestType.LOGLIKELIHOOD:
            trace["provider"] = "VLLMProvider"
            trace["endpoint"] = "llm.generate"
            trace["generation_kwargs"] = {
                "max_gen_toks": 1,
                "do_sample": False,
                "temperature": params.temperature,
                "prompt_logprobs": 1,
            }
            trace["stop_sequences"] = []
            trace["input_mode"] = "prompt_token_ids"
            return trace

        vllm_params = self._build_sampling_params(params)
        trace["provider"] = "VLLMProvider"
        trace["endpoint"] = "llm.generate"
        trace["generation_kwargs"] = {
            "max_gen_toks": vllm_params.max_tokens,
            "do_sample": params.do_sample and params.temperature > 0,
            "temperature": getattr(vllm_params, "temperature", params.temperature),
            "logprobs": getattr(vllm_params, "logprobs", None),
            "num_samples": vllm_params.n,
        }
        if getattr(vllm_params, "top_p", None) is not None:
            trace["generation_kwargs"]["top_p"] = vllm_params.top_p
        if getattr(vllm_params, "top_k", None) is not None:
            trace["generation_kwargs"]["top_k"] = vllm_params.top_k
        trace["stop_sequences"] = list(params.stop_sequences or ())
        trace["input_mode"] = "prompt_token_ids" if self._add_bos_token is False else "text"
        return trace

    def logprobs(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        from vllm import SamplingParams as VLLMSamplingParams

        params = self._default_sampling_params(sampling_params)
        if params.truncate_prompt_tokens is not None or params.truncation_side is not None:
            logger.warning(
                "truncate_prompt_tokens or truncation_side has been set in the params, "
                "but is not supported for the VLLMProvider and will not be used."
            )
        vllm_params = VLLMSamplingParams(
            prompt_logprobs=1,
            max_tokens=1,
            temperature=params.temperature,
        )

        tokenizer = self.llm.get_tokenizer()
        default_max_len = self.max_length

        # Each continuation becomes one or more vLLM inputs ("windows"): one,
        # left-truncated to fit, for an ordinary request, or as many as a
        # rolling request needs to score its whole text.
        token_inputs: list[list[int]] = []
        windows_per_continuation: list[list[tuple[list[int], int]]] = []
        # (num_tokens_all, overflow, window tokens if rolling else None)
        continuation_meta: list[tuple[int, int, int | None]] = []

        for request in requests:
            # Use per-request max_length if set (e.g., from task config), else provider default.
            max_len = request.max_length or default_max_len
            continuations = request.continuations or ()
            cont_prompts = request.continuation_prompts
            for i, continuation in enumerate(continuations):
                prompt = cont_prompts[i] if cont_prompts else request.prompt
                context_enc, continuation_enc = encode_context_and_continuation(
                    tokenizer, prompt, continuation
                )
                window_tokens: int | None = None
                if request.rolling:
                    if max_len > default_max_len:
                        raise ValueError(
                            f"rolling request max_length {max_len} exceeds the engine's "
                            f"max_model_len {default_max_len}"
                        )
                    # Inputs of max_length - 1 leave room for the one generated token.
                    window_tokens = max_len - 1
                    windows = rolling_token_windows(context_enc, continuation_enc, window_tokens)
                    overflow = 0
                else:
                    # Calculate overflow and left-truncate to max_length - 1
                    full_len = len(context_enc) + len(continuation_enc)
                    overflow = full_len - (max_len - 1)
                    inp = (context_enc + continuation_enc)[-(max_len - 1) :]
                    # Adjust ctxlen based on overflow
                    ctxlen = max(0, len(context_enc) - max(0, overflow))
                    windows = [(inp, ctxlen)]

                token_inputs.extend(window for window, _ in windows)
                windows_per_continuation.append(windows)
                # num_tokens_all counts the tokens sent to the model, overlap included.
                sent = sum(len(window) for window, _ in windows)
                continuation_meta.append((sent, overflow, window_tokens))

        # Call vLLM with token IDs instead of strings
        # Pass as list of dicts with prompt_token_ids key
        # Disable tqdm progress bar - we use our own worker-scoped logging
        prompts = [{"prompt_token_ids": tokens} for tokens in token_inputs]

        if is_debug_requests():
            logger.info(f"vLLM logprobs: {len(prompts)} inputs")
            logger.info(f"Sampling params: {vllm_params}")

        outputs: list[RequestOutput] = self.llm.generate(prompts, vllm_params, use_tqdm=False)

        # Parse results back to per-request structure
        output_iter = iter(outputs)
        windows_iter = iter(windows_per_continuation)
        meta_iter = iter(continuation_meta)
        results = []

        for request in requests:
            continuations = request.continuations or ()
            request_outputs = []

            for continuation in continuations:
                windows = next(windows_iter)
                num_tokens_all, overflow, window_tokens = next(meta_iter)

                logprob_entries: list[LogProbEntry] = []
                total = 0.0
                is_greedy = True
                for inp, ctxlen in windows:
                    entries, window_total, window_greedy = _score_window(
                        next(output_iter), inp, ctxlen, tokenizer
                    )
                    logprob_entries.extend(entries)
                    total += window_total
                    is_greedy = is_greedy and window_greedy

                metadata: dict[str, Any] = {
                    "total_logprob": total,
                    "sum_logits": total,  # Alias for compatibility
                    "num_tokens": len(logprob_entries),
                    "num_tokens_all": num_tokens_all,
                    "is_greedy": is_greedy,
                    "prompt_truncated_tokens": max(0, overflow),
                }
                if window_tokens is not None:
                    expected = sum(len(window) - ctxlen for window, ctxlen in windows)
                    if len(logprob_entries) != expected:
                        # A missing token would drop out of the sum but not the bytes.
                        raise RuntimeError(
                            f"rolling request scored {len(logprob_entries)} of {expected} tokens"
                        )
                    metadata["num_windows"] = len(windows)
                    metadata["window_tokens"] = window_tokens
                request_outputs.append(
                    LMOutput(text=continuation, logprobs=logprob_entries, metadata=metadata)
                )

            results.append(request_outputs)

        return results

    async def agenerate(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        """Async generate completions.

        Runs the synchronous vLLM generate in a thread pool to avoid blocking.

        Args:
            requests: Batch of requests to process.
            sampling_params: Sampling configuration.

        Returns:
            List of output lists, one per request.
        """
        return await asyncio.to_thread(self.generate, requests, sampling_params)

    async def alogprobs(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        """Async compute logprobs for continuations.

        Runs the synchronous vLLM logprobs in a thread pool to avoid blocking.

        Args:
            requests: Batch of requests with continuations to score.

        Returns:
            List of output lists with logprobs populated.
        """
        return await asyncio.to_thread(self.logprobs, requests, sampling_params)


def _score_window(
    output: RequestOutput, inp: list[int], ctxlen: int, tokenizer: Any
) -> tuple[list[LogProbEntry], float, bool]:
    """Logprob entries, their sum, and greediness for the tokens ``inp[ctxlen:]``."""
    logprob_entries: list[LogProbEntry] = []
    total = 0.0
    is_greedy = True

    prompt_logprobs = output.prompt_logprobs or []
    # Skip the first ctxlen positions (context tokens)
    cont_logprobs = prompt_logprobs[ctxlen:] if ctxlen < len(prompt_logprobs) else []
    # Get continuation token IDs from the actual input
    cont_tokens = inp[ctxlen:]

    for token_id, token_probs in zip(cont_tokens, cont_logprobs, strict=True):
        if not token_probs:
            continue

        # Check if this token is the argmax (greedy choice).
        # Must check BEFORE the lp_obj gate so we catch non-greedy tokens
        # even when they aren't in the top-k returned by prompt_logprobs.
        if is_greedy:
            max_token_id = max(
                token_probs.keys(),
                key=lambda tid: _coerce_logprob_to_num(token_probs[tid]),
            )
            if max_token_id != token_id:
                is_greedy = False

        # Look up logprob for the actual continuation token (not first key in dict)
        lp_obj = token_probs.get(token_id)
        if lp_obj is None:
            continue
        logprob_val = _coerce_logprob_to_num(lp_obj)

        token_str = _get_token_string(lp_obj, token_id, tokenizer)
        logprob_entries.append(
            {
                "token": token_str,
                "logprob": logprob_val,
                "token_id": int(token_id),
                "bytes": list(token_str.encode("utf-8")),
            }
        )
        total += logprob_val

    return logprob_entries, total, is_greedy
