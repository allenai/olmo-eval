"""Qwen3.5 / 3.6 / 3.8 / Qwen4 and Gemma 4 vision-language checkpoints on the OLMo-core backend.

A Hugging Face Qwen VL checkpoint (a hub id such as ``Qwen/Qwen3.5-9B`` or a local folder whose
``config.json`` has ``model_type`` ``qwen3_5``, ``qwen3_5_moe`` or ``qwen4_moe``) is converted into
OLMo-core's native :class:`~olmo_core.nn.vision.qwen3_5_vl.Qwen3_5VL` (dense or MoE-v2 LM) or
:class:`~olmo_core.nn.vision.qwen4_vl.Qwen4VL` and decoded there, so a Qwen baseline runs through
the same model code path as our checkpoints rather than through ``transformers``. Prompts use the
checkpoint's own chat template and processor (Qwen's default image resolution), with Qwen's
default thinking mode unless ``thinking`` overrides it. Qwen4's processor is remote code (needs
``tiktoken`` and transformers with Qwen4-MoE) and tokenizes the chat itself.

Greedy decoding only, ``batch_size`` requests decoded together with OLMo-core's cached decoding.
Needs an OLMo-core with :mod:`olmo_core.nn.vision.qwen3_5_vl` MoE and cached-decoding support
(OLMo-core #1003, #1004, #1007), and :mod:`olmo_core.nn.vision.qwen4_vl` for Qwen4; pass it with
``-o provider.package=...``.

Gemma 4 (``model_type`` ``gemma4``, e.g. ``google/gemma-4-26B-A4B-it``) runs on
:class:`~olmo_core.nn.vision.gemma4_vl.Gemma4VL` the same way: its processor tokenizes the chat
with the images inline (default ``max_soft_tokens`` 280), thinking is off unless ``thinking=True``
(Gemma's default), and a ``<|channel>thought ... <channel|>`` block is dropped from the answer.

Nemotron 3 Nano Omni (``model_type`` ``NemotronH_Nano_Omni_Reasoning_V3``, e.g.
``nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16``) runs on
:class:`~olmo_core.nn.vision.nemotron_omni_vl.NemotronOmniVL` for images and text. Its remote-code
processor (dynamic resolution, 256-3328 image tokens per image) and chat template are used as
shipped; reasoning is on by default (``<think> ... </think>``, stripped from the answer).

Muse Glimmer (``model_type`` ``muse_glimmer``, e.g. ``meta-models/Muse-Glimmer-1.5-30B``) runs on
:class:`~olmo_core.nn.vision.muse_glimmer_vl.MuseGlimmerVL` (needs transformers 5.15+ for its
processor). It always reasons; ``reasoning_effort`` (low/medium/high/xhigh, template default
xhigh) sets the "Reasoning strength" line of its system turn. The model answers in harmony-like
messages: ``<|start|>assistant to=self<|message|>...<|eom|>`` (reasoning) then
``<|start|>assistant to=user<|message|>...<|eot|>``; only the last ``to=user`` message is kept.
Images are capped at ``image_tokens`` merged tokens (processor default 4096, native resolution
below the cap). The template stamps today's date into the system turn; it is pinned to
:data:`MUSE_CURRENT_DATE` so prompts do not change from day to day.
Inkling 2 Mini (``model_type`` ``inkling2_loop``, ``thinkingmachines/Inkling-2-Mini``) runs on
:class:`~olmo_core.nn.vision.inkling2_vl.Inkling2VL` (needs ``transformers >= 5.27`` for its
processor). Its processor does not resize: each image costs ``ceil(H/40) * ceil(W/40)`` tokens.
It always reasons; ``reasoning_effort`` (none/minimal/low/medium/high/xhigh/max or a float in
[0, 0.99], template default ``high`` = 0.9) is a system line. The model writes
``<|message_model|><|content_thinking|>...<|end_message|>`` then
``<|message_model|><|content_text|>answer<|end_message|>`` and stops on
``<|content_model_end_sampling|>``; only the ``content_text`` segments are kept.

MiniCPM-V 4.7 (``model_type`` ``minicpmv4_7``, ``openbmb/MiniCPM-V-4.7-35B-A3B``) runs on
:class:`~olmo_core.nn.vision.minicpm_v_vl.MiniCPMVVL` (a Qwen3.5-35B-A3B LM; needs
``transformers >= 5.18`` for its processor, parity-tested on 5.27.1). Its ChatML template turns
thinking off unless ``thinking=True`` (``enable_thinking``; an empty ``<think></think>`` is
prefilled otherwise) and has no reasoning levels. Images are a thumbnail plus up to
``max_slices`` 448-px slices (default 36, the model card's recommendation for images; the
processor's own default is 9), 64 tokens per slice in the default ``16x`` mode.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import threading
from pathlib import Path
from typing import Any

from olmo_eval.common.debug import is_debug_requests
from olmo_eval.common.images import resolve_images
from olmo_eval.common.types import (
    PROMPT_OPENS_THINK_KEY,
    THINK_CLOSED_KEY,
    LMOutput,
    LMRequest,
    RequestType,
    SamplingParams,
)
from olmo_eval.inference.base import InferenceProvider
from olmo_eval.inference.errors import REQUEST_ERROR_KEY
from olmo_eval.inference.request_utils import chat_messages_for_request

logger = logging.getLogger(__name__)

#: ``model_type`` values of the Qwen VL checkpoints this provider loads.
QWEN_VL_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen4_moe")

#: Qwen4 checkpoints: remote-code processor that must tokenize the chat itself.
QWEN4_MODEL_TYPES = ("qwen4_moe",)

#: Gemma 4 checkpoints (OLMo-core ``gemma4_vl``).
GEMMA4_MODEL_TYPES = ("gemma4",)

#: Nemotron 3 Nano Omni checkpoints (OLMo-core ``nemotron_omni_vl``; image + text only).
NEMOTRON_OMNI_MODEL_TYPES = ("NemotronH_Nano_Omni_Reasoning_V3",)

#: Muse Glimmer checkpoints (OLMo-core ``muse_glimmer_vl``; image + text only).
MUSE_GLIMMER_MODEL_TYPES = ("muse_glimmer",)

#: Inkling 2 (looped) checkpoints (OLMo-core ``inkling2_vl``).
INKLING2_MODEL_TYPES = ("inkling2_loop",)

#: MiniCPM-V 4.7 checkpoints (OLMo-core ``minicpm_v_vl``).
MINICPM_V_MODEL_TYPES = ("minicpmv4_7",)
#: MiniCPM-V's slice budget per image (model card: 36 for images; processor default 9).
MINICPM_V_MAX_SLICES = 36

#: Every ``model_type`` this provider loads.
NATIVE_VL_MODEL_TYPES = (
    QWEN_VL_MODEL_TYPES
    + GEMMA4_MODEL_TYPES
    + NEMOTRON_OMNI_MODEL_TYPES
    + MUSE_GLIMMER_MODEL_TYPES
    + INKLING2_MODEL_TYPES
    + MINICPM_V_MODEL_TYPES
)

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
#: Gemma 4 closes its thought channel with this token, and ends a turn with ``<turn|>``.
GEMMA_THOUGHT_OPEN = "<|channel>"
GEMMA_THOUGHT_CLOSE = "<channel|>"
GEMMA_STOP_TOKENS = ("<turn|>", "<|tool_response>")
#: Nemotron Omni ends a turn with ``<|im_end|>``; ``generation_config.json`` also stops on ``</s>``.
NEMOTRON_STOP_TOKENS = ("<|im_end|>", "</s>")
#: Muse Glimmer ends a turn with ``<|eot|>`` (``<|eom|>`` only ends one message, e.g. reasoning).
MUSE_STOP_TOKENS = ("<|eot|>", "<|end_of_text|>")
#: The date Muse Glimmer's chat template writes into the system turn (it defaults to today).
MUSE_CURRENT_DATE = "2026-12-20"
#: Header of the message that answers the user.
MUSE_ANSWER_HEADER = "to=user<|message|>"


def muse_answer(raw: str) -> tuple[str, bool]:
    """
    The last ``to=user`` message of Muse Glimmer output decoded with special tokens, and whether
    there was one (``False``: the budget ran out while reasoning; the text is then empty).
    """
    if MUSE_ANSWER_HEADER not in raw:
        return "", False
    body = raw.rsplit(MUSE_ANSWER_HEADER, 1)[1]
    for end in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|start|>"):
        body = body.split(end, 1)[0]
    return body.strip(), True


#: Inkling 2 ends a response with ``<|content_model_end_sampling|>`` (its eos token).
INKLING2_STOP_TOKENS = ("<|content_model_end_sampling|>",)
INKLING2_TEXT_OPEN = "<|content_text|>"
INKLING2_SEGMENT_CLOSE = "<|end_message|>"

#: MiniCPM-V 4.7 stops on ``<|im_end|>`` and ``<|endoftext|>`` (``generation_config.json``).
MINICPM_V_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")

#: Generation-budget kwargs other providers take that mean nothing here.
_IGNORED_KWARGS = {
    "autocast_dtype",
    "attention_backend",
    "bidirectional_image_attention",
    "max_crops",
    "max_multi_image_crops",
    "prompt_format",
    "startup_timeout",
    "tokenizer",
    "trust_remote_code",
    "use_cache",
}


def _model_type(model_name: str) -> str | None:
    """``model_type`` from a local ``config.json``, else from the hub config (no weights)."""
    local = Path(model_name) / "config.json"
    if local.is_file():
        with contextlib.suppress(Exception):
            return json.loads(local.read_text()).get("model_type")
        return None
    if Path(model_name).exists() or model_name.count("/") != 1:
        return None
    # Read config.json itself rather than AutoConfig: remote-code checkpoints (Nemotron Omni)
    # would otherwise need trust_remote_code just to report their model_type.
    try:
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(model_name, "config.json")).read_text()).get(
            "model_type"
        )
    except Exception:
        return None


def is_qwen_vl_checkpoint(model_name: str) -> bool:
    """Whether ``model_name`` is a HF Qwen3.5-family VL checkpoint this provider loads."""
    return _model_type(model_name) in QWEN_VL_MODEL_TYPES


def is_native_vl_checkpoint(model_name: str) -> bool:
    """Whether ``model_name`` is any HF VL checkpoint this provider loads (Qwen, Gemma 4,
    Nemotron Omni)."""
    return _model_type(model_name) in NATIVE_VL_MODEL_TYPES


def _single_token_id(tokenizer: Any, token: str) -> int | None:
    """``token``'s id if the tokenizer encodes it as one token, else ``None``."""
    with contextlib.suppress(Exception):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0 and token_id != tokenizer.unk_token_id:
            return token_id
    return None


def strip_thinking(text: str) -> str:
    """The answer after the last ``</think>``, else ``text``."""
    if THINK_CLOSE in text:
        text = text.rsplit(THINK_CLOSE, 1)[1]
    return text.strip()


def _to_rgb(image: Any) -> Any:
    """RGB with transparency composited onto white, as the multimodal provider does."""
    from PIL import Image

    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


class QwenVLProvider(InferenceProvider):
    """Provider for HF Qwen3.5-family VL checkpoints, run on OLMo-core's native model.

    :param model_name: A HF hub id or local folder of a Qwen3.5 / 3.6 / 3.8 VL checkpoint.
    :param dtype: Weight dtype, ``bfloat16`` (default) or ``float32``.
    :param thinking: ``None`` (default) keeps the chat template's own default, which is
        thinking on for Qwen3.5; ``True`` / ``False`` set ``enable_thinking``.
    :param thinking_tokens: Tokens added to a task's ``max_tokens`` when thinking is on, so the
        reasoning does not use up the answer's budget. The answer itself is still cut at the
        task's ``max_tokens``, so a model that thinks briefly gets no longer an answer than
        one that does not think.
    :param max_model_len: Prompt + generation limit in tokens.
    :param batch_size: Requests decoded together. Each prompt is prefilled alone, then all of
        them decode one token per step (``Qwen3_5VL.generate_batch``); greedy outputs match
        one-at-a-time decoding up to floating-point differences between kernels.
    :param image_tokens: Gemma 4 only: visual token budget per image (70, 140, 280, 560 or
        1120; the processor default is 280). ``None`` keeps the checkpoint's default.
    :param reasoning_effort: Passed to the chat template as ``reasoning_effort`` for models
        with reasoning levels (Qwen3.8: xhigh/medium/low; Qwen4: xhigh/high/low/off). ``None``
        keeps the template's default. Rejected for models whose template has no levels.
    :param max_slices: MiniCPM-V only: high-resolution slices per image (``max_slice_nums``),
        default :data:`MINICPM_V_MAX_SLICES`.
    :param device: Torch device, default ``cuda``.
    """

    supports_images = True
    #: Model family, set in ``__init__`` (class defaults keep stubs built without it working).
    qwen4 = False
    gemma4 = False
    nemotron = False
    muse = False
    inkling2 = False
    minicpm = False
    #: Whether the generation starts inside a reasoning trace, so that one without a closing
    #: tag never reached an answer. When False a model may also answer without a trace.
    opens_think = True
    think_open_id: int | None = None

    def __init__(
        self,
        model_name: str,
        *,
        dtype: str = "bfloat16",
        thinking: bool | None = None,
        thinking_tokens: int = 8192,
        max_model_len: int | None = 32768,
        batch_size: int = 32,
        image_tokens: int | None = None,
        reasoning_effort: str | None = None,
        max_slices: int | None = None,
        device: str | None = None,
        revision: str | None = None,
        force_download: bool = False,
        **kwargs: Any,
    ) -> None:
        import torch

        del revision, force_download
        tensor_parallel_size = kwargs.pop("tensor_parallel_size", None)
        if tensor_parallel_size not in (None, 1):
            raise ValueError(
                "QwenVLProvider runs one model per GPU; use -o provider.num_instances=N instead "
                "of tensor_parallel_size"
            )
        for key in list(kwargs):
            if key in _IGNORED_KWARGS:
                kwargs.pop(key)
        if kwargs:
            raise ValueError(f"Unsupported QwenVLProvider kwargs: {', '.join(sorted(kwargs))}")
        if dtype not in ("bfloat16", "float32", "auto"):
            raise ValueError(f"QwenVLProvider dtype must be bfloat16 or float32, got {dtype!r}")

        super().__init__(model_name)
        torch_dtype = torch.float32 if dtype == "float32" else torch.bfloat16
        self.device = device or "cuda"
        model_type = _model_type(model_name)
        self.qwen4 = model_type in QWEN4_MODEL_TYPES
        self.gemma4 = model_type in GEMMA4_MODEL_TYPES
        self.nemotron = model_type in NEMOTRON_OMNI_MODEL_TYPES
        self.muse = model_type in MUSE_GLIMMER_MODEL_TYPES
        self.inkling2 = model_type in INKLING2_MODEL_TYPES
        self.minicpm = model_type in MINICPM_V_MODEL_TYPES
        if max_slices is not None and not self.minicpm:
            raise ValueError("QwenVLProvider max_slices is only supported for MiniCPM-V")
        self.max_slices = int(max_slices) if max_slices is not None else MINICPM_V_MAX_SLICES
        if self.muse:
            from olmo_core.nn.vision.muse_glimmer_vl import load_muse_glimmer_vl_from_hf

            self.model, self.processor = load_muse_glimmer_vl_from_hf(
                model_name, device=self.device, dtype=torch_dtype
            )
            if image_tokens is not None:
                # Cap on merged visual tokens per image (processor default 4096).
                self.processor.image_processor.max_image_tokens = int(image_tokens)
        elif self.inkling2:
            from olmo_core.nn.vision.inkling2_vl import load_inkling2_vl_from_hf

            self.model, self.processor = load_inkling2_vl_from_hf(
                model_name, device=self.device, dtype=torch_dtype
            )
        elif self.minicpm:
            from olmo_core.nn.vision.minicpm_v_vl import load_minicpm_v_vl_from_hf

            self.model, self.processor = load_minicpm_v_vl_from_hf(
                model_name, device=self.device, dtype=torch_dtype
            )
        elif self.nemotron:
            from olmo_core.nn.vision.nemotron_omni_vl import load_nemotron_omni_vl_from_hf

            self.model, self.processor = load_nemotron_omni_vl_from_hf(
                model_name, device=self.device, dtype=torch_dtype
            )
        elif self.gemma4:
            from olmo_core.nn.vision.gemma4_vl import load_gemma4_vl_from_hf

            self.model, self.processor = load_gemma4_vl_from_hf(
                model_name, device=self.device, dtype=torch_dtype
            )
            if image_tokens is not None:
                # Gemma 4's visual token budget (70/140/280/560/1120; processor default 280).
                # Google's model card recommends a higher budget for OCR and small text.
                self.processor.image_processor.max_soft_tokens = int(image_tokens)
        elif self.qwen4:
            from olmo_core.nn.vision.qwen4_vl import load_qwen4_vl_from_hf

            self.model, self.processor = load_qwen4_vl_from_hf(
                model_name, device=self.device, dtype=torch_dtype
            )
        else:
            from olmo_core.nn.vision.qwen3_5_vl import load_qwen3_5_vl_from_hf

            self.model, self.processor = load_qwen3_5_vl_from_hf(
                model_name, device=self.device, dtype=torch_dtype
            )
        if image_tokens is not None and not (self.gemma4 or self.muse):
            raise ValueError(
                "QwenVLProvider image_tokens is only supported for Gemma 4 and Muse Glimmer"
            )
        self.tokenizer = self.processor.tokenizer
        self.think_close_id = _single_token_id(
            self.tokenizer, GEMMA_THOUGHT_CLOSE if self.gemma4 else THINK_CLOSE
        )
        self.think_open_id = _single_token_id(
            self.tokenizer, GEMMA_THOUGHT_OPEN if self.gemma4 else THINK_OPEN
        )
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        if reasoning_effort is not None:
            template = getattr(self.processor, "chat_template", None) or getattr(
                self.tokenizer, "chat_template", None
            )
            if not self.qwen4 and "reasoning_effort" not in (template or ""):
                raise ValueError(
                    f"{model_name}'s chat template has no reasoning_effort; "
                    f"got {reasoning_effort!r}"
                )
        self.thinking_tokens = thinking_tokens
        self.max_length = max_model_len or 32768
        if batch_size < 1:
            raise ValueError(f"QwenVLProvider batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self.thinking_on = self._thinking_on()
        self.stop_token_ids = tuple(
            t
            for t in {
                self.tokenizer.eos_token_id,
                *(
                    _single_token_id(self.tokenizer, token)
                    for token in (
                        GEMMA_STOP_TOKENS
                        if self.gemma4
                        else NEMOTRON_STOP_TOKENS
                        if self.nemotron
                        else MUSE_STOP_TOKENS
                        if self.muse
                        else INKLING2_STOP_TOKENS
                        if self.inkling2
                        else MINICPM_V_STOP_TOKENS
                        if self.minicpm
                        else ("<|im_end|>",)
                    )
                ),
            }
            if isinstance(t, int) and t >= 0
        )
        self._model_lock = threading.Lock()
        logger.info(
            "Loaded %s on OLMo-core (%s LM, thinking %s, reasoning_effort %s)",
            model_name,
            type(self.model.lm).__name__,
            "on" if self.thinking_on else "off",
            self.reasoning_effort or "template default",
        )

    # ------------------------------------------------------------------ prompts

    def _template_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.thinking is not None:
            kwargs["enable_thinking"] = self.thinking
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.muse:
            kwargs["current_date"] = MUSE_CURRENT_DATE
        return kwargs

    def _thinking_on(self) -> bool:
        """Whether the rendered generation prompt leaves the model to think first."""
        if self.gemma4:
            # Gemma 4 thinks only when asked (``<|think|>`` in the system turn), and then opens
            # the trace itself.
            self.opens_think = False
            return bool(self.thinking)
        if self.muse or self.inkling2:
            # Muse Glimmer and Inkling 2 always reason (Muse: ``to=self`` message; Inkling 2:
            # even effort "none" does not fully disable it); effort only sets the length.
            return True
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            tokenize=False,
            add_generation_prompt=True,
            **self._template_kwargs(),
        )
        tail = text.rsplit("<|im_start|>assistant", 1)[-1]
        # Thinking off pre-fills an empty think block; thinking on opens one (or nothing).
        self.opens_think = THINK_OPEN in tail
        return THINK_CLOSE not in tail

    def _chat(self, request: LMRequest, images: list[Any], inline: bool) -> list[dict[str, Any]]:
        """The request's turns with its images in front of the first user turn's text.

        :param inline: Put the images themselves in the image parts (Qwen4's processor
            tokenizes the chat with them); otherwise the parts are placeholders.
        """
        parts: list[dict[str, Any]] = [
            {"type": "image", "image": image} if inline else {"type": "image"} for image in images
        ]
        chat: list[dict[str, Any]] = []
        attached = False
        for msg in chat_messages_for_request(request):
            role = msg.get("role", "user")
            content: list[dict[str, Any]] = [{"type": "text", "text": msg.get("content") or ""}]
            if role == "user" and not attached and parts:
                content = parts + content
                attached = True
            chat.append({"role": role, "content": content})
        if not attached and parts:
            chat.insert(0, {"role": "user", "content": parts})
        return chat

    def _encode(self, request: LMRequest) -> Any:
        images = [_to_rgb(image) for image in (resolve_images(request.images) or ())]
        if self.qwen4 or self.gemma4 or self.muse:
            # Qwen4's and Gemma 4's prompt ids come only from their own chat tokenization
            # (re-tokenizing the rendered string differs).
            inputs = self.processor.apply_chat_template(
                self._chat(request, images, inline=True),
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                **self._template_kwargs(),
            )
            if is_debug_requests():
                logger.info(
                    "Prompt:\n%s",
                    self.tokenizer.decode(inputs["input_ids"][0].tolist()),
                )
            return inputs.to(self.device)
        text = self.processor.apply_chat_template(
            self._chat(request, images, inline=False),
            tokenize=False,
            add_generation_prompt=True,
            **self._template_kwargs(),
        )
        if is_debug_requests():
            logger.info("Prompt:\n%s", text)
        extra: dict[str, Any] = {}
        if self.minicpm and images:
            extra["max_slice_nums"] = self.max_slices
        return self.processor(text=[text], images=images or None, return_tensors="pt", **extra).to(
            self.device
        )

    # --------------------------------------------------------------- generation

    def _budget(self, params: SamplingParams, prompt_len: int) -> int:
        room = self.max_length - prompt_len
        if params.max_tokens is None:
            return room
        wanted = params.max_tokens + (self.thinking_tokens if self.thinking_on else 0)
        return min(wanted, room)

    def _answer(self, generated: list[int]) -> tuple[str, bool]:
        """The text after the reasoning trace, and whether the model got to an answer.

        When the budget ran out inside the trace, the text is empty: what was generated is
        unfinished reasoning, not an answer.
        """
        if self.muse:
            return muse_answer(self.tokenizer.decode(generated, skip_special_tokens=False))
        if self.inkling2:
            # Keep only the ``<|content_text|>`` segments; drop thinking and role tokens.
            raw = self.tokenizer.decode(generated, skip_special_tokens=False)
            parts = [
                seg.split(INKLING2_SEGMENT_CLOSE, 1)[0] for seg in raw.split(INKLING2_TEXT_OPEN)[1:]
            ]
            return "".join(parts), bool(parts)
        close = getattr(self, "think_close_id", None)
        if (self.thinking_on or self.gemma4) and close is not None and close in generated:
            # ``</think>`` (Qwen4) and ``<channel|>`` (Gemma 4) are special tokens, so split on
            # ids before decoding. Gemma may emit an empty thought block even with thinking off.
            last = len(generated) - 1 - generated[::-1].index(close)
            return self.tokenizer.decode(generated[last + 1 :], skip_special_tokens=True), True
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if not self.thinking_on:
            return text, True
        if THINK_CLOSE in text:
            return strip_thinking(text), True
        opened = self.opens_think or THINK_OPEN in text or self.think_open_id in generated
        return ("", False) if opened else (text, True)

    def _cap_answer(self, text: str, max_tokens: int | None) -> tuple[str, bool]:
        """``text`` cut at ``max_tokens`` tokens, and whether anything was cut."""
        if max_tokens is None:
            return text, False
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text, False
        return self.tokenizer.decode(ids[:max_tokens], skip_special_tokens=True), True

    def _finalize(
        self, generated: list[int], params: SamplingParams, budget: int | None = None
    ) -> LMOutput:
        """The answer in ``generated``, with how its reasoning and generation ended.

        :param budget: The tokens the request could generate; ``None`` if not known.
        """
        text, finished = self._answer(generated)
        ran_out = (
            budget is not None
            and len(generated) >= budget
            and generated[-1] not in self.stop_token_ids
        )
        # A model may skip the trace its prompt opened: it answers and ends its turn without a
        # closing tag. What it said is then its answer; only running out leaves none.
        skipped = (
            not finished
            and budget is not None
            and not ran_out
            and not (self.muse or self.inkling2 or self.gemma4)
        )
        if skipped:
            text, finished = self.tokenizer.decode(generated, skip_special_tokens=True), True
        text = text.strip()
        cut = False
        if self.thinking_on and finished:
            text, cut = self._cap_answer(text, params.max_tokens)
        for stop in params.stop_sequences or ():
            if stop and stop in text:
                text = text.split(stop)[0]
        metadata: dict[str, Any] = {
            "num_tokens": len(generated),
            "num_tokens_all": len(generated),
            "completion_tokens": len(generated),
            "finished_thinking": finished,
        }
        if self.thinking_on:
            metadata[PROMPT_OPENS_THINK_KEY] = not skipped
            metadata[THINK_CLOSED_KEY] = finished
            metadata["skipped_thinking"] = skipped
            metadata["original_text"] = self.tokenizer.decode(generated, skip_special_tokens=False)
        if budget is not None:
            metadata["finish_reason"] = "length" if cut or ran_out else "stop"
        return LMOutput(text=text.strip(), logprobs=None, metadata=metadata)

    def _generate_chunk(self, requests: list[LMRequest], params: SamplingParams) -> list[LMOutput]:
        import torch

        dtype = next(self.model.parameters()).dtype
        outputs: list[LMOutput | None] = [None] * len(requests)
        prompts: list[Any] = []
        budgets: list[int] = []
        rows: list[int] = []
        for index, request in enumerate(requests):
            inputs = self._encode(request)
            input_ids = inputs["input_ids"]
            prompt_len = int(input_ids.shape[1])
            if prompt_len >= self.max_length:
                message = (
                    f"Qwen VL prompt length ({prompt_len}) >= max_length ({self.max_length}); "
                    "raise max_model_len"
                )
                outputs[index] = LMOutput(text="", metadata={REQUEST_ERROR_KEY: message})
                continue
            pixel_values = inputs.get("pixel_values")
            if pixel_values is not None:
                pixel_values = pixel_values.to(dtype)
            if self.gemma4 or self.nemotron or self.muse or self.inkling2:
                prompt = dict(inputs)
                if pixel_values is not None:
                    prompt["pixel_values"] = pixel_values
                prompts.append(prompt)
            else:
                # MiniCPM-V's crops are described by ``target_sizes`` (one patch grid per crop).
                grid = inputs.get("target_sizes" if self.minicpm else "image_grid_thw")
                prompts.append((input_ids, pixel_values, grid))
            budgets.append(self._budget(params, prompt_len))
            rows.append(index)
        if prompts:
            with self._model_lock, torch.inference_mode():
                generated = self.model.generate_batch(
                    prompts, max_new_tokens=budgets, eos_token_ids=self.stop_token_ids
                )
            for index, tokens, budget in zip(rows, generated, budgets, strict=True):
                outputs[index] = self._finalize(tokens, params, budget)
        return [output for output in outputs if output is not None]

    def generate(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        params = self._default_sampling_params(sampling_params)
        if params.temperature not in (None, 0, 0.0):
            raise ValueError("QwenVLProvider supports greedy decoding only (temperature 0)")
        if params.max_tokens is not None and params.max_tokens <= 0:
            raise ValueError("QwenVLProvider requires sampling max_tokens > 0 when set")
        results: list[list[LMOutput]] = []
        for start in range(0, len(requests), self.batch_size):
            chunk = requests[start : start + self.batch_size]
            # Greedy samples are identical; repeat rather than re-decode.
            results.extend(
                [output] * max(params.num_samples, 1)
                for output in self._generate_chunk(chunk, params)
            )
        return results

    def logprobs(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        raise NotImplementedError("QwenVLProvider supports generation tasks only")

    def describe_request(
        self,
        request: LMRequest,
        sampling_params: SamplingParams | None = None,
    ) -> dict[str, Any] | None:
        trace = super().describe_request(request, sampling_params)
        if trace is None:
            return None
        trace["provider"] = "QwenVLProvider"
        if request.request_type != RequestType.LOGLIKELIHOOD:
            trace["endpoint"] = "qwen3_5_vl.generate"
            trace["input_mode"] = "input_ids+images"
        return trace

    async def agenerate(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        return await asyncio.to_thread(self.generate, requests, sampling_params)

    async def alogprobs(
        self,
        requests: list[LMRequest],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[LMOutput]]:
        return await asyncio.to_thread(self.logprobs, requests, sampling_params)

    def get_tokenizer(self) -> Any:
        return self.tokenizer

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.debug("Failed to clear CUDA cache", exc_info=True)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
