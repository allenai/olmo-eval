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

Mistral Small 4 (``model_type`` ``mistral3`` with a ``mistral4`` text model,
``mistralai/Mistral-Small-4-119B-2603``) runs on
:class:`~olmo_core.nn.vision.mistral_small4_vl.MistralSmall4VL` (FP8 weights dequantized to bf16
at load, ~238 GB: one B300 per replica; needs ``transformers >= 5.3`` for its processor,
parity-tested on 5.27.1). Its template's only reasoning levels are ``reasoning_effort``
``none`` (default) / ``high``; ``thinking=True`` / ``False`` map to ``high`` / ``none``. With
``high`` it reasons in ``[THINK] ... [/THINK]`` (special tokens, stripped from the answer) when it
chooses to: nothing is prefilled, and a short question is often answered with no ``[THINK]`` at
all. It stops on ``</s>``.

Every output's metadata has ``finished_thinking`` and ``completion_tokens`` (all generated tokens,
reasoning included). ``finished_thinking`` is ``False`` only when a reasoning block was open
(prefilled by the template or opened by the model) and the budget ran out before it closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from olmo_eval.common.debug import is_debug_requests
from olmo_eval.common.images import resolve_images
from olmo_eval.common.types import LMOutput, LMRequest, RequestType, SamplingParams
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

#: Mistral Small 4 checkpoints (OLMo-core ``mistral_small4_vl``; Mistral3 wrapper, mistral4 LM).
MISTRAL_SMALL4_MODEL_TYPES = ("mistral3",)
#: Mistral's reasoning block closes with this special token.
MISTRAL_THINK_CLOSE = "[/THINK]"

#: Every ``model_type`` this provider loads.
NATIVE_VL_MODEL_TYPES = (
    QWEN_VL_MODEL_TYPES
    + GEMMA4_MODEL_TYPES
    + NEMOTRON_OMNI_MODEL_TYPES
    + MUSE_GLIMMER_MODEL_TYPES
    + INKLING2_MODEL_TYPES
    + MINICPM_V_MODEL_TYPES
    + MISTRAL_SMALL4_MODEL_TYPES
)

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
#: Gemma 4 opens its thought channel with this token (followed by ``thought``).
GEMMA_THOUGHT_OPEN = "<|channel>"
#: Mistral opens its reasoning block with this special token (never prefilled).
MISTRAL_THINK_OPEN = "[THINK]"
#: Gemma 4 closes its thought channel with this token, and ends a turn with ``<turn|>``.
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


#: Private marker on an answer that used up a reasoning tier below the full budget.
_TRUNCATED_KEY = "_truncated_at_tier"


class QwenVLProvider(InferenceProvider):
    """Provider for HF Qwen3.5-family VL checkpoints, run on OLMo-core's native model.

    :param model_name: A HF hub id or local folder of a Qwen3.5 / 3.6 / 3.8 VL checkpoint.
    :param dtype: Weight dtype, ``bfloat16`` (default) or ``float32``.
    :param thinking: ``None`` (default) keeps the chat template's own default, which is
        thinking on for Qwen3.5; ``True`` / ``False`` set ``enable_thinking``.
    :param thinking_tokens: Tokens added to a task's ``max_tokens`` when thinking is on, so the
        reasoning does not use up the answer's budget.
    :param thinking_tiers: Reasoning budgets tried before ``thinking_tokens``. A call first decodes
        every request with the smallest budget; only the requests that used it up are decoded
        again (from the start, so the greedy output is the one a single pass gives) with the
        next one, and so on up to ``thinking_tokens``. A batch runs until its longest answer
        ends, so this keeps the few long reasoners from holding up every batch. Empty: one pass.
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
    mistral = False
    #: Reasoning delimiters as token ids (``None``: not single tokens) and whether the generation
    #: prompt already opens the reasoning block.
    think_open_id: int | None = None
    think_close_id: int | None = None
    think_prefilled = False

    def __init__(
        self,
        model_name: str,
        *,
        dtype: str = "bfloat16",
        thinking: bool | None = None,
        thinking_tokens: int = 8192,
        thinking_tiers: Sequence[int] = (1024, 4096, 16384),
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
        self.mistral = model_type in MISTRAL_SMALL4_MODEL_TYPES
        if self.mistral:
            # Mistral's template has no enable_thinking; its levels are none / high.
            if reasoning_effort is None and thinking is not None:
                reasoning_effort = "high" if thinking else "none"
            thinking = None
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
        elif self.mistral:
            from olmo_core.nn.vision.mistral_small4_vl import load_mistral_small4_vl_from_hf

            self.model, self.processor = load_mistral_small4_vl_from_hf(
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
        think_open, think_close = (
            (GEMMA_THOUGHT_OPEN, GEMMA_THOUGHT_CLOSE)
            if self.gemma4
            else (MISTRAL_THINK_OPEN, MISTRAL_THINK_CLOSE)
            if self.mistral
            else (THINK_OPEN, THINK_CLOSE)
        )
        self.think_open_id = _single_token_id(self.tokenizer, think_open)
        self.think_close_id = _single_token_id(self.tokenizer, think_close)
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
        self.thinking_tiers = tuple(sorted(int(t) for t in thinking_tiers))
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
            # Gemma 4 thinks only when asked (``<|think|>`` in the system turn).
            return bool(self.thinking)
        if self.muse or self.inkling2:
            # Muse Glimmer and Inkling 2 always reason (Muse: ``to=self`` message; Inkling 2:
            # even effort "none" does not fully disable it); effort only sets the length.
            return True
        if self.mistral:
            return self.reasoning_effort == "high"
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            tokenize=False,
            add_generation_prompt=True,
            **self._template_kwargs(),
        )
        tail = text.rsplit("<|im_start|>assistant", 1)[-1]
        # Thinking off pre-fills an empty think block; thinking on opens one (or nothing).
        self.think_prefilled = THINK_OPEN in tail and THINK_CLOSE not in tail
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
        if self.qwen4 or self.gemma4 or self.muse or self.mistral:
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
        if self.nemotron:
            return self._encode_nemotron(text, images)
        extra: dict[str, Any] = {}
        if self.minicpm and images:
            extra["max_slice_nums"] = self.max_slices
        return self.processor(text=[text], images=images or None, return_tensors="pt", **extra).to(
            self.device
        )

    def _encode_nemotron(self, text: str, images: list[Any]) -> dict[str, Any]:
        """Nemotron Omni's prompt ids and images, without stacking the images.

        Its processor resizes each image to its own resolution and returns ``pixel_values`` as one
        ``(N, 3, H, W)`` tensor only when every image has the same size, else as a list of
        ``(3, H, W)`` tensors, which ``return_tensors="pt"`` then fails to stack (any request with
        two images of different sizes). Both forms are what ``NemotronOmniVL`` takes, so the
        processor is called without tensor conversion and only the ids are made a tensor.
        """
        import torch

        features = self.processor(text=[text], images=images or None)
        prompt: dict[str, Any] = {
            "input_ids": torch.as_tensor(features["input_ids"], dtype=torch.long).to(self.device)
        }
        pixel_values = features.get("pixel_values") if images else None
        if isinstance(pixel_values, torch.Tensor):
            prompt["pixel_values"] = pixel_values.to(self.device)
        elif pixel_values is not None:
            prompt["pixel_values"] = [torch.as_tensor(t).to(self.device) for t in pixel_values]
        return prompt

    # --------------------------------------------------------------- generation

    def _budget(
        self, params: SamplingParams, prompt_len: int, thinking_tokens: int | None = None
    ) -> int:
        room = self.max_length - prompt_len
        if params.max_tokens is None:
            return room
        if thinking_tokens is None:
            thinking_tokens = self.thinking_tokens
        wanted = params.max_tokens + (thinking_tokens if self.thinking_on else 0)
        return min(wanted, room)

    def _tiers(self, params: SamplingParams) -> list[int]:
        """Reasoning budgets to try in order; the last is the full ``thinking_tokens``."""
        if not self.thinking_on or params.max_tokens is None:
            return [self.thinking_tokens]
        tiers = getattr(self, "thinking_tiers", ())
        return [t for t in tiers if 0 < t < self.thinking_tokens] + [self.thinking_tokens]

    @staticmethod
    def _metadata(generated: list[int], finished_thinking: bool) -> dict[str, Any]:
        return {
            "num_tokens": len(generated),
            "num_tokens_all": len(generated),
            # Reasoning included; written to the predictions file with ``finished_thinking``.
            "completion_tokens": len(generated),
            "finished_thinking": finished_thinking,
        }

    @staticmethod
    def _apply_stops(text: str, params: SamplingParams) -> str:
        for stop in params.stop_sequences or ():
            if stop and stop in text:
                text = text.split(stop)[0]
        return text.strip()

    def _finalize_inkling2(self, generated: list[int], params: SamplingParams) -> LMOutput:
        """Keep only the ``<|content_text|>`` segments; drop thinking and role tokens."""
        raw = self.tokenizer.decode(generated, skip_special_tokens=False)
        parts = [
            seg.split(INKLING2_SEGMENT_CLOSE, 1)[0] for seg in raw.split(INKLING2_TEXT_OPEN)[1:]
        ]
        return LMOutput(
            text=self._apply_stops("".join(parts), params),
            logprobs=None,
            metadata=self._metadata(generated, bool(parts)),
        )

    def _thinking_started(self, generated: list[int]) -> bool:
        """Whether a reasoning block is open: prefilled by the template or opened by the model.

        Gemma 4 and Mistral open the block themselves and may answer without one. When the open
        delimiter is not a single token, a thinking-on model is assumed to have reasoned.
        """
        if self.think_prefilled:
            return True
        if self.think_open_id is None:
            return True
        return self.think_open_id in generated

    def _finalize(self, generated: list[int], params: SamplingParams) -> LMOutput:
        if getattr(self, "muse", False):
            text, finished = muse_answer(
                self.tokenizer.decode(generated, skip_special_tokens=False)
            )
            return LMOutput(
                text=self._apply_stops(text, params),
                logprobs=None,
                metadata=self._metadata(generated, finished),
            )
        if self.inkling2:
            return self._finalize_inkling2(generated, params)
        close = self.think_close_id
        thought = self.thinking_on or self.gemma4
        finished = True
        if thought and close is not None and close in generated:
            # ``</think>`` (Qwen4) and ``<channel|>`` (Gemma 4) are special tokens, so split on
            # ids before decoding. Gemma may emit an empty thought block even with thinking off.
            last = len(generated) - 1 - generated[::-1].index(close)
            text = self.tokenizer.decode(generated[last + 1 :], skip_special_tokens=True)
        else:
            raw = self.tokenizer.decode(generated, skip_special_tokens=True)
            if not self.thinking_on:
                text = raw
            elif THINK_CLOSE in raw:
                text = strip_thinking(raw)
            elif self._thinking_started(generated):
                # The budget ran out while reasoning. Mistral's reasoning is dropped here; the
                # other families keep the text they always returned (the baseline image-QA
                # tasks blank it from ``finished_thinking``; see ``VisionTask``).
                finished = False
                text = "" if self.mistral else raw
            else:
                # Thinking was allowed but the model answered directly (Mistral on a short
                # question emits no ``[THINK]``): the whole generation is the answer.
                text = raw
        return LMOutput(
            text=self._apply_stops(text, params),
            logprobs=None,
            metadata=self._metadata(generated, finished),
        )

    def _generate_chunk(
        self,
        requests: list[LMRequest],
        params: SamplingParams,
        thinking_tokens: int | None = None,
    ) -> list[LMOutput]:
        """Decode one batch. With ``thinking_tokens`` below the full budget, an answer that used
        up its budget is marked ``_TRUNCATED_KEY`` so the caller can decode it again with more."""
        import torch

        dtype = next(self.model.parameters()).dtype
        outputs: list[LMOutput | None] = [None] * len(requests)
        prompts: list[Any] = []
        budgets: list[int] = []
        fulls: list[int] = []
        rows: list[int] = []
        for index, request in enumerate(requests):
            try:
                inputs = self._encode(request)
            except Exception as error:
                # One request the processor rejects must not fail the rest of the batch.
                logger.exception("QwenVLProvider could not encode a request")
                message = f"{type(error).__name__}: {error}"
                outputs[index] = LMOutput(text="", metadata={REQUEST_ERROR_KEY: message})
                continue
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
            if isinstance(pixel_values, (list, tuple)):
                # Nemotron Omni: images of different sizes stay a list.
                pixel_values = [t.to(dtype) for t in pixel_values]
            elif pixel_values is not None:
                pixel_values = pixel_values.to(dtype)
            if self.gemma4 or self.nemotron or self.muse or self.inkling2 or self.mistral:
                prompt = dict(inputs)
                if pixel_values is not None:
                    prompt["pixel_values"] = pixel_values
                prompts.append(prompt)
            else:
                # MiniCPM-V's crops are described by ``target_sizes`` (one patch grid per crop).
                grid = inputs.get("target_sizes" if self.minicpm else "image_grid_thw")
                prompts.append((input_ids, pixel_values, grid))
            budget = self._budget(params, prompt_len, thinking_tokens)
            budgets.append(budget)
            fulls.append(self._budget(params, prompt_len))
            rows.append(index)
        if prompts:
            try:
                with self._model_lock, torch.inference_mode():
                    generated = self.model.generate_batch(
                        prompts, max_new_tokens=budgets, eos_token_ids=self.stop_token_ids
                    )
            except Exception:
                if len(prompts) == 1:
                    raise
                # One oversized request (e.g. a many-image prompt that runs out of memory or
                # exceeds a kernel's launch limits) must not fail the whole batch: decode the
                # batch's requests one at a time so only the bad ones fail.
                logger.exception(
                    "QwenVLProvider batch of %d failed; retrying one request at a time",
                    len(prompts),
                )
                torch.cuda.empty_cache()
                generated = []
                for prompt, budget in zip(prompts, budgets, strict=True):
                    try:
                        with self._model_lock, torch.inference_mode():
                            generated.extend(
                                self.model.generate_batch(
                                    [prompt],
                                    max_new_tokens=[budget],
                                    eos_token_ids=self.stop_token_ids,
                                )
                            )
                    except Exception as error:
                        logger.exception("QwenVLProvider request failed on its own")
                        torch.cuda.empty_cache()
                        generated.append(error)
            for index, tokens, budget, full in zip(rows, generated, budgets, fulls, strict=True):
                if isinstance(tokens, Exception):
                    message = f"{type(tokens).__name__}: {tokens}"
                    outputs[index] = LMOutput(text="", metadata={REQUEST_ERROR_KEY: message})
                elif budget < full and len(tokens) >= budget:
                    outputs[index] = LMOutput(text="", metadata={_TRUNCATED_KEY: True})
                else:
                    outputs[index] = self._finalize(tokens, params)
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
        outputs: list[LMOutput | None] = [None] * len(requests)
        pending = list(range(len(requests)))
        tiers = self._tiers(params)
        for tier, thinking_tokens in enumerate(tiers):
            unfinished: list[int] = []
            for start in range(0, len(pending), self.batch_size):
                rows = pending[start : start + self.batch_size]
                chunk = self._generate_chunk([requests[i] for i in rows], params, thinking_tokens)
                for row, output in zip(rows, chunk, strict=True):
                    if (output.metadata or {}).get(_TRUNCATED_KEY):
                        unfinished.append(row)
                    else:
                        outputs[row] = output
            if unfinished and tier + 1 < len(tiers):
                logger.info(
                    "QwenVLProvider: %d of %d answers used up %d reasoning tokens; "
                    "decoding them again with %d",
                    len(unfinished),
                    len(pending),
                    thinking_tokens,
                    tiers[tier + 1],
                )
            pending = unfinished
        assert not pending and all(output is not None for output in outputs)
        # Greedy samples are identical; repeat rather than re-decode.
        return [[output] * max(params.num_samples, 1) for output in outputs]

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
