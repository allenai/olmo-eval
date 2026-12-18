"""Multimodal (vision-language) OLMo-core inference provider.

Split by responsibility: :mod:`checkpoint` (detect/config/weights),
:mod:`preprocessing` (tokenizer and crop hints), :mod:`cache` (KV-cached
decoding), and :mod:`provider` (the provider itself); :mod:`qwen_vl` runs HF Qwen3.5-family VL
checkpoints on OLMo-core's native Qwen VL model.
"""

from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import \
    is_multimodal_checkpoint
from olmo_eval.inference.providers.olmo_core_vlm.provider import \
    OlmoCoreVLMProvider
from olmo_eval.inference.providers.olmo_core_vlm.qwen_vl import (
    QwenVLProvider, is_native_vl_checkpoint, is_qwen_vl_checkpoint)

__all__ = [
    "OlmoCoreVLMProvider",
    "QwenVLProvider",
    "is_multimodal_checkpoint",
    "is_native_vl_checkpoint",
    "is_qwen_vl_checkpoint",
]
