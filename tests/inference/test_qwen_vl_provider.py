"""QwenVLProvider request batching, with a fake model (no GPU or checkpoint)."""

from __future__ import annotations

import threading
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from olmo_eval.common.types import LMRequest, RequestType, SamplingParams  # noqa: E402
from olmo_eval.inference.errors import REQUEST_ERROR_KEY  # noqa: E402
from olmo_eval.inference.providers.olmo_core_vlm.qwen_vl import QwenVLProvider  # noqa: E402


class _FakeTokenizer:
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(chr(ord("a") + i) for i in ids)


class _FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.calls: list[tuple[list[int], list[int]]] = []

    def generate_batch(self, prompts, *, max_new_tokens, eos_token_ids):
        del eos_token_ids
        lens = [int(ids.shape[1]) for ids, _, _ in prompts]
        self.calls.append((lens, list(max_new_tokens)))
        # Echo each prompt's length so outputs can be matched to requests.
        return [[n % 26] for n in lens]


def _provider(batch_size: int, max_length: int = 100) -> tuple[QwenVLProvider, _FakeModel]:
    provider = object.__new__(QwenVLProvider)
    model = _FakeModel()
    provider.model = model
    provider.tokenizer = _FakeTokenizer()
    provider.thinking = None
    provider.thinking_on = False
    provider.thinking_tokens = 0
    provider.max_length = max_length
    provider.batch_size = batch_size
    provider.stop_token_ids = (0,)
    provider._model_lock = threading.Lock()

    def encode(request: LMRequest) -> dict[str, Any]:
        return {"input_ids": torch.zeros(1, len(request.prompt), dtype=torch.long)}

    provider._encode = encode  # type: ignore[method-assign]
    return provider, model


def test_generate_batches_requests_in_order():
    provider, model = _provider(batch_size=2)
    # Prompt lengths 3, 5, 200 (over max_length), 7, 9.
    prompts = ["x" * n for n in (3, 5, 200, 7, 9)]
    requests = [LMRequest(request_type=RequestType.COMPLETION, prompt=p) for p in prompts]
    out = provider.generate(requests, SamplingParams(max_tokens=10, num_samples=2))

    assert [len(o) for o in out] == [2] * 5
    assert [o[0].text for o in out] == ["d", "f", "", "h", "j"]
    assert REQUEST_ERROR_KEY in out[2][0].metadata
    # Chunks of two requests; the over-long prompt is skipped inside its chunk.
    assert model.calls == [([3, 5], [10, 10]), ([7], [10]), ([9], [10])]


def test_generate_rejects_sampling():
    provider, _ = _provider(batch_size=4)
    request = LMRequest(request_type=RequestType.COMPLETION, prompt="x")
    with pytest.raises(ValueError, match="greedy"):
        provider.generate([request], SamplingParams(temperature=0.7))


def test_finalize_strips_thinking_by_token_id():
    # A tokenizer whose "</think>" (id 25) decodes to nothing, like a special token.
    provider, _ = _provider(batch_size=1)
    provider.thinking_on = True
    provider.think_close_id = 25
    params = SamplingParams(max_tokens=10)
    out = provider._finalize([1, 2, 25, 3, 4], params)
    assert out.text == "de"
    assert out.metadata["finished_thinking"]
    unfinished = provider._finalize([1, 2], params)
    assert not unfinished.metadata["finished_thinking"]
