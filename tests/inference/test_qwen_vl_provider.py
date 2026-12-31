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
    assert out.metadata["completion_tokens"] == 5
    unfinished = provider._finalize([1, 2], params)
    assert not unfinished.metadata["finished_thinking"]


def test_finalize_tells_unfinished_thinking_from_a_direct_answer():
    params = SamplingParams(max_tokens=10)
    # The template prefilled "<think>": no close means the budget ran out mid-thought.
    provider, _ = _provider(batch_size=1)
    provider.thinking_on = True
    provider.think_open_id, provider.think_close_id = 24, 25
    provider.think_prefilled = True
    assert not provider._finalize([1, 2], params).metadata["finished_thinking"]
    # Nothing prefilled (Gemma 4, Mistral): the model opens the block itself, or just answers.
    provider.think_prefilled = False
    direct = provider._finalize([1, 2], params)
    assert direct.text == "bc" and direct.metadata["finished_thinking"]
    opened = provider._finalize([24, 1, 2], params)
    assert not opened.metadata["finished_thinking"]
    closed = provider._finalize([24, 1, 25, 2], params)
    assert closed.text == "c" and closed.metadata["finished_thinking"]
    # Thinking off never reports an unfinished thought.
    provider.thinking_on = False
    assert provider._finalize([24, 1, 2], params).metadata["finished_thinking"]


def test_a_request_that_fails_to_encode_does_not_fail_its_batch():
    provider, model = _provider(batch_size=4)
    encode = provider._encode

    def flaky(request: LMRequest) -> dict[str, Any]:
        if request.prompt == "bad":
            raise ValueError("stack expects each tensor to be equal size")
        return encode(request)

    provider._encode = flaky  # type: ignore[method-assign]
    requests = [
        LMRequest(request_type=RequestType.COMPLETION, prompt=p) for p in ("xxx", "bad", "xxxxx")
    ]
    out = provider.generate(requests, SamplingParams(max_tokens=10))
    assert [o[0].text for o in out] == ["d", "", "f"]
    assert "equal size" in out[1][0].metadata[REQUEST_ERROR_KEY]
    assert REQUEST_ERROR_KEY not in out[0][0].metadata
    assert model.calls == [([3, 5], [10, 10])]


def test_a_request_that_fails_to_decode_does_not_fail_its_batch():
    provider, model = _provider(batch_size=4)
    decode = model.generate_batch

    def fragile(prompts, *, max_new_tokens, eos_token_ids):
        # A 7-token prompt breaks any batch it is in, like a kernel launch-limit error.
        if any(int(ids.shape[1]) == 7 for ids, _, _ in prompts):
            model.calls.append(([int(ids.shape[1]) for ids, _, _ in prompts], ["failed"]))
            raise RuntimeError("CUDA error: invalid configuration argument")
        return decode(prompts, max_new_tokens=max_new_tokens, eos_token_ids=eos_token_ids)

    model.generate_batch = fragile  # type: ignore[method-assign]
    requests = [LMRequest(request_type=RequestType.COMPLETION, prompt="x" * n) for n in (3, 7, 5)]
    out = provider.generate(requests, SamplingParams(max_tokens=10))
    assert [o[0].text for o in out] == ["d", "", "f"]
    assert "invalid configuration" in out[1][0].metadata[REQUEST_ERROR_KEY]
    assert REQUEST_ERROR_KEY not in out[0][0].metadata
    # The batch fails, then each request is decoded alone.
    assert model.calls == [
        ([3, 7, 5], ["failed"]),
        ([3], [10]),
        ([7], ["failed"]),
        ([5], [10]),
    ]


def test_thinking_tiers_redecode_only_the_answers_that_used_up_a_tier():
    provider, model = _provider(batch_size=2, max_length=1000)
    provider.thinking_on = True
    provider.thinking_tokens = 100
    provider.thinking_tiers = (2, 10)
    provider.think_close_id = None
    provider.think_open_id = None
    provider.think_prefilled = False

    def decode(prompts, *, max_new_tokens, eos_token_ids):
        del eos_token_ids
        lens = [int(ids.shape[1]) for ids, _, _ in prompts]
        model.calls.append((lens, list(max_new_tokens)))
        # A prompt of n tokens "wants" n output tokens (token 1), cut at its budget.
        return [[1] * min(n, budget) for n, budget in zip(lens, max_new_tokens, strict=True)]

    model.generate_batch = decode  # type: ignore[method-assign]
    # max_tokens 1: tier budgets are 3, 11 and 101 tokens.
    wants = (2, 50, 1, 7, 200)
    requests = [LMRequest(request_type=RequestType.COMPLETION, prompt="x" * n) for n in wants]
    out = provider.generate(requests, SamplingParams(max_tokens=1))
    # Each answer is what one pass with the full budget gives.
    assert [o[0].metadata["completion_tokens"] for o in out] == [2, 50, 1, 7, 101]
    assert all("_truncated_at_tier" not in o[0].metadata for o in out)
    assert model.calls == [
        ([2, 50], [3, 3]),
        ([1, 7], [3, 3]),
        ([200], [3]),
        ([50, 7], [11, 11]),
        ([200], [11]),
        ([50, 200], [101, 101]),
    ]
    # No tiers, or thinking off: one pass.
    model.calls.clear()
    provider.thinking_tiers = ()
    provider.generate(requests[:2], SamplingParams(max_tokens=1))
    assert model.calls == [([2, 50], [101, 101])]


def _patch_gemma_loader(monkeypatch):
    import sys
    import types

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    class _ImageProcessor:
        max_soft_tokens = 280

    class _Tokenizer:
        eos_token_id = 1

        def convert_tokens_to_ids(self, token):
            return {"<|channel>": 100, "<channel|>": 101, "<turn|>": 106, "<|tool_response>": 50}[
                token
            ]

        def encode(self, text, add_special_tokens=False):
            return [self.convert_tokens_to_ids(text)]

        def decode(self, ids):
            return ""

    processor = types.SimpleNamespace(image_processor=_ImageProcessor(), tokenizer=_Tokenizer())
    module = types.ModuleType("olmo_core.nn.vision.gemma4_vl")
    module.load_gemma4_vl_from_hf = lambda name, device, dtype: (
        types.SimpleNamespace(lm=object()),
        processor,
    )
    monkeypatch.setitem(sys.modules, "olmo_core.nn.vision.gemma4_vl", module)
    monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "gemma4")
    monkeypatch.setattr(qwen_vl, "_single_token_id", lambda tok, t: tok.convert_tokens_to_ids(t))
    return processor


@pytest.mark.parametrize("image_tokens, expected", [(None, 280), (1120, 1120)])
def test_gemma_image_tokens_sets_the_visual_token_budget(monkeypatch, image_tokens, expected):
    processor = _patch_gemma_loader(monkeypatch)
    provider = QwenVLProvider("google/gemma-4-26B-A4B-it", device="cpu", image_tokens=image_tokens)
    assert provider.gemma4
    assert processor.image_processor.max_soft_tokens == expected


def test_nemotron_omni_loads_with_its_stop_tokens_and_default_reasoning(monkeypatch):
    import sys
    import types

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    ids = {"<|im_end|>": 11, "</s>": 2, "</think>": 13}

    class _Tokenizer:
        eos_token_id = 11
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            return ids.get(token, 0)

    class _Processor:
        tokenizer = _Tokenizer()

        def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
            # The shipped template: reasoning on unless enable_thinking=False.
            think = "<think></think>" if kwargs.get("enable_thinking") is False else "<think>\n"
            return "<|im_start|>assistant\n" + think

    module = types.ModuleType("olmo_core.nn.vision.nemotron_omni_vl")
    module.load_nemotron_omni_vl_from_hf = lambda name, device, dtype: (
        types.SimpleNamespace(lm=object()),
        _Processor(),
    )
    monkeypatch.setitem(sys.modules, "olmo_core.nn.vision.nemotron_omni_vl", module)
    monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "NemotronH_Nano_Omni_Reasoning_V3")

    name = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
    provider = QwenVLProvider(name, device="cpu")
    assert provider.nemotron and not provider.gemma4 and not provider.qwen4
    assert set(provider.stop_token_ids) == {11, 2}
    assert provider.thinking_on and provider.think_prefilled
    off = QwenVLProvider(name, device="cpu", thinking=False)
    assert not off.thinking_on and not off.think_prefilled


class _NemotronLikeProcessor:
    """Nemotron Omni's processor contract: per-image resolution, stacked only when equal."""

    def __call__(self, text, images=None, return_tensors=None, **kwargs):
        del kwargs
        features: dict[str, Any] = {"input_ids": [[7] * (3 + 2 * len(images or []))]}
        if images:
            tensors = [torch.full((3, h, w), float(i)) for i, (h, w) in enumerate(images)]
            same = all(t.shape == tensors[0].shape for t in tensors)
            if return_tensors == "pt" and not same:
                raise ValueError(
                    "Unable to convert output 'pixel_values' (type: list) to tensor: stack "
                    "expects each tensor to be equal size"
                )
            features["pixel_values"] = torch.stack(tensors) if same else tensors
            features["num_tokens"] = [h * w for h, w in images]
        if return_tensors == "pt":
            features["input_ids"] = torch.tensor(features["input_ids"])
        return features

    def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
        del tokenize, add_generation_prompt, kwargs
        return "<image>" * sum(part["type"] == "image" for part in chat[0]["content"])


def test_nemotron_omni_encodes_images_of_different_sizes(monkeypatch):
    """Two images of different sizes (MuirBench, MMIU, BLINK, MMMU) come back as a list that
    ``return_tensors="pt"`` cannot stack; the provider passes the list on to the model."""
    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    monkeypatch.setattr(qwen_vl, "resolve_images", lambda images: images)
    monkeypatch.setattr(qwen_vl, "_to_rgb", lambda image: image)
    seen: list[Any] = []

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

        def generate_batch(self, prompts, *, max_new_tokens, eos_token_ids):
            del max_new_tokens, eos_token_ids
            seen.extend(prompts)
            return [[1] for _ in prompts]

    provider, _ = _provider(batch_size=4)
    del provider._encode  # the real one
    provider.nemotron = True
    provider.reasoning_effort = None
    provider.device = "cpu"
    provider.model = _Model()
    provider.processor = _NemotronLikeProcessor()

    def request(*sizes: tuple[int, int]) -> LMRequest:
        return LMRequest(
            request_type=RequestType.COMPLETION,
            prompt="hi",
            images=list(sizes),  # type: ignore[arg-type]
        )

    requests = [request((4, 6), (2, 8)), request((4, 6)), request((4, 6), (4, 6)), request()]
    out = provider.generate(requests, SamplingParams(max_tokens=8, temperature=0))
    assert [o[0].text for o in out] == ["b"] * 4
    assert all(REQUEST_ERROR_KEY not in o[0].metadata for o in out)
    mixed, single, same, text_only = seen
    assert [tuple(t.shape) for t in mixed["pixel_values"]] == [(3, 4, 6), (3, 2, 8)]
    assert all(t.dtype == torch.bfloat16 for t in mixed["pixel_values"])
    assert tuple(mixed["input_ids"].shape) == (1, 7) and mixed["input_ids"].dtype == torch.long
    assert tuple(single["pixel_values"].shape) == (1, 3, 4, 6)
    assert tuple(same["pixel_values"].shape) == (2, 3, 4, 6)
    assert "pixel_values" not in text_only


def test_nemotron_omni_real_processor_keeps_mixed_sizes_unstacked():
    """With the checkpoint's own (remote-code) processor, when it is in the local HF cache."""
    transformers = pytest.importorskip("transformers")
    Image = pytest.importorskip("PIL.Image")
    name = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
    try:
        processor = transformers.AutoProcessor.from_pretrained(
            name, trust_remote_code=True, local_files_only=True
        )
    except Exception:
        pytest.skip(f"{name}'s processor is not in the local HF cache")
    provider, _ = _provider(batch_size=1)
    provider.nemotron = True
    provider.device = "cpu"
    provider.processor = processor
    images = [Image.new("RGB", (640, 480)), Image.new("RGB", (900, 300))]
    chat = [{"role": "user", "content": [{"type": "image"}] * 2 + [{"type": "text", "text": "?"}]}]
    text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    with pytest.raises(ValueError, match="equal size"):
        processor(text=[text], images=images, return_tensors="pt")
    prompt = provider._encode_nemotron(text, images)
    shapes = [tuple(t.shape) for t in prompt["pixel_values"]]
    assert len(shapes) == 2 and shapes[0] != shapes[1]
    image_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    patch = 16 * 2  # 16-px patches, 2x2 pixel shuffle
    assert int((prompt["input_ids"] == image_id).sum()) == sum(
        (h // patch) * (w // patch) for _, h, w in shapes
    )
    # One image: the same ids and pixels as the stacked return_tensors="pt" path.
    one = text.replace("<image>", "", 1)
    reference = processor(text=[one], images=images[:1], return_tensors="pt")
    single = provider._encode_nemotron(one, images[:1])
    assert torch.equal(single["input_ids"], reference["input_ids"])
    assert torch.equal(single["pixel_values"], reference["pixel_values"])


def test_model_type_reads_hub_config_without_remote_code(monkeypatch, tmp_path):
    import huggingface_hub

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    config = tmp_path / "config.json"
    config.write_text('{"model_type": "NemotronH_Nano_Omni_Reasoning_V3"}')
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: str(config))
    assert qwen_vl._model_type("nvidia/x") == "NemotronH_Nano_Omni_Reasoning_V3"
    assert qwen_vl.is_native_vl_checkpoint("nvidia/x")


def _patch_qwen3_5_loader(monkeypatch, template: str):
    import sys
    import types

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    seen: list[dict] = []

    class _Tokenizer:
        eos_token_id = 11
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            return {"<|im_end|>": 11, "</think>": 13}.get(token, 0)

    class _Processor:
        tokenizer = _Tokenizer()
        chat_template = template

        def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
            seen.append(kwargs)
            return "<|im_start|>assistant\n<think>\n"

    module = types.ModuleType("olmo_core.nn.vision.qwen3_5_vl")
    module.load_qwen3_5_vl_from_hf = lambda name, device, dtype: (
        types.SimpleNamespace(lm=object()),
        _Processor(),
    )
    monkeypatch.setitem(sys.modules, "olmo_core.nn.vision.qwen3_5_vl", module)
    monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "qwen3_5")
    return seen


def test_reasoning_effort_reaches_the_chat_template(monkeypatch):
    seen = _patch_qwen3_5_loader(monkeypatch, "{% if reasoning_effort == 'xhigh' %}{% endif %}")
    provider = QwenVLProvider("Qwen/Qwen3.8-27B", device="cpu", reasoning_effort="xhigh")
    assert provider._template_kwargs() == {"reasoning_effort": "xhigh"}
    assert seen[-1] == {"reasoning_effort": "xhigh"}
    assert QwenVLProvider("Qwen/Qwen3.8-27B", device="cpu")._template_kwargs() == {}


def test_reasoning_effort_is_rejected_without_template_levels(monkeypatch):
    _patch_qwen3_5_loader(monkeypatch, "{% if enable_thinking %}{% endif %}")
    with pytest.raises(ValueError, match="no reasoning_effort"):
        QwenVLProvider("Qwen/Qwen3.5-9B", device="cpu", reasoning_effort="xhigh")


def test_muse_glimmer_loads_with_its_stop_tokens_and_keeps_the_user_answer(monkeypatch):
    import sys
    import types

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    ids = {"<|eot|>": 200008, "<|end_of_text|>": 200001, "</think>": 0}
    text = (
        " to=self<|message|>Two shapes: a red circle and a blue square.<|eom|>"
        "<|start|>assistant to=user<|message|>There are 2 shapes.<|eot|>"
    )

    class _Tokenizer:
        eos_token_id = 200001
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            return ids.get(token, 0)

        def decode(self, generated, skip_special_tokens=True):
            assert not skip_special_tokens
            return text if generated else " to=self<|message|>still thinking"

    class _ImageProcessor:
        max_image_tokens = 4096

    processor = types.SimpleNamespace(
        tokenizer=_Tokenizer(), image_processor=_ImageProcessor(), chat_template="reasoning_effort"
    )
    module = types.ModuleType("olmo_core.nn.vision.muse_glimmer_vl")
    module.load_muse_glimmer_vl_from_hf = lambda name, device, dtype: (
        types.SimpleNamespace(lm=object()),
        processor,
    )
    monkeypatch.setitem(sys.modules, "olmo_core.nn.vision.muse_glimmer_vl", module)
    monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "muse_glimmer")

    provider = QwenVLProvider(
        "meta-models/Muse-Glimmer-1.5-30B",
        device="cpu",
        reasoning_effort="xhigh",
        image_tokens=1024,
    )
    assert provider.muse and not provider.gemma4 and not provider.nemotron
    assert set(provider.stop_token_ids) == {200001, 200008}
    assert provider.thinking_on
    assert processor.image_processor.max_image_tokens == 1024
    assert provider._template_kwargs() == {
        "reasoning_effort": "xhigh",
        "current_date": qwen_vl.MUSE_CURRENT_DATE,
    }
    out = provider._finalize([1, 2, 3], SamplingParams(max_tokens=16))
    assert out.text == "There are 2 shapes."
    assert out.metadata["finished_thinking"]
    unfinished = provider._finalize([], SamplingParams(max_tokens=16))
    assert unfinished.text == "" and not unfinished.metadata["finished_thinking"]


def test_inkling2_loads_with_its_stop_token_and_keeps_only_the_answer(monkeypatch):
    import sys
    import types

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    vocab = [
        "<|message_model|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "<|content_text|>",
        "<|content_model_end_sampling|>",
        "plan",
        "4",
        " dogs",
    ]

    class _Tokenizer:
        eos_token_id = 4
        unk_token_id = -1
        chat_template = "{{ reasoning_effort }}"

        def convert_tokens_to_ids(self, token):
            return vocab.index(token) if token in vocab else -1

        def decode(self, ids, skip_special_tokens=True):
            return "".join(vocab[i] for i in ids)

    processor = types.SimpleNamespace(tokenizer=_Tokenizer(), chat_template="reasoning_effort")
    module = types.ModuleType("olmo_core.nn.vision.inkling2_vl")
    module.load_inkling2_vl_from_hf = lambda name, device, dtype: (
        types.SimpleNamespace(lm=object()),
        processor,
    )
    monkeypatch.setitem(sys.modules, "olmo_core.nn.vision.inkling2_vl", module)
    monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "inkling2_loop")

    provider = QwenVLProvider(
        "thinkingmachines/Inkling-2-Mini", device="cpu", reasoning_effort="max"
    )
    assert provider.inkling2 and provider.thinking_on
    assert set(provider.stop_token_ids) == {4}
    out = provider._finalize([0, 1, 5, 2, 0, 3, 6, 7, 2], SamplingParams(max_tokens=10))
    assert out.text == "4 dogs"
    assert out.metadata["finished_thinking"]
    assert not provider._finalize([0, 1, 5], SamplingParams(max_tokens=10)).metadata[
        "finished_thinking"
    ]


def test_minicpm_v_loads_with_its_stop_tokens_and_passes_target_sizes(monkeypatch):
    import sys
    import types

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    vocab = ["<|im_end|>", "<|endoftext|>", "<think>", "</think>", "There are 2 dogs."]

    class _Tokenizer:
        eos_token_id = 0
        unk_token_id = -1
        chat_template = "{{ enable_thinking }}"

        def convert_tokens_to_ids(self, token):
            return vocab.index(token) if token in vocab else -1

        def decode(self, ids, skip_special_tokens=True):
            return "".join(vocab[i] for i in ids if not (skip_special_tokens and i < 4))

    calls: dict[str, Any] = {}

    class _Processor:
        tokenizer = _Tokenizer()
        chat_template = tokenizer.chat_template

        def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
            del chat, tokenize, add_generation_prompt
            think = "<think>\n" if kwargs.get("enable_thinking") else "<think>\n\n</think>\n\n"
            return "<|im_start|>user\n<|image_pad|>hi<|im_end|>\n<|im_start|>assistant\n" + think

        def __call__(self, text, images, return_tensors, **kwargs):
            calls.update(kwargs, images=images)
            sizes = torch.tensor([[32, 32]])
            return _Batch(
                input_ids=torch.zeros(1, 5, dtype=torch.long),
                pixel_values=torch.zeros(1, 3, 14, 14 * 1024),
                target_sizes=sizes,
            )

    class _Batch(dict):
        def to(self, device):
            del device
            return self

    module = types.ModuleType("olmo_core.nn.vision.minicpm_v_vl")
    module.load_minicpm_v_vl_from_hf = lambda name, device, dtype: (
        types.SimpleNamespace(lm=object()),
        _Processor(),
    )
    monkeypatch.setitem(sys.modules, "olmo_core.nn.vision.minicpm_v_vl", module)
    monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "minicpmv4_7")
    monkeypatch.setattr(qwen_vl, "resolve_images", lambda images: images)
    monkeypatch.setattr(qwen_vl, "_to_rgb", lambda image: image)

    provider = QwenVLProvider("openbmb/MiniCPM-V-4.7-35B-A3B", device="cpu")
    assert provider.minicpm and not provider.thinking_on
    assert set(provider.stop_token_ids) == {0, 1}
    with pytest.raises(ValueError, match="reasoning_effort"):
        QwenVLProvider("openbmb/MiniCPM-V-4.7-35B-A3B", device="cpu", reasoning_effort="high")
    assert QwenVLProvider("openbmb/MiniCPM-V-4.7-35B-A3B", device="cpu", thinking=True).thinking_on

    # The slice budget reaches the processor; the prompt carries target_sizes as its grid.
    seen: list[Any] = []

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def generate_batch(self, prompts, *, max_new_tokens, eos_token_ids):
            del max_new_tokens, eos_token_ids
            seen.extend(prompts)
            return [[4, 0]]

    provider.model = _Model()
    request = LMRequest(
        request_type=RequestType.COMPLETION,
        prompt="hi",
        images=["img"],  # type: ignore[list-item]
    )
    out = provider.generate([request], SamplingParams(max_tokens=8, temperature=0))
    assert calls["max_slice_nums"] == qwen_vl.MINICPM_V_MAX_SLICES
    assert torch.equal(seen[0][2], torch.tensor([[32, 32]]))
    assert out[0][0].text == "There are 2 dogs."
    with pytest.raises(ValueError, match="max_slices"):
        monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "qwen3_5")
        QwenVLProvider("Qwen/Qwen3.5-9B", device="cpu", max_slices=4)


def test_mistral_small4_maps_thinking_to_effort_and_strips_reasoning(monkeypatch):
    import sys
    import types

    from olmo_eval.inference.providers.olmo_core_vlm import qwen_vl

    vocab = ["<unk>", "<s>", "</s>", "[THINK]", "[/THINK]", "count", "There are 3."]

    class _Tokenizer:
        eos_token_id = 2
        unk_token_id = 0
        chat_template = "{{ reasoning_effort }}"

        def convert_tokens_to_ids(self, token):
            return vocab.index(token) if token in vocab else 0

        def decode(self, ids, skip_special_tokens=True):
            special = {"<s>", "</s>", "[THINK]", "[/THINK]"}
            return "".join(
                vocab[i] for i in ids if not (skip_special_tokens and vocab[i] in special)
            )

    processor = types.SimpleNamespace(tokenizer=_Tokenizer(), chat_template="reasoning_effort")
    module = types.ModuleType("olmo_core.nn.vision.mistral_small4_vl")
    module.load_mistral_small4_vl_from_hf = lambda name, device, dtype: (
        types.SimpleNamespace(lm=object()),
        processor,
    )
    monkeypatch.setitem(sys.modules, "olmo_core.nn.vision.mistral_small4_vl", module)
    monkeypatch.setattr(qwen_vl, "_model_type", lambda name: "mistral3")

    provider = QwenVLProvider("mistralai/Mistral-Small-4-119B-2603", device="cpu", thinking=True)
    assert provider.mistral and provider.thinking_on
    assert provider.reasoning_effort == "high" and provider.thinking is None
    assert provider._template_kwargs() == {"reasoning_effort": "high"}
    assert set(provider.stop_token_ids) == {2}
    out = provider._finalize([3, 5, 4, 6], SamplingParams(max_tokens=10))
    assert out.text == "There are 3." and out.metadata["finished_thinking"]
    cut = provider._finalize([3, 5, 5], SamplingParams(max_tokens=10))
    assert cut.text == "" and not cut.metadata["finished_thinking"]
    # Nothing is prefilled: on a short question the model answers with no [THINK] at all, and
    # that answer is kept (it used to be dropped as unfinished reasoning).
    direct = provider._finalize([6], SamplingParams(max_tokens=10))
    assert direct.text == "There are 3." and direct.metadata["finished_thinking"]
    assert provider.think_open_id == 3 and not provider.think_prefilled

    plain = QwenVLProvider("mistralai/Mistral-Small-4-119B-2603", device="cpu")
    assert not plain.thinking_on and plain.reasoning_effort is None
    assert plain._finalize([6], SamplingParams(max_tokens=10)).text == "There are 3."
