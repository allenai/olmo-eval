"""Hotspot tests for the OLMo-core provider."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import olmo_eval.inference.providers.olmo_core_utils as olmo_core_utils
from olmo_eval.common.types import LMOutput, LMRequest, RequestType, SamplingParams
from olmo_eval.inference.providers.olmo_core import OlmoCoreProvider
from olmo_eval.inference.providers.olmo_core_utils import _TRANSFORMERS_UNSET_MODEL_MAX_LENGTH


class FakeTokenizerConfig:
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(
            identifier=data.get("identifier"),
            pad_token_id=data.get("pad_token_id"),
            eos_token_id=data.get("eos_token_id"),
        )


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    bos_token_id = 1
    model_max_length = 32

    def __init__(self) -> None:
        self.add_bos_token = False
        self.encode_calls: list[dict[str, Any]] = []
        self.decode_calls: list[list[int]] = []
        self.vocab = {
            "": [],
            "Prompt": [10, 11],
            "Prompt!": [10, 11, 6],
            "Other": [12],
            "!": [6],
            " !": [13, 6],
            " STOP": [4],
            "STOP": [8, 9],
        }
        self.id_to_text = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            4: " STOP",
            5: "hello",
            6: "!",
            7: "x",
            8: "ST",
            9: "OP",
            10: "P",
            11: "rompt",
            12: "Other",
            13: " ",
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.encode_calls.append(
            {
                "text": text,
                "add_special_tokens": add_special_tokens,
            }
        )
        if text in self.vocab:
            token_ids = self.vocab[text]
        else:
            token_ids = [ord(char) % 13 + 3 for char in text]
        if add_special_tokens:
            return [self.bos_token_id, *token_ids]
        return token_ids

    def decode(self, token_ids: int | list[int], skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        self.decode_calls.append(list(token_ids))
        pieces = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in {self.pad_token_id, self.eos_token_id}:
                continue
            pieces.append(self.id_to_text.get(token_id, str(token_id)))
        return "".join(pieces)


class FakeAutoTokenizer:
    @classmethod
    def from_pretrained(cls, tokenizer_path: str, **kwargs: Any) -> FakeTokenizer:
        del cls, kwargs
        assert tokenizer_path == "fake-tokenizer"
        tokenizer = FakeTokenizer()
        tokenizer.model_max_length = _TRANSFORMERS_UNSET_MODEL_MAX_LENGTH
        return tokenizer


class MissingSpecialTokenAutoTokenizer:
    @classmethod
    def from_pretrained(cls, tokenizer_path: str, **kwargs: Any) -> FakeTokenizer:
        del cls
        tokenizer = FakeAutoTokenizer.from_pretrained(tokenizer_path, **kwargs)
        tokenizer.pad_token_id = None
        tokenizer.eos_token_id = None
        return tokenizer


class FakeTensorRows:
    def __init__(self, rows: list[list[int]] | list[list[float]]) -> None:
        self._rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def __getitem__(self, idx: int) -> Any:
        return SimpleNamespace(tolist=lambda: self._rows[idx])

    def tolist(self) -> list[list[int]] | list[list[float]]:
        return self._rows


class FakeGenerationModule:
    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []
        self.checkpoint_kwargs: dict[str, Any] = {}
        self.prepare_calls: list[tuple[int, int]] = []
        self.cache_allocated = False
        self.free_calls = 0

    @classmethod
    def from_checkpoint(cls, **kwargs: Any) -> FakeGenerationModule:
        module = cls()
        module.checkpoint_kwargs = kwargs
        return module

    def generate_batch(self, **kwargs: Any):
        self.generate_calls.append(kwargs)
        batch_size = kwargs["input_ids"].shape[0]
        if kwargs["use_cache"]:
            self.prepare_inference_cache(batch_size, kwargs["max_length"])

        completion_rows = [[5, 4, 0] if idx % 2 == 0 else [5, 6, 0] for idx in range(batch_size)]
        generated_rows = (
            completion_rows
            if kwargs["completions_only"]
            else [
                [*kwargs["input_ids"][idx].tolist(), *completion_rows[idx]]
                for idx in range(batch_size)
            ]
        )
        logprob_rows = [
            [-0.1, -0.2, -9.0] if idx % 2 == 0 else [-0.3, -0.4, -9.0] for idx in range(batch_size)
        ]
        return FakeTensorRows(generated_rows), None, FakeTensorRows(logprob_rows)

    def prepare_inference_cache(self, batch_size: int, max_seq_len: int) -> None:
        self.prepare_calls.append((batch_size, max_seq_len))
        self.cache_allocated = True

    def free_inference_cache(self) -> None:
        self.cache_allocated = False
        self.free_calls += 1


def _write_raw_checkpoint(
    checkpoint_dir: Path,
    *,
    model: dict[str, Any] | None = None,
) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "config.json").write_text(
        json.dumps(
            {
                "model": model if model is not None else {"d_model": 8},
                "dataset": {
                    "tokenizer": {
                        "identifier": "fake-tokenizer",
                        "vocab_size": 16,
                        "pad_token_id": 0,
                        "eos_token_id": 2,
                    }
                },
            }
        )
    )
    (checkpoint_dir / ".metadata").write_text("fake")


def _metadata_reader(path: str | Path) -> SimpleNamespace:
    path_obj = path if isinstance(path, Path) else Path(path)
    if (path_obj / ".metadata").exists():
        return SimpleNamespace(state_dict_metadata={"model.transformer.wte.weight": object()})
    raise FileNotFoundError(path)


def _fake_olmo_core_imports(
    *,
    cuda_available: bool = False,
    auto_tokenizer: type[Any] = FakeAutoTokenizer,
) -> SimpleNamespace:
    return SimpleNamespace(
        AutoTokenizer=auto_tokenizer,
        AttentionBackendName=str,
        GenerationConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        TokenizerConfig=FakeTokenizerConfig,
        TransformerGenerationModule=FakeGenerationModule,
        cached_path=None,
        get_checkpoint_metadata=_metadata_reader,
        torch=SimpleNamespace(
            cuda=SimpleNamespace(
                get_device_capability=lambda: (9, 0),
                is_available=lambda: cuda_available,
            ),
            device=lambda device: device,
        ),
    )


@pytest.fixture
def fake_provider() -> tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer]:
    provider = OlmoCoreProvider.__new__(OlmoCoreProvider)
    tokenizer = FakeTokenizer()
    module = FakeGenerationModule()
    provider.model_name = "fake-model"
    provider.tokenizer = tokenizer
    provider.generation_module = module
    provider.pad_token_id = tokenizer.pad_token_id
    provider.eos_token_id = tokenizer.eos_token_id
    provider.use_cache = True
    provider.add_bos_token = False
    provider.batch_size = None
    provider.chat_template = None
    provider.max_length = 32

    def left_pad(sequences: list[list[int]]) -> tuple[FakeTensorRows, FakeTensorRows]:
        max_len = max(max((len(seq) for seq in sequences), default=0), 1)
        rows = []
        masks = []
        for seq in sequences:
            pad_len = max_len - len(seq)
            rows.append([tokenizer.pad_token_id] * pad_len + seq)
            masks.append([0] * pad_len + [1] * len(seq))
        return FakeTensorRows(rows), FakeTensorRows(masks)

    provider._left_pad = left_pad
    return provider, module, tokenizer


def test_provider_loads_checkpoint_with_olmes_defaults(tmp_path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "step1000"
    _write_raw_checkpoint(checkpoint_dir, model={"d_model": 8, "max_sequence_length": 4096})
    monkeypatch.setattr(
        olmo_core_utils,
        "_import_olmo_core",
        lambda: _fake_olmo_core_imports(auto_tokenizer=MissingSpecialTokenAutoTokenizer),
    )

    provider = OlmoCoreProvider(str(checkpoint_dir))

    checkpoint_kwargs = provider.generation_module.checkpoint_kwargs
    generation_config = checkpoint_kwargs["generation_config"]
    assert provider.max_length == 4096
    assert provider.add_bos_token is False
    assert provider.pad_token_id == 0
    assert provider.eos_token_id == 2
    assert provider.tokenizer.pad_token_id == 0
    assert provider.tokenizer.eos_token_id == 2
    assert checkpoint_kwargs["dtype"] == "bfloat16"
    assert "attention_backend" not in checkpoint_kwargs
    assert generation_config.pad_token_id == 0
    assert generation_config.eos_token_id == 2
    assert generation_config.use_cache is True


def test_provider_passes_explicit_attention_backend(tmp_path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "step1000"
    _write_raw_checkpoint(checkpoint_dir, model={"d_model": 8, "max_sequence_length": 4096})
    monkeypatch.setattr(
        olmo_core_utils,
        "_import_olmo_core",
        lambda: _fake_olmo_core_imports(cuda_available=True),
    )

    provider = OlmoCoreProvider(
        str(checkpoint_dir),
        attention_backend="torch",
    )

    assert provider.generation_module.checkpoint_kwargs["attention_backend"] == "torch"


def test_generate_uses_olmes_batch_contract(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, module, _ = fake_provider

    outputs = provider.generate(
        [
            LMRequest(request_type=RequestType.COMPLETION, prompt="Prompt"),
            LMRequest(request_type=RequestType.COMPLETION, prompt="Other"),
        ],
        SamplingParams(
            max_tokens=3,
            num_samples=2,
            temperature=0.7,
            top_p=None,
            top_k=None,
            stop_sequences=(" STOP", "!"),
        ),
    )

    call = module.generate_calls[0]
    assert call["input_ids"].tolist() == [
        [10, 11],
        [10, 11],
        [0, 12],
        [0, 12],
    ]
    assert call["attention_mask"].tolist() == [
        [1, 1],
        [1, 1],
        [0, 1],
        [0, 1],
    ]
    assert call["return_logprobs"] is True
    assert call["completions_only"] is False
    assert call["max_length"] == 5
    assert "max_new_tokens" not in call
    assert "stop_token_ids" not in call
    assert module.prepare_calls == [(4, 5)]
    assert [output.text for output in outputs[0]] == ["hello", "hello"]
    assert outputs[0][0].metadata["sum_logits"] == pytest.approx(-0.3)
    assert outputs[1][1].metadata["num_tokens"] == 2
    assert module.cache_allocated is False
    assert module.free_calls == 1


def test_generate_uncapped_fills_context(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, module, _ = fake_provider
    provider.max_length = 32

    provider.generate(
        [LMRequest(request_type=RequestType.COMPLETION, prompt="Prompt")],
        SamplingParams(max_tokens=None),
    )

    call = module.generate_calls[0]
    # The 2-token prompt isn't truncated, and generation fills the rest of the budget.
    assert call["input_ids"].tolist() == [[10, 11]]
    assert call["max_length"] == 32


def test_describe_request_handles_uncapped_max_tokens(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    """The trace path never resolves ``max_tokens``, so it must tolerate None.

    ``describe_request`` is called for every request before generation, so
    raising here would fail an uncapped task before inference starts.
    """
    provider, _, _ = fake_provider

    trace = provider.describe_request(
        LMRequest(request_type=RequestType.COMPLETION, prompt="Prompt"),
        SamplingParams(max_tokens=None),
    )

    assert trace is not None
    assert trace["provider"] == "OlmoCoreProvider"
    assert trace["generation_kwargs"]["use_cache"] is True


def test_generate_left_truncates_to_leave_completion_room(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, module, _ = fake_provider
    provider.max_length = 4

    provider.generate(
        [LMRequest(request_type=RequestType.COMPLETION, prompt="Prompt")],
        SamplingParams(max_tokens=3),
    )

    call = module.generate_calls[0]
    assert call["input_ids"].tolist() == [[11]]
    assert call["attention_mask"].tolist() == [[1]]
    assert call["max_length"] == 4

    module.generate_calls.clear()
    provider.max_length = 3
    with pytest.raises(ValueError, match=r"max_tokens \(3\) is greater than or equal"):
        provider.generate(
            [LMRequest(request_type=RequestType.COMPLETION, prompt="Prompt")],
            SamplingParams(max_tokens=3),
        )
    assert module.generate_calls == []


def test_generation_encoding_uses_provider_bos_flag(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, _, tokenizer = fake_provider
    tokenizer.add_bos_token = True

    assert provider._encode_prompt("Prompt") == [10, 11]
    assert tokenizer.encode_calls[-1] == {
        "text": "Prompt",
        "add_special_tokens": False,
    }

    provider.add_bos_token = True
    assert provider._encode_prompt("Prompt") == [1, 10, 11]
    assert tokenizer.encode_calls[-1] == {
        "text": "Prompt",
        "add_special_tokens": False,
    }


def test_logprob_encoding_uses_provider_bos_flag(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, _, tokenizer = fake_provider
    tokenizer.add_bos_token = True

    rows = provider._logprob_inputs_for_request(
        LMRequest(
            request_type=RequestType.LOGLIKELIHOOD,
            prompt="Prompt",
            continuations=("!",),
        )
    )
    assert rows[0].input_ids == [10, 11]
    assert rows[0].continuation_token_ids == [6]

    provider.add_bos_token = True
    rows = provider._logprob_inputs_for_request(
        LMRequest(
            request_type=RequestType.LOGLIKELIHOOD,
            prompt="Prompt",
            continuations=("!",),
        )
    )
    assert rows[0].input_ids == [1, 10, 11]
    assert rows[0].continuation_token_ids == [6]


def test_logprob_encoding_adds_prefix_when_context_tokenizes_empty(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, _, _ = fake_provider

    rows = provider._logprob_inputs_for_request(
        LMRequest(
            request_type=RequestType.LOGLIKELIHOOD,
            prompt=" ",
            continuations=("!",),
        )
    )

    assert rows[0].input_ids == [1, 13]
    assert rows[0].continuation_token_ids == [13, 6]
    assert rows[0].input_length == 2
    assert rows[0].num_tokens_all == 3


def test_logprob_inputs_record_truncated_prompt_tokens(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, _, _ = fake_provider

    def rows_for(max_length: int | None) -> list:
        return provider._logprob_inputs_for_request(
            LMRequest(
                request_type=RequestType.LOGLIKELIHOOD,
                prompt="Prompt",
                continuations=("!",),
                max_length=max_length,
            )
        )

    fits = rows_for(None)
    assert fits[0].prompt_truncated_tokens == 0

    over = rows_for(1)
    assert over[0].input_ids == [11]
    assert over[0].continuation_token_ids == [6]
    assert over[0].prompt_truncated_tokens == 1


def test_stop_text_postprocessing_matches_olmes(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, _, tokenizer = fake_provider

    token_ids = [7, 7, 8, 9, 7]
    token_logprobs = [-0.01] * len(token_ids)
    normalized_ids, normalized_logprobs, text = provider._normalize_generation_output(
        token_ids,
        token_logprobs,
        ("STOP",),
    )
    assert normalized_ids == token_ids
    assert normalized_logprobs == token_logprobs
    assert text == "xx"

    tokenizer.id_to_text[13] = tokenizer.decode(
        [tokenizer.eos_token_id],
        skip_special_tokens=False,
    )
    normalized_ids, normalized_logprobs, text = provider._normalize_generation_output(
        [5, 13, 7],
        [-0.1, -0.2, -0.3],
        provider._stop_sequences_with_eos(None),
    )
    assert normalized_ids == [5, 13, 7]
    assert normalized_logprobs == [-0.1, -0.2, -0.3]
    assert text == "hello"


def test_logprobs_clears_generation_cache_before_forward(
    fake_provider: tuple[OlmoCoreProvider, FakeGenerationModule, FakeTokenizer],
) -> None:
    provider, module, _ = fake_provider
    module.cache_allocated = True
    cache_states: list[bool] = []

    def logprobs_chunk(requests: list[LMRequest]) -> list[list[LMOutput]]:
        cache_states.append(module.cache_allocated)
        return [[] for _ in requests]

    provider._logprobs_chunk = logprobs_chunk
    provider.logprobs(
        [
            LMRequest(
                request_type=RequestType.LOGLIKELIHOOD,
                prompt="Prompt",
                continuations=("!",),
            )
        ]
    )

    assert cache_states == [False]
    assert module.cache_allocated is False
    assert module.free_calls == 1


class TestMmOlmoKeyRemap:
    """mm_olmo trainer tensor names -> released-Molmo2 HF names."""

    def test_untied_lm_head_becomes_hf_lm_head(self) -> None:
        """The transformer's own ``ff_out`` is the LM head, not an MLP output.

        Leaving it unrenamed makes the loader fall back to the weight-tied path and
        substitute the embedding table for a head the model does not tie, which
        produces fluent garbage instead of an error.
        """
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import _mm_olmo_key_to_hf_key

        assert _mm_olmo_key_to_hf_key("model.transformer.ff_out.weight") == "lm_head.weight"

    def test_block_ff_out_still_nests_under_mlp(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import _mm_olmo_key_to_hf_key

        assert (
            _mm_olmo_key_to_hf_key("model.transformer.blocks.3.ff_out.weight")
            == "model.transformer.blocks.3.mlp.ff_out.weight"
        )

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("model.transformer.wte.embedding", "model.transformer.wte.embedding"),
            ("model.transformer.ln_f.weight", "model.transformer.ln_f.weight"),
            (
                "model.transformer.blocks.0.att_proj.weight",
                "model.transformer.blocks.0.self_attn.att_proj.weight",
            ),
        ],
    )
    def test_other_keys(self, key: str, expected: str) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import _mm_olmo_key_to_hf_key

        assert _mm_olmo_key_to_hf_key(key) == expected


class TestMmOlmoUnpickleShim:
    """The shim registers a module with ``__spec__ = None``; repeat calls must not crash."""

    def _clear(self) -> None:
        for name in ("olmo.train.remote_filesystem", "olmo.train", "olmo"):
            sys.modules.pop(name, None)

    def test_shim_survives_repeat_calls(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import (
            _ensure_mm_olmo_unpickle_shim,
        )

        self._clear()
        try:
            _ensure_mm_olmo_unpickle_shim()
            first = sys.modules["olmo.train.remote_filesystem"]
            _ensure_mm_olmo_unpickle_shim()  # crashed with ValueError before the fix
            assert sys.modules["olmo.train.remote_filesystem"] is first
            assert hasattr(first, "_StorageInfo")
        finally:
            self._clear()


def test_cached_backend_accepts_every_parent_forward_argument() -> None:
    """OLMo-core's ``Attention`` passes every backend keyword (``sinks`` since #872), so a
    parameter missing from the cached backend's ``forward`` fails every multimodal request."""
    import inspect

    pytest.importorskip("torch")
    backend = pytest.importorskip("olmo_core.nn.attention.backend")
    from olmo_eval.inference.providers.olmo_core_vlm.cache import _cached_torch_backend_class

    parent = inspect.signature(backend.TorchAttentionBackend.forward).parameters
    cached = inspect.signature(_cached_torch_backend_class().forward).parameters
    assert set(parent) <= set(cached)


class TestBuildDecodeAttentionMask:
    """Direct coverage for the cached-decode SDPA mask (the correctness-critical path)."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def _build(self, **kwargs):
        from olmo_eval.inference.providers.olmo_core_vlm.cache import (
            build_decode_attention_mask,
        )

        return build_decode_attention_mask(device="cpu", **kwargs)

    def test_causal_prefill(self) -> None:
        mask = self._build(seq_len=4, pos=0, total=4)
        expected = self.torch.ones(4, 4, dtype=self.torch.bool).tril()
        assert self.torch.equal(mask, expected)

    def test_plain_decode_step_needs_no_mask(self) -> None:
        assert self._build(seq_len=1, pos=3, total=4) is None

    def test_or_mask_reopens_image_block(self) -> None:
        # bidirectional block over keys 1..2: every query may see them
        or_mask = self.torch.zeros(4, 4, dtype=self.torch.bool)
        or_mask[:, 1:3] = True
        mask = self._build(seq_len=4, pos=0, total=4, or_mask=or_mask)
        assert bool(mask[0, 2])  # non-causal position opened by or_mask
        assert not bool(mask[0, 3])  # untouched future key stays closed

    def test_or_mask_is_left_padded_to_cached_keys(self) -> None:
        # a decode-step or_mask covering only the current key must not shift onto
        # the cached prefix
        or_mask = self.torch.ones(1, 1, dtype=self.torch.bool)
        mask = self._build(seq_len=1, pos=3, total=4, or_mask=or_mask)
        expected = self.torch.tensor([[True, True, True, True]])
        assert self.torch.equal(mask, expected)

    def test_left_padding_hides_pad_keys_from_real_queries(self) -> None:
        leftpad = self.torch.tensor([2])
        mask = self._build(seq_len=4, pos=0, total=4, cache_leftpad=leftpad)
        assert mask.shape == (1, 1, 4, 4)
        row = mask[0, 0]
        # real query (abs pos 2) sees no pad keys but keeps its causal window
        assert row[2].tolist() == [False, False, True, False]
        # pad-slot query (abs pos 0) keeps its causal row so softmax has support
        assert row[0].tolist() == [True, False, False, False]


class TestVLMEmbedSplitVocab:
    """The split base/extra lookup must equal a lookup over the concatenated table."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def _provider(self, extra: bool):
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        torch = self.torch
        gen = torch.Generator().manual_seed(0)
        weight = torch.randn(10, 4, generator=gen)
        emb = SimpleNamespace(weight=weight, padding_idx=None)
        if extra:
            emb.extra_weight = torch.randn(3, 4, generator=gen)
        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.model = SimpleNamespace(
            lm=SimpleNamespace(embeddings=emb, embed_scale=None, embedding_norm=None)
        )
        return provider, emb

    def test_matches_concatenated_lookup(self) -> None:
        import torch.nn.functional as F

        provider, emb = self._provider(extra=True)
        ids = self.torch.tensor([[0, 9, 10, 12, 3, 11]])
        expected = F.embedding(ids, self.torch.cat([emb.weight, emb.extra_weight], dim=0))
        assert self.torch.allclose(provider._embed(ids), expected)

    def test_base_only_table(self) -> None:
        import torch.nn.functional as F

        provider, emb = self._provider(extra=False)
        ids = self.torch.tensor([[1, 2, 3]])
        assert self.torch.allclose(provider._embed(ids), F.embedding(ids, emb.weight))


class _FakeVLMLm:
    """Callable LM returning zero logits; embeddings sized for FakeTokenizer's vocab."""

    def __init__(self, torch, vocab_size: int = 32) -> None:
        self._torch = torch
        self.embeddings = SimpleNamespace(weight=torch.zeros(vocab_size, 4), padding_idx=None)
        self.embed_scale = None
        self.embedding_norm = None
        self.vocab_size = vocab_size

    def __call__(self, ids, input_embeddings=None):
        batch, seq = ids.shape
        return self._torch.zeros(batch, seq, self.vocab_size)


class TestVLMLogprobsBoundaries:
    """Continuation boundary handling mirrors OlmoCoreProvider."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def _provider(self, max_length: int = 8):
        import threading

        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        tokenizer = FakeTokenizer()
        # joined context+continuation form, so the continuation splits to [8, 9]
        tokenizer.vocab["PromptSTOP"] = [10, 11, 8, 9]
        provider.tokenizer = tokenizer
        provider.max_length = max_length
        provider.device = self.torch.device("cpu")
        provider.autocast_dtype = None
        provider._model_lock = threading.Lock()
        provider.model = SimpleNamespace(lm=_FakeVLMLm(self.torch))
        return provider

    def _request(self, continuation: str, max_length: int | None = None) -> LMRequest:
        return LMRequest(
            request_type=RequestType.LOGLIKELIHOOD,
            prompt="Prompt",
            continuations=(continuation,),
            max_length=max_length,
        )

    def test_empty_continuation_scores_zero(self) -> None:
        [[output]] = self._provider().logprobs([self._request("")])
        assert output.logprobs == []
        assert output.metadata["total_logprob"] == 0.0
        assert output.metadata["num_tokens"] == 0
        assert output.metadata["is_greedy"] is True

    def test_continuation_at_limit_scores(self) -> None:
        # "STOP" encodes to 2 tokens; a limit of exactly 2 must work
        [[output]] = self._provider(max_length=2).logprobs([self._request("STOP")])
        assert output.metadata["num_tokens"] == 2
        assert len(output.logprobs) == 2

    def test_continuation_over_limit_raises(self) -> None:
        with pytest.raises(ValueError, match="longer than"):
            self._provider(max_length=1).logprobs([self._request("STOP")])

    def test_request_max_length_overrides_provider(self) -> None:
        provider = self._provider(max_length=8)
        with pytest.raises(ValueError, match="longer than"):
            provider.logprobs([self._request("STOP", max_length=1)])
        [[output]] = provider.logprobs([self._request("STOP", max_length=2)])
        assert output.metadata["num_tokens"] == 2

    def test_nonpositive_limit_raises(self) -> None:
        with pytest.raises(ValueError, match="max_length > 0"):
            self._provider(max_length=0).logprobs([self._request("!")])


class TestVLMOverlongPrompt:
    """A prompt longer than the window fails its own request, not the whole batch."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def test_only_the_overlong_request_fails(self) -> None:
        import contextlib
        import threading

        from olmo_eval.inference.errors import REQUEST_ERROR_KEY, request_error
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.max_length = 5
        provider.use_cache = True
        provider._model_lock = threading.Lock()
        provider._autocast = contextlib.nullcontext
        provider._encode_request = lambda request: ([1] * len(request.prompt), None, None)
        batched: list = []
        provider._build_batch = lambda entries: batched.extend(entries) or entries
        provider._decode_batch_cached = lambda batch, params: [
            len(token_ids) for token_ids, *_ in batch
        ]
        provider._finalize_output = lambda generated, params: LMOutput(text=f"len {generated}")

        requests = [
            LMRequest(request_type=RequestType.CHAT, prompt=prompt)
            for prompt in ("ab", "abcdefgh", "abc")
        ]
        outputs = provider._generate_chunk(requests, SamplingParams(max_tokens=2))

        assert [o.text for o in outputs[0]] == ["len 2"]
        assert [o.text for o in outputs[2]] == ["len 3"]
        assert "prompt length (8) >= max_length (5)" in outputs[1][0].metadata[REQUEST_ERROR_KEY]
        assert request_error(outputs[1]) is not None
        assert request_error(outputs[0]) is None
        assert len(batched) == 2


class TestVLMContextAndCrops:
    """Defaults follow mm_olmo's eval: a 64k window and 8 crops per multi-image image."""

    @staticmethod
    def _info(fmt: str = "mm_olmo_dcp", *, llm=None, image=None, dataset=None):
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import (
            MultimodalCheckpointInfo,
        )

        model_config = {"llm": llm or {}, "mm_preprocessor": {"image": image or {}}}
        config = {"dataset": dataset} if dataset is not None else {}
        return MultimodalCheckpointInfo(format=fmt, config=config, model_config=model_config)

    def test_max_length_floors_at_the_eval_length(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        short = self._info(llm={"max_sequence_length": 16384})
        long = self._info(llm={"max_sequence_length": 131072})
        assert preprocessing.resolve_max_length(short, None) == 64_000
        assert preprocessing.resolve_max_length(long, None) == 131072
        assert preprocessing.resolve_max_length(short, 2048) == 2048
        assert preprocessing.resolve_max_length(self._info("olmo_core_dcp"), None) == 64_000

    def test_multi_image_crops(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        resolve = preprocessing.resolve_max_multi_image_crops
        assert resolve(self._info(image={"max_multi_image_crops": 6}), None) == 6
        assert resolve(self._info(image={"max_crops": 24}), None) == 8
        assert resolve(self._info(image={"max_multi_image_crops": 6}), 3) == 3
        core = self._info("olmo_core_dcp", dataset={"max_multi_image_crops": 5})
        assert resolve(core, None) == 5

    def test_multi_image_requests_use_the_multi_image_budget(self, monkeypatch) -> None:
        torch = pytest.importorskip("torch")
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        seen: list[int] = []

        def preprocess(image, dtype, device, *, image_size, patch_size, max_crops):
            seen.append(max_crops)
            return torch.zeros(1, 2, 3, 4), torch.zeros(1, 2, 3, dtype=torch.long), (1, 1, 1, 1)

        monkeypatch.setitem(
            sys.modules,
            "olmo_core.nn.vision.molmo2_image_processor",
            SimpleNamespace(preprocess_image_molmo2=preprocess),
        )
        monkeypatch.setitem(
            sys.modules,
            "olmo_core.nn.vision.molmo2_tokens",
            SimpleNamespace(build_image_token_ids=lambda *grid: [0]),
        )
        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.model_config = SimpleNamespace(
            vision=SimpleNamespace(image_default_input_size=(378, 378), image_patch_size=14)
        )
        provider.param_dtype = torch.float32
        provider.device = torch.device("cpu")
        provider.max_crops = 24
        provider.max_multi_image_crops = 8
        provider.per_image_layout = True

        image = SimpleNamespace(mode="RGB")
        provider._preprocess_images((image,))
        provider._preprocess_images((image, image))
        assert seen == [24, 8, 8]


class TestUntiedLmHeadGuard:
    """A wrong checkpoint read that hands an untied model its embedding table as the
    LM head must fail loudly instead of scoring at chance."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def _cfg(self, tied: bool):
        return SimpleNamespace(lm=SimpleNamespace(tie_word_embeddings=tied))

    def test_duplicated_head_raises(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import (
            _verify_lm_head_is_untied,
        )

        emb = self.torch.randn(8, 4)
        state = {"lm.embeddings.weight": emb, "lm.lm_head.w_out.weight": emb.clone()}
        with pytest.raises(ValueError, match="byte-identical"):
            _verify_lm_head_is_untied(state, self._cfg(tied=False), "/ckpt")

    def test_distinct_head_passes(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import (
            _verify_lm_head_is_untied,
        )

        state = {
            "lm.embeddings.weight": self.torch.randn(8, 4),
            "lm.lm_head.w_out.weight": self.torch.randn(8, 4),
        }
        _verify_lm_head_is_untied(state, self._cfg(tied=False), "/ckpt")

    def test_tied_model_is_exempt(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import (
            _verify_lm_head_is_untied,
        )

        emb = self.torch.randn(8, 4)
        state = {"lm.embeddings.weight": emb, "lm.lm_head.w_out.weight": emb}
        _verify_lm_head_is_untied(state, self._cfg(tied=True), "/ckpt")


class TestChatMessagesForRequest:
    """A completion prompt must survive harness-injected system messages."""

    def _request(self, prompt=None, messages=None):
        return LMRequest(
            request_type=RequestType.CHAT,
            prompt=prompt,
            messages=tuple(messages) if messages else None,
        )

    def test_bare_prompt_becomes_user_turn(self):
        from olmo_eval.inference.request_utils import chat_messages_for_request

        msgs = chat_messages_for_request(self._request(prompt="How many people?"))
        assert msgs == ({"role": "user", "content": "How many people?"},)

    def test_prompt_survives_injected_system_message(self):
        from olmo_eval.inference.request_utils import chat_messages_for_request

        msgs = chat_messages_for_request(
            self._request(
                prompt="How many people?", messages=[{"role": "system", "content": "Be terse."}]
            )
        )
        assert msgs == (
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "How many people?"},
        )

    def test_existing_user_turn_is_untouched(self):
        from olmo_eval.inference.request_utils import chat_messages_for_request

        original = (
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Original question"},
        )
        msgs = chat_messages_for_request(self._request(prompt="ignored", messages=original))
        assert msgs == original

    def test_no_prompt_no_messages(self):
        from olmo_eval.inference.request_utils import chat_messages_for_request

        assert chat_messages_for_request(self._request()) == ()


class TestDocumentLayoutDetection:
    """OLMo-core document-layout checkpoints are recognized from their config."""

    @staticmethod
    def _info(config: dict, model_config: dict | None = None, fmt: str = "olmo_core_unsharded"):
        from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import (
            MultimodalCheckpointInfo,
        )

        return MultimodalCheckpointInfo(format=fmt, config=config, model_config=model_config or {})

    def test_document_message_format_in_any_source(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        dataset = {
            "sources": {
                "a": {"dataset": {"message_format": "qwen3"}},
                "b": {"dataset": {"message_format": "document"}},
            }
        }
        assert preprocessing.uses_document_layout(self._info({"dataset": dataset}))
        chat = {"sources": {"a": {"message_format": "qwen3"}}}
        assert not preprocessing.uses_document_layout(self._info({"dataset": chat}))

    def test_kda_language_model_implies_document_layout(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        lm = {
            "block_overrides": {"0": {"sequence_mixer": {"_CLASS_": "x.KimiDeltaAttentionConfig"}}}
        }
        assert preprocessing.uses_document_layout(self._info({}, {"lm": lm}))
        assert not preprocessing.uses_document_layout(self._info({}, {"lm": {"_CLASS_": "x.TC"}}))
        mm_olmo = self._info({"dataset": {"message_format": "document"}}, fmt="mm_olmo_dcp")
        assert not preprocessing.uses_document_layout(mm_olmo)

    def test_olmo_ddp_language_model_trains_in_bfloat16(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        ddp = {"lm": {"_CLASS_": "olmo_core.nn.transformer.config.OLMoDDPModelConfig"}}
        plain = {"lm": {"_CLASS_": "olmo_core.nn.transformer.config.TransformerConfig"}}
        assert preprocessing.trains_in_bfloat16(self._info({}, ddp))
        assert not preprocessing.trains_in_bfloat16(self._info({}, plain))

    def test_tokenizer_comes_from_an_adapted_dataset_tokenizer(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        dataset = {
            "tokenizer": {"identifier": "allenai/dolma2-tokenizer"},
            "model_vocab_size": 100352,
            "tokenizer_revision": "abc",
        }
        info = self._info({"dataset": dataset})
        assert preprocessing.dataset_tokenizer(info) == ("allenai/dolma2-tokenizer", "abc")
        assert preprocessing.resolve_tokenizer_path(info, None) == "allenai/dolma2-tokenizer"
        assert preprocessing.resolve_tokenizer_path(info, "explicit") == "explicit"
        with_model_id = self._info({"dataset": dataset, "model_id": "allenai/Molmo2-4B"})
        assert preprocessing.resolve_tokenizer_path(with_model_id, None) == "allenai/Molmo2-4B"
        # Without model_vocab_size the run used a tokenizer that already had image tokens.
        unadapted = self._info({"dataset": {"tokenizer": {"identifier": "t"}}})
        assert preprocessing.dataset_tokenizer(unadapted) is None
        assert preprocessing.resolve_tokenizer_path(unadapted, None) == "allenai/Molmo2-4B"

    def test_tokenizer_json_split_follows_the_checkpoint(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        split = self._info({"dataset": {"tokenizer_json_split": True}})
        assert preprocessing.dataset_tokenizer_json_split(split)
        # Checkpoints trained before the flag existed keep the tokens they were trained on.
        assert not preprocessing.dataset_tokenizer_json_split(self._info({"dataset": {}}))
        assert not preprocessing.dataset_tokenizer_json_split(self._info({}))

    def test_bidirectional_image_attention_follows_checkpoint_and_layout(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import preprocessing

        legacy_doc = self._info({}, {})
        v8_doc = self._info({}, {"bidirectional_image_attention": True})
        assert preprocessing.uses_bidirectional_image_attention(legacy_doc, "chat")
        assert not preprocessing.uses_bidirectional_image_attention(legacy_doc, "document")
        assert preprocessing.uses_bidirectional_image_attention(v8_doc, "document")
        assert not preprocessing.uses_per_image_layout(legacy_doc)
        assert preprocessing.uses_per_image_layout(v8_doc)
        assert preprocessing.uses_per_image_layout(
            self._info({}, {"bidirectional_image_attention": False})
        )
        # Explicit splice_before_embedding_norm takes precedence over key-presence fallback.
        assert not preprocessing.uses_splice_before_embedding_norm(legacy_doc)
        assert preprocessing.uses_splice_before_embedding_norm(v8_doc)
        assert not preprocessing.uses_splice_before_embedding_norm(
            self._info(
                {},
                {
                    "bidirectional_image_attention": True,
                    "splice_before_embedding_norm": False,
                },
            )
        )
        assert preprocessing.uses_splice_before_embedding_norm(
            self._info({}, {"splice_before_embedding_norm": True})
        )


class TestVLMPreNormSpliceAndImageSpans:
    """Splice order and image spans follow the layout the checkpoint trained with."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def test_splice_order_follows_checkpoint_layout(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        torch = self.torch
        norm = torch.nn.RMSNorm(4, eps=1e-6)
        weight = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5], [0.0, 2.0, 0.0, 0.0]])
        features = torch.tensor([[[10.0, 0.0, 0.0, 0.0]]])  # (1, 1, 4)

        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.device = torch.device("cpu")
        provider.image_patch_token_id = 1
        provider.per_image_layout = True
        provider.model = SimpleNamespace(
            lm=SimpleNamespace(
                embeddings=SimpleNamespace(weight=weight, padding_idx=None),
                embed_scale=2.0,
                embedding_norm=norm,
            ),
            _encode_images=lambda img, pool: features,
        )

        ids = torch.tensor([[0, 1, 2]])
        pool = torch.tensor([[[0, 1]]])
        h, any_images = provider._embed_with_images(ids, [([0, 1, 2], torch.zeros(1), pool, 1)])
        assert any_images
        expected = weight[ids].clone()
        expected[0, 1] = expected[0, 1] + features[0, 0]
        expected = norm(expected * 2.0)
        assert torch.allclose(h, expected, atol=1e-6)

        # Earlier checkpoints add image features after the scale and norm.
        provider.per_image_layout = False
        h, _ = provider._embed_with_images(ids, [([0, 1, 2], torch.zeros(1), pool, 1)])
        expected = norm(weight[ids] * 2.0).clone()
        expected[0, 1] = expected[0, 1] + features[0, 0]
        assert torch.allclose(h, expected, atol=1e-6)

        # Explicit splice_before_embedding_norm overrides per_image_layout, and avoids calling a
        # mismatched model.embed_and_splice (e.g. a pre-field v8 checkpoint loaded with default
        # cfg.splice_before_embedding_norm=False).
        calls: list[str] = []
        provider.per_image_layout = True
        provider.splice_before_embedding_norm = True
        provider.model.cfg = SimpleNamespace(splice_before_embedding_norm=False)
        provider.model.embed_and_splice = lambda *_a, **_kw: calls.append("called")
        h, _ = provider._embed_with_images(ids, [([0, 1, 2], torch.zeros(1), pool, 1)])
        assert calls == []
        expected_pre = weight[ids].clone()
        expected_pre[0, 1] = expected_pre[0, 1] + features[0, 0]
        expected_pre = norm(expected_pre * 2.0)
        assert torch.allclose(h, expected_pre, atol=1e-6)

        # New per-image-layout checkpoint with splice_before_embedding_norm=False splices post-norm
        # and delegates to embed_and_splice when model.cfg agrees.
        provider.splice_before_embedding_norm = False
        provider.model.embed_and_splice = lambda *_a, **_kw: (calls.append("called"), expected)[1]
        h, _ = provider._embed_with_images(ids, [([0, 1, 2], torch.zeros(1), pool, 1)])
        assert calls == ["called"]
        assert torch.allclose(h, expected, atol=1e-6)

    def test_multi_image_or_mask_isolates_distinct_images(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        torch = self.torch
        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.device = torch.device("cpu")
        provider.image_structural_token_ids = (10, 11)
        provider.per_image_layout = True
        # text(0), img1(10,11), text(1), img2(10,11), text(2)
        ids = torch.tensor([[0, 10, 11, 1, 10, 11, 2]])
        span_ids = provider._image_span_ids(ids)
        assert span_ids.tolist() == [[0, 1, 1, 0, 2, 2, 0]]
        or_mask = provider._or_mask_from_span_ids(span_ids)[0, 0]
        assert bool(or_mask[1, 2]) and bool(or_mask[2, 1])  # within image 1
        assert bool(or_mask[4, 5]) and bool(or_mask[5, 4])  # within image 2
        assert not bool(or_mask[1, 4]) and not bool(or_mask[4, 1])  # no cross-image leak
        assert not bool(or_mask[0, 1]) and not bool(or_mask[3, 4])  # text stays causal

        # Earlier checkpoints trained with all image tokens of a prompt attending to each other.
        provider.per_image_layout = False
        span_ids = provider._image_span_ids(ids)
        assert span_ids.tolist() == [[0, 1, 1, 0, 1, 1, 0]]
        or_mask = provider._or_mask_from_span_ids(span_ids)[0, 0]
        assert bool(or_mask[1, 4]) and bool(or_mask[4, 1])
        assert not bool(or_mask[0, 1]) and not bool(or_mask[3, 4])

    def test_adjacent_images_split_on_low_res_im_start(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        torch = self.torch
        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.device = torch.device("cpu")
        # 10=<im_start>, 11=<im_end>, 12=<im_patch>, 13=<im_col>, 14=<low_res_im_start>
        provider.image_structural_token_ids = (10, 11, 12, 13, 14)
        provider.low_res_im_start_id = 14
        provider.per_image_layout = True
        # Two complete Molmo2 image blocks placed back-to-back with no text separator:
        # img1 = [14, 12, 11, 10, 12, 13, 11], img2 = [14, 12, 11, 10, 12, 13, 11].
        # <im_start> (10) inside each image MUST NOT split low-res from high-res, while
        # <low_res_im_start> (14) at the start of img2 MUST start span 2.
        img = [14, 12, 11, 10, 12, 13, 11]
        ids = torch.tensor([[2, *img, *img, 5]])
        span_ids = provider._image_span_ids(ids)
        assert span_ids.tolist() == [[0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0]]
        or_mask = provider._or_mask_from_span_ids(span_ids)[0, 0]
        assert bool(or_mask[1, 7]) and bool(or_mask[7, 1])  # low-res <-> high-res within img1
        assert bool(or_mask[8, 14]) and bool(or_mask[14, 8])  # low-res <-> high-res within img2
        assert not bool(or_mask[7, 8]) and not bool(or_mask[8, 7])  # zero leak img1 <-> img2

    def test_rgba_and_palette_transparency_composite_onto_white(self) -> None:
        from PIL import Image

        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        # Transparent black pixel (0, 0, 0, 0) + opaque black pixel (0, 0, 0, 255).
        rgba = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
        rgba.putpixel((1, 0), (0, 0, 0, 255))
        rgb = OlmoCoreVLMProvider._to_rgb_white_bg(rgba)
        assert rgb.mode == "RGB"
        assert rgb.getpixel((0, 0)) == (255, 255, 255)
        assert rgb.getpixel((1, 0)) == (0, 0, 0)

        # Palette PNG with transparency index 0.
        pal = Image.new("P", (2, 1))
        pal.putpalette([0, 0, 0, 200, 10, 20] + [0] * (768 - 6))
        pal.putpixel((0, 0), 0)
        pal.putpixel((1, 0), 1)
        pal.info["transparency"] = 0
        pal_rgb = OlmoCoreVLMProvider._to_rgb_white_bg(pal)
        assert pal_rgb.mode == "RGB"
        assert pal_rgb.getpixel((0, 0)) == (255, 255, 255)
        assert pal_rgb.getpixel((1, 0)) == (200, 10, 20)


class TestDocumentPrompt:
    """Document prompts are [EOS] + image tokens + plain text turns, no chat template."""

    def _provider(self):
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.tokenizer = FakeTokenizer()
        provider.prompt_format = "document"
        return provider

    def test_layout(self) -> None:
        provider = self._provider()
        request = LMRequest(request_type=RequestType.CHAT, prompt="Prompt")
        assert provider._document_ids(request, [90, 91]) == [2, 90, 91, 10, 11]
        assert provider._document_ids(request, []) == [2, 10, 11]

    def test_later_turns_follow_a_space(self) -> None:
        provider = self._provider()
        request = LMRequest(
            request_type=RequestType.CHAT,
            prompt="!",
            messages=({"role": "system", "content": "Other"},),
        )
        # "Other" first and unchanged, then " !" with its separating space.
        assert provider._document_ids(request, [90]) == [2, 90, 12, 13, 6]

    def test_text_only_request_uses_the_document_layout(self) -> None:
        provider = self._provider()
        request = LMRequest(request_type=RequestType.CHAT, prompt="Prompt")
        token_ids, images, pooling = provider._encode_request(request)
        assert token_ids == [2, 10, 11]
        assert images is None and pooling is None

    def test_multi_image_document_layout_inserts_image_headers(self, monkeypatch) -> None:
        from PIL import Image

        provider = self._provider()
        provider.tokenizer.vocab["Image 1"] = [71]
        provider.tokenizer.vocab["Image 2"] = [72]
        monkeypatch.setattr(
            provider,
            "_preprocess_images",
            lambda imgs: ("img_t", "pool_t", [[90, 91] for _ in imgs]),
        )
        img = Image.new("RGB", (4, 4))

        # Single image: no "Image 1" prefix, matching OLMo-core `_multi_image_prefix_ids`.
        single_req = LMRequest(request_type=RequestType.CHAT, prompt="Prompt", images=(img,))
        single_ids, _, _ = provider._encode_request(single_req)
        assert single_ids == [2, 90, 91, 10, 11]

        # Multi-image: prepend "Image 1", "Image 2" before each image block.
        multi_req = LMRequest(request_type=RequestType.CHAT, prompt="Prompt", images=(img, img))
        multi_ids, _, _ = provider._encode_request(multi_req)
        assert multi_ids == [2, 71, 90, 91, 72, 90, 91, 10, 11]


class _CausalSumLm:
    """Causal fake LM: the next token is (sum of the row's tokens so far) % vocab.

    Pad slots to the right of a row's last token would change the sum if any position
    looked ahead, so right-padded batches must reproduce single-row decoding exactly.
    """

    def __init__(self, torch, vocab_size: int = 32) -> None:
        self._torch = torch
        self.vocab_size = vocab_size
        self.embeddings = SimpleNamespace(
            weight=torch.arange(vocab_size, dtype=torch.float32)[:, None], padding_idx=None
        )
        self.embed_scale = None
        self.embedding_norm = None
        self.calls: list[tuple[int, ...]] = []

    def __call__(self, ids, input_embeddings=None, logits_to_keep=0):
        torch = self._torch
        self.calls.append(tuple(ids.shape))
        sums = input_embeddings[..., 0].cumsum(dim=1).long() % self.vocab_size
        logits = torch.nn.functional.one_hot(sums, self.vocab_size).float()
        return logits.gather(1, logits_to_keep[..., None].expand(-1, -1, self.vocab_size))


class TestUncachedBatchedDecode:
    """Right-padded uncached batches decode every row exactly as it decodes alone."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def _provider(self):
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
        provider.tokenizer = FakeTokenizer()
        provider.device = self.torch.device("cpu")
        provider.model = SimpleNamespace(lm=_CausalSumLm(self.torch))
        provider._first_extra_token_id = 32
        provider.stop_token_ids = frozenset({2})
        provider.image_patch_token_id = 31
        provider.per_image_layout = False
        return provider

    def test_batch_matches_single_rows(self) -> None:
        provider = self._provider()
        params = SamplingParams(temperature=0.0, max_tokens=6)
        entries = [
            ([5, 7, 9], None, None, 6),
            ([3], None, None, 4),
            ([8, 8, 8, 8, 1], None, None, 6),
        ]
        batched = provider._decode_batch_uncached(entries, params)
        single = [provider._decode_batch_uncached([entry], params)[0] for entry in entries]
        assert batched == single
        for row, (_, _, _, budget) in zip(batched, entries, strict=True):
            assert len(row) == budget or row[-1] == 2  # budget or stop token ends each row

    def test_finished_rows_leave_the_batch(self) -> None:
        provider = self._provider()
        params = SamplingParams(temperature=0.0, max_tokens=3)
        provider._decode_batch_uncached([([5], None, None, 1), ([7], None, None, 3)], params)
        # First step runs both rows; later steps only the unfinished one.
        assert [shape[0] for shape in provider.model.lm.calls] == [2, 1, 1]


class TestMoePermutationFallback:
    """The torch MoE permutation fallback groups by expert and merges back exactly."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def test_round_trip_matches_naive_routing(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        torch = self.torch
        gen = torch.Generator().manual_seed(0)
        tokens, top_k, hidden, experts = 7, 3, 5, 4
        inp = torch.randn(tokens, hidden, generator=gen)
        routing = torch.stack(
            [torch.randperm(experts, generator=gen)[:top_k] for _ in range(tokens)]
        )
        probs = torch.rand(tokens, top_k, generator=gen)
        scale = torch.arange(1, experts + 1, dtype=torch.float32)

        permuted, row_id_map = moe_fallback.moe_permute(inp, routing, num_out_tokens=-1)
        expert_of_row = routing.reshape(-1)[row_id_map]
        assert torch.equal(expert_of_row, expert_of_row.sort().values)  # grouped by expert
        out = moe_fallback.moe_unpermute(
            permuted * scale[expert_of_row][:, None],
            row_id_map,
            restore_shape=inp.shape,
            merging_probs=probs,
        )
        expected = torch.zeros_like(inp)
        for t in range(tokens):
            for k in range(top_k):
                expected[t] += probs[t, k] * scale[routing[t, k]] * inp[t]
        assert torch.allclose(out, expected, atol=1e-6)

    def test_installs_only_without_transformer_engine(self, monkeypatch) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        fake = SimpleNamespace(moe_permute=None, moe_unpermute=None)
        monkeypatch.setitem(sys.modules, "olmo_core.nn.moe.utils", fake)
        assert moe_fallback.install_torch_moe_permutation()
        assert fake.moe_permute is moe_fallback.moe_permute
        # A second call (or TransformerEngine being present) leaves the hooks alone.
        assert not moe_fallback.install_torch_moe_permutation()


def test_grouped_mm_loop_matches_per_group_matmul():
    import torch

    from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

    torch.manual_seed(0)
    a = torch.randn(9, 4)
    b = torch.randn(3, 4, 5)
    offs = torch.tensor([2, 2, 7], dtype=torch.int32)  # group 1 empty, rows 7-8 padding
    out = moe_fallback.grouped_mm_loop(a, b, offs=offs)
    expected = torch.cat([a[:2] @ b[0], a[2:7] @ b[2], torch.zeros(2, 5)])
    torch.testing.assert_close(out, expected)


def test_grouped_mm_padded_matches_loop_across_buckets_and_chunks():
    import torch

    from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

    torch.manual_seed(42)
    sizes = [0, 1, 1, 2, 3, 4, 0, 5, 7, 8, 9, 15, 0, 16, 17, 3]
    total = sum(sizes) + 5  # trailing padding rows past offs[-1]
    offs = torch.tensor(sizes, dtype=torch.int32).cumsum(0)
    a = torch.randn(total, 12, dtype=torch.bfloat16)
    b = torch.randn(len(sizes), 12, 16, dtype=torch.bfloat16)
    expected = moe_fallback.grouped_mm_loop(a, b, offs=offs)
    out = moe_fallback.grouped_mm_padded(a, b, offs=offs)
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)
    # Force multi-chunk execution inside buckets
    out_chunked = moe_fallback.grouped_mm_padded(a, b, offs=offs, max_chunk_bytes=512)
    torch.testing.assert_close(out_chunked, expected, atol=0.0, rtol=0.0)
    # All-empty groups
    zero_offs = torch.zeros(len(sizes), dtype=torch.int32)
    out_zero = moe_fallback.grouped_mm_padded(a, b, offs=zero_offs)
    assert torch.equal(out_zero, torch.zeros(total, 16, dtype=torch.bfloat16))


def test_moe_unpermute_slot_loop_matches_vectorized():
    import torch

    from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

    torch.manual_seed(7)
    num_tokens, top_k, hidden = 19, 8, 16
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    routing = torch.randint(0, 12, (num_tokens, top_k))
    probs = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)
    for num_out in (-1, num_tokens * top_k - 7):
        perm, rid = moe_fallback.moe_permute(x, routing, num_out_tokens=num_out)
        # Apply per-row transform so each slot contributes distinct values
        perm = perm * torch.linspace(0.5, 1.5, perm.shape[0], dtype=perm.dtype).unsqueeze(-1)
        ref = moe_fallback.moe_unpermute(
            perm,
            rid,
            restore_shape=(num_tokens, hidden),
            merging_probs=probs,
            _slot_loop_threshold=10**9,
        )
        got = moe_fallback.moe_unpermute(
            perm,
            rid,
            restore_shape=(num_tokens, hidden),
            merging_probs=probs,
            _slot_loop_threshold=0,
        )
        torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-3)


def _reference_swiglu_valid_prefix(x, num_elements, *, start=None, out=None):
    """OLMo-core's ``swiglu_valid_prefix`` semantics, including its ``row < rows`` mask."""
    import torch.nn.functional as F

    hidden = x.shape[1] // 2
    if out is None:
        out = x.new_empty((x.shape[0], hidden))
    begin = 0 if start is None else int(start)
    end = min(begin + int(num_elements), x.shape[0])
    if end > begin:
        out[begin:end] = x[begin:end, :hidden] * F.silu(x[begin:end, hidden:])
    return out


def _start_value(kind, value):
    import torch

    if kind == "none":
        return None
    if kind == "int":
        return value
    return torch.tensor(value, dtype=torch.int32 if kind == "t32" else torch.int64)


class TestSwigluRowBuckets:
    @pytest.mark.parametrize(
        "rows,window",
        [
            (1, 16384),
            (16384, 16384),
            (16385, 16384),
            (32767, 16384),
            (32768, 32768),
            (310528, 262144),  # 16 rows x span 1213 x top-16
            (524288, 524288),
            (1046784, 524288),
            (2**20 + 1, 524288),
            (16 * 9000 * 16, 524288),
        ],
    )
    def test_window_rows(self, rows, window) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        assert moe_fallback.swiglu_window_rows(rows, 2048) == window

    def test_window_rows_bounded_and_int32_safe(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        windows = {moe_fallback.swiglu_window_rows(r, 2048) for r in range(1, 3_000_000, 257)}
        assert windows == {2**k for k in range(14, 20)}
        assert max(windows) * 2048 <= 2**31 - 1
        assert moe_fallback.swiglu_window_rows(10, 2**20) == 1024  # int32 cap below min_rows

    @pytest.mark.parametrize("rows", [1, 2, 3, 5, 8, 9, 13, 16, 17, 23, 31, 40])
    @pytest.mark.parametrize(
        "start_kind,start,count",
        [
            ("none", 0, 10**6),  # whole input; count past the end is masked like the kernel
            ("none", 0, 7),
            ("none", 0, 0),
            ("int", 3, 5),
            ("t32", 1, 11),
            ("t64", 6, 2),
            ("t64", 9, 10**6),
            ("int", 50, 4),  # starts past the input: nothing to do
        ],
    )
    @pytest.mark.parametrize("with_out", [True, False])
    def test_bucketed_matches_single_call(self, rows, start_kind, start, count, with_out) -> None:
        import functools

        import torch

        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        width, max_elements, min_rows = 8, 8 * 8 + 3, 2  # windows of 2, 4 or 8 rows
        torch.manual_seed(rows)
        x = torch.randn(rows, width)
        x[:, 0] = torch.arange(rows, dtype=x.dtype)  # row ids, to check each row runs once
        num = torch.tensor(count)
        st = _start_value(start_kind, start)
        sentinel = torch.full((rows, width // 2), -7.0)
        expected = _reference_swiglu_valid_prefix(x, num, start=st, out=sentinel.clone())
        launches, processed = [], []

        def kernel(x, num_elements, *, start, out, **kw):
            assert x.shape[0] * x.shape[1] <= max_elements, "launch would overflow int32"
            assert out is not None and out.shape == (x.shape[0], width // 2)
            launches.append(x.shape[0])
            lo = int(start)
            hi = min(lo + int(num_elements), x.shape[0])
            processed.extend(int(i) for i in x[lo:hi, 0].tolist())
            return _reference_swiglu_valid_prefix(x, num_elements, start=start, out=out, **kw)

        call = functools.partial(
            moe_fallback.swiglu_valid_prefix_bucketed,
            kernel,
            x,
            num,
            start=st,
            min_rows=min_rows,
            max_elements=max_elements,
        )
        out = call(out=sentinel.clone()) if with_out else call()
        lo = min(start, rows)
        hi = min(start + count, rows)
        assert sorted(processed) == list(range(lo, hi))  # every valid row exactly once
        assert set(launches) <= {2, 4, 8}
        assert out.shape == (rows, width // 2)
        if with_out:
            assert torch.equal(out, expected)  # bitwise, including untouched rows
        else:
            assert torch.equal(out[lo:hi], expected[lo:hi])

    def test_install_wraps_routed_experts_once(self, monkeypatch) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        original = object()
        fake = SimpleNamespace(swiglu_valid_prefix=original)
        monkeypatch.setitem(sys.modules, "olmo_core.nn.moe.v2.routed_experts", fake)
        assert moe_fallback.install_swiglu_row_buckets()
        assert fake.swiglu_valid_prefix.func is moe_fallback.swiglu_valid_prefix_bucketed
        assert fake.swiglu_valid_prefix.args == (original,)
        assert not moe_fallback.install_swiglu_row_buckets()

    def test_real_kernel_bitwise_and_bounded_compiles(self) -> None:
        """GPU: bitwise equal to one unwrapped launch for many row counts, few compiles."""
        import torch

        if not torch.cuda.is_available():
            pytest.skip("needs a CUDA device")
        swiglu = pytest.importorskip("olmo_core.kernels.swiglu")
        from triton import knobs

        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        compiled: list[int] = []  # ``rows`` of each kernel the wrapper compiled
        counting = [False]
        previous = knobs.runtime.jit_post_compile_hook

        def hook(key, repr, fn, compile, **kwargs):
            if counting[0] and fn.name.endswith("_swiglu_valid_prefix_kernel"):
                names = [p.name for p in fn.jit_function.params]
                constants = {names[k[0]]: v for k, v in compile["constants"].items()}
                compiled.append(constants["rows"])

        def bucketed(*args, **kwargs):
            counting[0] = True
            try:
                return moe_fallback.swiglu_valid_prefix_bucketed(*args, **kwargs)
            finally:
                counting[0] = False

        knobs.runtime.jit_post_compile_hook = hook
        try:
            torch.manual_seed(0)
            big = torch.randn(2**20 + 3, 2048, device="cuda", dtype=torch.bfloat16)
            row_counts = [1, 15, 16383, 16384, 16385, 40000, 65536, 100003, 310528, 310784]
            row_counts += [524287, 524288, 524289, 1046784, 2**20 - 1]
            for rows in row_counts:
                x = big[:rows]
                for start, count in [(None, rows), (None, rows - rows // 3), (rows // 5, rows)]:
                    n = torch.tensor(count, device="cuda")
                    st = None if start is None else torch.tensor(start, device="cuda")
                    expected = swiglu.swiglu_valid_prefix(
                        x, n, start=st, out=torch.full((rows, 1024), -7.0, device="cuda").to(x)
                    )
                    got = bucketed(
                        swiglu.swiglu_valid_prefix,
                        x,
                        n,
                        start=st,
                        out=torch.full((rows, 1024), -7.0, device="cuda").to(x),
                    )
                    assert torch.equal(got, expected), (rows, start, count)
            # Past the int32 limit the wrapper still runs (the unwrapped kernel would crash).
            n = torch.tensor(big.shape[0], device="cuda")
            out = bucketed(swiglu.swiglu_valid_prefix, big, n)
            tail = big[-4096:]
            assert torch.equal(
                out[-4096:], swiglu.swiglu_valid_prefix(tail, torch.tensor(4096, device="cuda"))
            )
            for rows in range(16000, 1_100_000, 4099):  # decode-like growth
                bucketed(swiglu.swiglu_valid_prefix, big[:rows], torch.tensor(rows, device="cuda"))
            torch.cuda.synchronize()
            # One compile per power-of-two window at most, over ~300 distinct row counts.
            assert set(compiled) <= {2**k for k in range(14, 20)}
            assert len(compiled) == len(set(compiled))
        finally:
            knobs.runtime.jit_post_compile_hook = previous


def _fake_autotuned_kernel(src, keys):
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((grid, args, kwargs)) or "launched"

    kernel = Kernel()
    kernel.fn = SimpleNamespace(keys=keys, fn=SimpleNamespace(src=src))
    kernel.launches = launches
    return kernel


_CONV_SRC = """def kernel(x, y, D: tl.constexpr, NB: tl.constexpr):
    i = tl.program_id(0)
    tl.store(y + i, tl.load(x + i) * D)
"""


class TestConv1dAutotuneBuckets:
    def test_key_only_detection(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        assert moe_fallback._autotune_key_only(_fake_autotuned_kernel(_CONV_SRC, ["D", "NB"]), "NB")
        reads_nb = _CONV_SRC.replace("* D)", "* NB)")
        assert not moe_fallback._autotune_key_only(
            _fake_autotuned_kernel(reads_nb, ["D", "NB"]), "NB"
        )
        assert not moe_fallback._autotune_key_only(_fake_autotuned_kernel(_CONV_SRC, ["D"]), "NB")
        assert not moe_fallback._autotune_key_only(_fake_autotuned_kernel(_CONV_SRC, ["D"]), "D")

    @pytest.mark.parametrize("nb,bucket", [(1, 1), (2, 2), (3, 4), (19, 32), (64, 64), (65, 128)])
    def test_proxy_rounds_nb_only(self, monkeypatch, nb, bucket) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        kernel = _fake_autotuned_kernel(_CONV_SRC, ["D", "W", "NB"])
        fake_ops = SimpleNamespace(causal_conv1d_fwd_kernel=kernel)
        monkeypatch.setitem(sys.modules, "fla.modules.conv.triton.ops", fake_ops)
        assert moe_fallback.install_conv1d_autotune_buckets()
        assert not moe_fallback.install_conv1d_autotune_buckets()
        proxy = fake_ops.causal_conv1d_fwd_kernel
        assert proxy.launches is kernel.launches  # attributes pass through
        assert proxy["grid"]("x", D=4096, W=4, NB=nb, T=1213) == "launched"
        assert kernel.launches == [("grid", ("x",), {"D": 4096, "W": 4, "NB": bucket, "T": 1213})]

    def test_install_skips_kernel_reading_nb(self, monkeypatch) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        kernel = _fake_autotuned_kernel(_CONV_SRC.replace("* D)", "* NB)"), ["D", "NB"])
        fake_ops = SimpleNamespace(causal_conv1d_fwd_kernel=kernel)
        monkeypatch.setitem(sys.modules, "fla.modules.conv.triton.ops", fake_ops)
        assert not moe_fallback.install_conv1d_autotune_buckets()
        assert fake_ops.causal_conv1d_fwd_kernel is kernel

    def test_real_conv_bitwise(self, monkeypatch) -> None:
        """GPU: fla's short convolution is bitwise unchanged under the bucketed key."""
        import torch

        if not torch.cuda.is_available():
            pytest.skip("needs a CUDA device")
        ops = pytest.importorskip("fla.modules.conv.triton.ops")
        from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

        original = ops.causal_conv1d_fwd_kernel
        torch.manual_seed(0)
        weight = torch.randn(4096, 4, device="cuda", dtype=torch.bfloat16)
        cases = [(1, 997), (2, 1213), (16, 1213), (16, 1217), (16, 1300), (7, 3999), (16, 4100)]
        expected = {}
        for b, t in cases:
            x = torch.randn(b, t, 4096, device="cuda", dtype=torch.bfloat16)
            expected[b, t] = (x, ops.causal_conv1d_fwd(x, weight, None, None, activation="silu"))
        monkeypatch.setattr(ops, "causal_conv1d_fwd_kernel", original)
        assert moe_fallback.install_conv1d_autotune_buckets()
        for (b, t), (x, y) in expected.items():
            got = ops.causal_conv1d_fwd(x, weight, None, None, activation="silu")
            y = y[0] if isinstance(y, tuple) else y
            got = got[0] if isinstance(got, tuple) else got
            assert torch.equal(got, y), (b, t)


class TestCachedDecodeState:
    """Pieces of the cached decode for recurrent (Kimi Delta Attention) blocks."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def test_causal_conv_tail_matches_the_full_causal_convolution(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import cache

        torch = self.torch
        torch.manual_seed(0)
        channels, kernel, length = 6, 4, 11
        conv = torch.nn.Conv1d(
            channels, channels, kernel, groups=channels, bias=False, padding=kernel - 1
        )
        conv.hidden_size, conv.activation = channels, "silu"
        x = torch.randn(3, length, channels)
        full = torch.nn.functional.silu(conv(x.transpose(1, 2))[..., :length].transpose(1, 2))
        # Decode one position at a time from the previous kernel - 1 inputs (zeros at the start).
        history = torch.zeros(3, kernel - 1, channels)
        for position in range(length):
            window = torch.cat([history, x[:, position : position + 1]], dim=1)
            step = cache.causal_conv_tail(conv, window, 1)
            assert torch.allclose(step[:, 0], full[:, position], atol=1e-6)
            history = window[:, -(kernel - 1) :]
        # Several positions at once.
        window = torch.cat([x[:, 2:5], x[:, 5:9]], dim=1)
        assert torch.allclose(cache.causal_conv_tail(conv, window, 4), full[:, 5:9], atol=1e-6)

    def test_cached_scalable_softmax_counts_visible_tokens_from_the_cache(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import cache

        torch = self.torch

        class Base:
            scalable_softmax = True
            kv_cache_manager = None

            def _apply_scalable_softmax(self, q, cu_doc_lens):
                visible = torch.arange(1, q.shape[1] + 1)[None, :].expand(q.shape[0], -1)
                scale = visible.log().to(q.dtype).unsqueeze(-1) * self.ssmax_scale.view(1, 1, -1)
                return q * scale.unsqueeze(-1)

        module = cache._cached_attention_class(Base)()
        module.ssmax_scale = torch.tensor([0.5, 2.0])
        torch.manual_seed(0)
        q = torch.randn(2, 7, 2, 3)  # (rows, positions, heads, dim): one full forward
        full = module._apply_scalable_softmax(q, None)
        # The same queries through a cache: rows right-aligned, row 1 two tokens shorter.
        leftpad = torch.tensor([0, 2])
        module.kv_cache_manager = SimpleNamespace(
            _position_mirror=0, _has_leftpad=True, cache_leftpad=leftpad
        )
        prefill = module._apply_scalable_softmax(q[:, :5], None)
        assert torch.allclose(prefill[0], full[0, :5])
        assert torch.allclose(prefill[1, 2:], q[1, 2:5] / q[1, :3] * full[1, :3])
        module.kv_cache_manager._position_mirror = 5
        step = module._apply_scalable_softmax(q[:, 5:6], None)
        assert torch.allclose(step[0], full[0, 5:6])  # sixth visible token
        assert torch.allclose(step[1], q[1, 5:6] / q[1, 3:4] * full[1, 3:4])  # fourth

        # Bidirectional image span during prefill lifts every span token to span-end length.
        module.kv_cache_manager._position_mirror = 0
        ones = torch.ones(2, 5, 2, 3)
        # Row 0 (pad=0): image span at [1..3] -> visible [1, 4, 4, 4, 5]
        # Row 1 (pad=2): real tokens at [2..4], image span at [2..3] -> visible [1, 1, 2, 2, 3]
        span = torch.tensor([[0, 1, 1, 1, 0], [0, 0, 1, 1, 0]])
        out = module._apply_scalable_softmax(ones, None, image_span_ids=span)
        assert torch.allclose(out[0, :, 0, 0], torch.tensor([1.0, 4.0, 4.0, 4.0, 5.0]).log() * 0.5)
        assert torch.allclose(out[1, 2:, 0, 0], torch.tensor([2.0, 2.0, 3.0]).log() * 0.5)

        # Explicit position_ids (clamped at the pad) give the same counts as the cache slots.
        module.kv_cache_manager._position_mirror = 0
        position_ids = (torch.arange(5)[None, :] - leftpad[:, None]).clamp_min(0)
        by_position = module._apply_scalable_softmax(q[:, :5], None, position_ids=position_ids)
        assert torch.allclose(by_position[0], prefill[0])
        assert torch.allclose(by_position[1, 2:], prefill[1, 2:])
        module.kv_cache_manager._position_mirror = 99  # position_ids win over the cache slot
        step_ids = torch.tensor([[5], [3]])
        assert torch.allclose(
            module._apply_scalable_softmax(q[:, 5:6], None, position_ids=step_ids, start_pos=5),
            step,
        )

    def test_cached_scalable_softmax_passes_the_builds_own_kwargs_through_uncached(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import cache

        seen = []

        class Base:
            scalable_softmax = True
            kv_cache_manager = None

            def _apply_scalable_softmax(self, q, cu_doc_lens, position_ids=None, start_pos=None):
                seen.append((cu_doc_lens, position_ids, start_pos))
                return q

        module = cache._cached_attention_class(Base)()
        assert module._apply_scalable_softmax("q", None, position_ids="p", start_pos=3) == "q"
        assert seen == [(None, "p", 3)]

    def test_cached_scalable_softmax_forwards_image_span_ids_position_ids_and_start_pos(
        self,
    ) -> None:
        import inspect

        from olmo_eval.inference.providers.olmo_core_vlm import cache

        torch = self.torch
        seen: list[tuple[Any, Any, Any, Any]] = []

        class Base:
            scalable_softmax = True
            kv_cache_manager = None

            def _apply_scalable_softmax(
                self, q, cu_doc_lens, *, position_ids=None, image_span_ids=None, start_pos=None
            ):
                seen.append((cu_doc_lens, position_ids, image_span_ids, start_pos))
                return q

        cached_cls = cache._cached_attention_class(Base)
        params = inspect.signature(cached_cls._apply_scalable_softmax).parameters
        assert "image_span_ids" in params
        assert "position_ids" in params

        module = cached_cls()
        module.ssmax_scale = torch.tensor([0.5, 2.0])
        assert (
            module._apply_scalable_softmax(
                "q", None, position_ids="p", image_span_ids="s", start_pos=7
            )
            == "q"
        )
        assert seen == [(None, "p", "s", 7)]

        # Cached path with explicit position_ids + image_span_ids + start_pos all supplied.
        leftpad = torch.tensor([0, 2])
        module.kv_cache_manager = SimpleNamespace(
            _position_mirror=0, _has_leftpad=True, cache_leftpad=leftpad
        )
        ones = torch.ones(2, 5, 2, 3)
        position_ids = (torch.arange(5)[None, :] - leftpad[:, None]).clamp_min(0)
        span = torch.tensor([[0, 1, 1, 1, 0], [0, 0, 1, 1, 0]])
        out = module._apply_scalable_softmax(
            ones, None, position_ids=position_ids, image_span_ids=span, start_pos=0
        )
        assert torch.allclose(out[0, :, 0, 0], torch.tensor([1.0, 4.0, 4.0, 4.0, 5.0]).log() * 0.5)
        assert torch.allclose(out[1, 2:, 0, 0], torch.tensor([2.0, 2.0, 3.0]).log() * 0.5)

    def test_lm_accepts_image_span_ids_before_and_after_cached_attention_patching(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import cache
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        class KimiDeltaAttention:
            def forward(self, x, cu_doc_lens=None, **kwargs):
                return x

        class NewAttention:
            scalable_softmax = True
            kv_cache_manager = None

            def forward(self, x, position_ids=None, image_span_ids=None):
                return x

            def _apply_scalable_softmax(
                self, q, cu_doc_lens, *, position_ids=None, image_span_ids=None
            ):
                return q

        class NewSsmaxOnlyAttention:
            scalable_softmax = True
            kv_cache_manager = None

            def _apply_scalable_softmax(
                self, q, cu_doc_lens, *, position_ids=None, image_span_ids=None
            ):
                return q

        class OldAttention998:
            scalable_softmax = True
            kv_cache_manager = None

            def forward(self, x, position_ids=None):
                return x

            def _apply_scalable_softmax(self, q, cu_doc_lens, position_ids=None, start_pos=None):
                return q

        class OldLegacyAttention:
            scalable_softmax = True
            kv_cache_manager = None

            def _apply_scalable_softmax(self, q, cu_doc_lens):
                return q

        def _check(attn_cls: type, *, patch: bool, per_image_layout: bool = True) -> bool:
            attn = attn_cls()
            if patch:
                attn.__class__ = cache._cached_attention_class(attn_cls)
            prov = object.__new__(OlmoCoreVLMProvider)
            prov.per_image_layout = per_image_layout
            prov.model = SimpleNamespace(
                lm=SimpleNamespace(
                    blocks={
                        "0": SimpleNamespace(attention=KimiDeltaAttention()),
                        "1": SimpleNamespace(attention=attn),
                    }
                )
            )
            return prov._lm_accepts_image_span_ids()

        # Supports image_span_ids: True both before and after CachedAttention patching.
        assert _check(NewAttention, patch=False) is True
        assert _check(NewAttention, patch=True) is True
        assert _check(NewSsmaxOnlyAttention, patch=False) is True
        assert _check(NewSsmaxOnlyAttention, patch=True) is True
        # Disabled when checkpoint doesn't use per_image_layout.
        assert _check(NewAttention, patch=True, per_image_layout=False) is False

        # Older OLMo-core builds without image_span_ids: False both before and after patching.
        assert _check(OldAttention998, patch=False) is False
        assert _check(OldAttention998, patch=True) is False
        assert _check(OldLegacyAttention, patch=False) is False
        assert _check(OldLegacyAttention, patch=True) is False

    def test_generate_chunk_oom_safe_splits_and_recovers(self) -> None:
        torch = self.torch
        from olmo_eval.common.types import LMOutput, SamplingParams
        from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

        seen_sizes: list[int] = []
        prov = object.__new__(OlmoCoreVLMProvider)
        prov.model = SimpleNamespace(lm=SimpleNamespace(blocks={}))

        def fake_chunk(reqs, params):
            seen_sizes.append(len(reqs))
            if len(reqs) > 2:
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            return [[LMOutput(text=f"out-{r.prompt}")] for r in reqs]

        prov._generate_chunk = fake_chunk
        reqs = [SimpleNamespace(prompt=str(i)) for i in range(5)]
        params = SamplingParams(max_tokens=4, do_sample=False, temperature=0.0)
        got = prov._generate_chunk_oom_safe(reqs, params)
        assert seen_sizes == [5, 2, 3, 1, 2]
        assert [out[0].text for out in got] == [f"out-{i}" for i in range(5)]

        # Single-row OOM propagates rather than looping indefinitely.
        def always_oom(reqs, params):
            raise torch.cuda.OutOfMemoryError("single-row OOM")

        prov._generate_chunk = always_oom
        with pytest.raises(torch.cuda.OutOfMemoryError):
            prov._generate_chunk_oom_safe([reqs[0]], params)

    def test_native_recurrent_cache_is_preferred_over_the_restated_forward(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import cache

        torch = self.torch
        calls = []

        class KimiDeltaAttention(torch.nn.Module):
            cp_enabled = False

            def init_recurrent_cache(self, batch_size, leftpad=None):
                calls.append(("init", batch_size, None if leftpad is None else leftpad.tolist()))

            def free_recurrent_cache(self):
                calls.append(("free",))

        kda = KimiDeltaAttention()
        model = SimpleNamespace(lm=SimpleNamespace(blocks={"0": SimpleNamespace(attention=kda)}))
        assert cache.enable_kv_cache(model)
        assert type(kda) is KimiDeltaAttention  # used as it is, no restated subclass
        cache.prepare_kv_caches(model, 2, 16, leftpad=torch.tensor([0, 3]))
        cache.prepare_kv_caches(model, 2, 16, leftpad=torch.tensor([0, 0]))
        cache.free_kv_caches(model)
        assert calls == [("init", 2, [0, 3]), ("init", 2, None), ("free",)]
        assert not hasattr(kda, "_decode")

    def _running_sum_modules(self):
        """A toy recurrent mixer (a running sum of a projection) and two cached versions of it:
        one that keeps its state between forwards and one that forgets it."""
        torch = self.torch

        class RunningSum(torch.nn.Module):
            d_model = 4
            _decode = None

            def __init__(self):
                super().__init__()
                self.w_q = torch.nn.Linear(4, 4, bias=False)

            def forward(self, x, **kwargs):
                return self.w_q(x).cumsum(dim=1)

        class KeepsState(RunningSum):
            keeps = True

            def forward(self, x, **kwargs):
                decode = self._decode
                if decode is None:
                    return super().forward(x, **kwargs)
                y = self.w_q(x)
                if decode.state is None:
                    pad = torch.arange(x.shape[1])[None, :] < decode.leftpad[:, None]
                    y = y.masked_fill(pad[:, :, None], 0.0)
                    decode.state = torch.zeros_like(y[:, :1])
                out = y.cumsum(dim=1) + (decode.state if self.keeps else 0.0)
                decode.state = out[:, -1:]
                return out

        class ForgetsState(KeepsState):
            keeps = False

        return RunningSum, KeepsState, ForgetsState

    def test_state_decoding_error_separates_a_kept_state_from_a_lost_one(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import cache

        self.torch.manual_seed(0)
        _, keeps_state, forgets_state = self._running_sum_modules()
        module = keeps_state()
        assert cache.kda_state_decoding_error(module) < 1e-5
        assert module._decode is None
        assert cache.kda_state_decoding_error(forgets_state()) > cache._KDA_DECODE_TOLERANCE

    def test_a_cached_class_is_trusted_only_when_it_reproduces_the_module(self) -> None:
        from olmo_eval.inference.providers.olmo_core_vlm import cache

        self.torch.manual_seed(0)
        running_sum, keeps_state, forgets_state = self._running_sum_modules()
        module = running_sum()
        assert cache._kda_decodes_from_state(module, keeps_state)
        assert not cache._kda_decodes_from_state(module, forgets_state)
        assert type(module) is running_sum

        class Raises(running_sum):
            def forward(self, x, **kwargs):
                raise TypeError("the module's forward changed")

        assert not cache._kda_decodes_from_state(module, Raises)
        assert type(module) is running_sum

    def test_kimi_delta_attention_decodes_from_state_like_its_full_forward(self) -> None:
        torch = self.torch
        kda_module = pytest.importorskip("olmo_core.nn.attention.kda")
        if not torch.cuda.is_available():
            pytest.skip("the Kimi Delta Attention kernels need a GPU")
        from olmo_eval.inference.providers.olmo_core_vlm import cache

        torch.manual_seed(0)
        try:
            kda = kda_module.KimiDeltaAttention(d_model=64, n_heads=4, init_device="cuda")
        except RuntimeError as error:  # flash-linear-attention is not installed
            pytest.skip(str(error))
        kda.eval()
        kda.__class__ = cache._cached_kda_class()
        assert cache.kda_state_decoding_error(kda) < 1e-3
        # A prefill shorter than the convolution's history, and steps across a kernel chunk.
        assert cache.kda_state_decoding_error(kda, length=70, pad=67, steps=2) < 1e-3

    def test_compact_kv_caches_drops_finished_rows_identically(self) -> None:
        from types import SimpleNamespace

        torch = self.torch
        from olmo_core.nn.attention.kv_cache import KVCacheManager

        from olmo_eval.inference.providers.olmo_core_vlm import cache

        # Verify compact_kv_caches slices softmax KVCacheManager, restated KDA _decode,
        # and OLMo-core native KDARecurrentCache.
        mgr = KVCacheManager(
            batch_size=6, max_seq_len=16, num_kv_heads=2, head_dim=4, device=torch.device("cpu")
        )
        torch.manual_seed(7)
        k_orig = torch.randn_like(mgr.k_cache)
        v_orig = torch.randn_like(mgr.v_cache)
        lp_orig = torch.tensor([0, 3, 1, 0, 2, 0], dtype=torch.int32)
        mgr.k_cache.copy_(k_orig)
        mgr.v_cache.copy_(v_orig)
        mgr.cache_leftpad.copy_(lp_orig)
        mgr._has_leftpad = True

        class _FakeAttn:
            kv_cache_manager = mgr

        class KimiDeltaAttention:
            def __init__(self, *, native: bool) -> None:
                if native:
                    self.recurrent_cache = SimpleNamespace(
                        batch_size=6,
                        leftpad=lp_orig.clone(),
                        state=torch.randn(6, 2, 4, 8),
                        q_conv_state=torch.randn(6, 3, 8),
                        k_conv_state=torch.randn(6, 3, 8),
                        v_conv_state=torch.randn(6, 3, 16),
                    )
                else:
                    self._decode = SimpleNamespace(
                        leftpad=lp_orig.clone(),
                        state=torch.randn(6, 2, 4, 8),
                        conv=[torch.randn(6, 3, 8), None, torch.randn(6, 3, 16)],
                    )

        kda_restated = KimiDeltaAttention(native=False)
        state_orig = kda_restated._decode.state.clone()
        conv0_orig = kda_restated._decode.conv[0].clone()
        conv2_orig = kda_restated._decode.conv[2].clone()

        kda_native = KimiDeltaAttention(native=True)
        n_state_orig = kda_native.recurrent_cache.state.clone()
        n_q_orig = kda_native.recurrent_cache.q_conv_state.clone()
        n_k_orig = kda_native.recurrent_cache.k_conv_state.clone()
        n_v_orig = kda_native.recurrent_cache.v_conv_state.clone()

        fake_model = SimpleNamespace(
            lm=SimpleNamespace(
                blocks={
                    "0": SimpleNamespace(attention=_FakeAttn()),
                    "1": SimpleNamespace(attention=kda_restated),
                    "2": SimpleNamespace(attention=kda_native),
                }
            )
        )
        keep = torch.tensor([0, 3, 5], dtype=torch.long)
        cache.compact_kv_caches(fake_model, keep)
        assert mgr._batch_size == 3
        assert mgr.kv_cache_shape == (3, 16, 2, 4)
        assert mgr._has_leftpad is False  # rows 0, 3, 5 all had leftpad=0
        assert torch.equal(mgr.k_cache, k_orig[keep])
        assert torch.equal(mgr.v_cache, v_orig[keep])
        assert torch.equal(mgr.cache_leftpad, lp_orig[keep])
        assert torch.equal(kda_restated._decode.state, state_orig[keep])
        assert torch.equal(kda_restated._decode.conv[0], conv0_orig[keep])
        assert kda_restated._decode.conv[1] is None
        assert torch.equal(kda_restated._decode.conv[2], conv2_orig[keep])
        assert kda_native.recurrent_cache.batch_size == 3
        assert torch.equal(kda_native.recurrent_cache.leftpad, lp_orig[keep])
        assert torch.equal(kda_native.recurrent_cache.state, n_state_orig[keep])
        assert torch.equal(kda_native.recurrent_cache.q_conv_state, n_q_orig[keep])
        assert torch.equal(kda_native.recurrent_cache.k_conv_state, n_k_orig[keep])
        assert torch.equal(kda_native.recurrent_cache.v_conv_state, n_v_orig[keep])

    def test_decode_batch_cached_compaction_matches_single_rows(self) -> None:
        from types import SimpleNamespace

        torch = self.torch
        from olmo_eval.common.types import SamplingParams
        from olmo_eval.inference.providers.olmo_core_vlm.provider import (
            OlmoCoreVLMProvider,
            _PreparedBatch,
        )

        # Deterministic per-row counter LM whose next token depends on the row's own
        # position_ids and native KDA recurrent_cache (so any misaligned compaction breaks).
        eos_id = 99
        row_stop_at = [1, 2, 1, 6, 2, 8]
        seen_batch_sizes: list[int] = []

        class KimiDeltaAttention:
            recurrent_cache = None

            def init_recurrent_cache(self, batch_size: int, leftpad=None):
                self.recurrent_cache = SimpleNamespace(
                    batch_size=batch_size,
                    leftpad=leftpad,
                    state=None,
                    q_conv_state=None,
                    k_conv_state=None,
                    v_conv_state=None,
                )
                return self.recurrent_cache

            def free_recurrent_cache(self):
                self.recurrent_cache = None

        kda_mod = KimiDeltaAttention()

        class _ToyLM:
            blocks = {"0": SimpleNamespace(attention=kda_mod)}

            def __call__(self, ids, *, input_embeddings, position_ids, **kwargs):
                bs, _ = ids.shape
                rc = kda_mod.recurrent_cache
                assert rc is not None and rc.batch_size == bs
                seen_batch_sizes.append(bs)
                if rc.state is None:
                    lp = (
                        rc.leftpad
                        if rc.leftpad is not None
                        else torch.zeros(bs, dtype=torch.int32)
                    )
                    tags = torch.tensor(
                        [int(ids[r, int(lp[r])].item()) for r in range(bs)],
                        dtype=torch.long,
                    )
                    rc.state = tags[:, None]
                    rc.q_conv_state = tags[:, None].clone()
                    rc.k_conv_state = tags[:, None].clone()
                    rc.v_conv_state = tags[:, None].clone()
                else:
                    rc.state = rc.state + 1
                logits = torch.full((bs, 1, 100), -10.0)
                for r in range(bs):
                    step_val = int(rc.state[r, 0].item())
                    orig_row = step_val // 20
                    prog = step_val % 20
                    pos = int(position_ids[r, -1].item())
                    if prog >= row_stop_at[orig_row]:
                        logits[r, 0, eos_id] = 10.0
                    else:
                        tok = (orig_row * 10 + prog + pos) % 90
                        logits[r, 0, tok] = 10.0
                return logits

        prov = object.__new__(OlmoCoreVLMProvider)
        prov.device = torch.device("cpu")
        prov.model = SimpleNamespace(lm=_ToyLM())
        prov.stop_token_ids = frozenset({eos_id})
        prov._first_extra_token_id = 100
        prov.per_image_layout = False
        prov._embed = lambda t: t.float().unsqueeze(-1)

        leftpad = torch.tensor([2, 0, 1, 0, 3, 1], dtype=torch.int32)
        ids = torch.zeros((6, 5), dtype=torch.long)
        for r in range(6):
            ids[r, int(leftpad[r]) :] = r * 20
        pos_ids = (torch.arange(5)[None, :] - leftpad[:, None].long()).clamp_min(0)
        batch = _PreparedBatch(
            ids=ids,
            embeddings=ids.float().unsqueeze(-1),
            or_mask=None,
            image_span_ids=None,
            position_ids=pos_ids,
            leftpad=leftpad,
            budgets=[12] * 6,
        )
        params = SamplingParams(max_tokens=12, do_sample=False, temperature=0.0)
        got = prov._decode_batch_cached(batch, params)
        assert min(seen_batch_sizes) < 6
        assert any(bs <= 2 for bs in seen_batch_sizes)
        for r in range(6):
            lp = int(leftpad[r])
            single_ids = ids[r : r + 1, lp:]
            single_batch = _PreparedBatch(
                ids=single_ids,
                embeddings=single_ids.float().unsqueeze(-1),
                or_mask=None,
                image_span_ids=None,
                position_ids=torch.arange(single_ids.shape[1])[None, :],
                leftpad=torch.zeros(1, dtype=torch.int32),
                budgets=[12],
            )
            expected = prov._decode_batch_cached(single_batch, params)[0]
            assert got[r] == expected, f"row {r}: {got[r]} != {expected}"
