"""Per-image bidirectional attention in the olmo_core_vlm provider.

Hybrid (recurrent + full-attention) OLMo-core models trained with
``MultimodalLMConfig.bidirectional_image_attention`` get an ``or_mask`` over each image span at
prefill. KV-cached decoding must then reproduce the uncached full forward over the prompt plus
the generated tokens (with the same mask): the image tokens are all in the prompt, and the
decode steps add text only.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from olmo_eval.common.types import SamplingParams

torch = pytest.importorskip("torch")
pytest.importorskip("olmo_core.nn.ddp.block")

from olmo_eval.inference.providers.olmo_core_vlm import cache, preprocessing  # noqa: E402
from olmo_eval.inference.providers.olmo_core_vlm.checkpoint import (  # noqa: E402
    MultimodalCheckpointInfo,
)
from olmo_eval.inference.providers.olmo_core_vlm.provider import (  # noqa: E402
    OlmoCoreVLMProvider,
    image_attention_lm_kwargs,
    image_attention_or_mask,
    image_span_ids,
)

_D_MODEL = 16
_VOCAB = 48
_IMAGE_IDS = (40, 41, 42)  # structural image tokens (start, patch, end)
_ATTENTION_LAYERS = (1, 3)


class _PrefixMeanMixer(torch.nn.Module):
    """CPU stand-in for Kimi Delta Attention with OLMo-core's recurrent-cache interface.

    A causal running mean of a projection. Cached prefill skips each row's left pad (as KDA
    packs a row's real tokens), and decode steps update the per-row running sums.
    """

    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.proj = torch.nn.Parameter(torch.randn(_D_MODEL, _D_MODEL, generator=generator) * 0.3)
        self._cache: dict | None = None

    def init_recurrent_cache(self, batch_size: int, leftpad=None) -> None:
        self._cache = {"batch_size": batch_size, "leftpad": leftpad, "sum": None, "count": None}

    def free_recurrent_cache(self) -> None:
        self._cache = None

    def forward(self, x, cu_doc_lens=None, **kwargs):
        del kwargs
        assert cu_doc_lens is None
        y = x.float() @ self.proj
        B, S, _ = y.shape
        if self._cache is None or self._cache["sum"] is None:
            valid = torch.ones(B, S, 1)
            if self._cache is not None and self._cache["leftpad"] is not None:
                leftpad = self._cache["leftpad"].to(torch.long)
                valid = (torch.arange(S)[None, :] >= leftpad[:, None]).float()[..., None]
            sums = (y * valid).cumsum(dim=1)
            counts = valid.cumsum(dim=1)
            out = sums / counts.clamp_min(1) * valid
            if self._cache is not None:
                self._cache["sum"], self._cache["count"] = sums[:, -1], counts[:, -1]
        else:
            assert S == 1
            self._cache["sum"] = self._cache["sum"] + y[:, 0]
            self._cache["count"] = self._cache["count"] + 1
            out = (self._cache["sum"] / self._cache["count"])[:, None]
        return out.to(x.dtype)


def _hybrid_lm():
    from olmo_core.config import DType
    from olmo_core.nn.attention import AttentionBackendName, AttentionConfig, AttentionType
    from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig
    from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
    from olmo_core.nn.lm_head import LMHeadConfig
    from olmo_core.nn.moe.v2.shared_experts import SharedExpertsConfig
    from olmo_core.nn.transformer import (
        OLMoDDPModelConfig,
        TransformerBlockType,
        TransformerType,
    )

    layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=DType.float32)
    block = OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        # NoPE + Scalable-Softmax, as in the full-attention layers of Olmo 3.5 Small.
        sequence_mixer=AttentionConfig(
            name=AttentionType.default,
            n_heads=2,
            n_kv_heads=2,
            bias=False,
            backend=AttentionBackendName.torch,
            scalable_softmax=True,
            dtype=DType.float32,
        ),
        layer_norm=layer_norm,
        routed_experts=None,
        routed_experts_router=None,
        shared_experts=SharedExpertsConfig(
            d_model=_D_MODEL, hidden_size=32, num_experts=1, bias=False, dtype=DType.float32
        ),
        shared_experts_router=None,
    )
    config = OLMoDDPModelConfig(
        name=TransformerType.moe_fused_v2,
        d_model=_D_MODEL,
        vocab_size=_VOCAB,
        n_layers=4,
        lm_head=LMHeadConfig(bias=False, dtype=DType.float32),
        block=block,
        recompute_each_block=False,
        recompute_all_blocks_by_chunk=False,
    )
    torch.manual_seed(0)
    lm = config.build(init_device="cpu")
    lm.init_weights(max_seq_len=64, device=torch.device("cpu"))
    lm.float()  # init_weights casts the OLMoDDP model to bfloat16
    for index, block_module in lm.blocks.items():
        if int(index) not in _ATTENTION_LAYERS:
            block_module.attention = _PrefixMeanMixer(seed=int(index))
    lm.eval()
    return lm


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2


def _provider(*, spans: bool = True, bidirectional: bool = True):
    provider = OlmoCoreVLMProvider.__new__(OlmoCoreVLMProvider)
    provider.tokenizer = _Tokenizer()
    provider.device = torch.device("cpu")
    provider.model = SimpleNamespace(lm=_hybrid_lm())
    provider.image_structural_token_ids = _IMAGE_IDS
    provider.image_patch_token_id = 41
    provider._first_extra_token_id = _VOCAB  # every token may be generated
    provider.stop_token_ids = frozenset()
    provider.bidirectional_image_attention = bidirectional
    provider.image_attention_spans = spans
    # The tiny model has no vision tower: the image tokens' embeddings stand in for spliced
    # features, and the batch counts as holding images so that the mask is built.
    provider._splice_image_features = lambda ids, h, entries: True
    return provider


# Two images per prompt (separated by text) and prompts of different lengths, so the batch is
# left-padded.
_PROMPTS = [
    [5, 40, 41, 41, 41, 42, 7, 40, 41, 41, 42, 9, 11],
    [6, 8, 40, 41, 41, 41, 41, 42, 13],
    [40, 41, 42, 14, 15, 40, 41, 41, 41, 41, 42, 16, 17, 18, 19],
]


def _uncached_logits(provider, row: list[int]) -> torch.Tensor:
    """Full forward over one unpadded row with the provider's image mask; all positions."""
    ids = torch.tensor([row])
    is_image = torch.isin(ids, torch.tensor(_IMAGE_IDS))
    kwargs = image_attention_lm_kwargs(is_image, spans=provider.image_attention_spans)
    with torch.no_grad():
        return provider.model.lm(ids, input_embeddings=provider._embed(ids), **kwargs)[0]


@pytest.mark.parametrize("spans", [True, False], ids=["per-image", "all-images"])
def test_cached_decode_matches_uncached_full_forward(spans: bool, monkeypatch) -> None:
    # The KV cache holds bfloat16 by default; keep it in float32 so that the comparison with
    # the float32 uncached forward is exact up to kernel rounding.
    manager_cls = cache._explicit_position_kv_manager_class()

    class Float32Manager(manager_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "dtype": torch.float32})

    monkeypatch.setattr(cache, "_explicit_position_kv_manager_class", lambda: Float32Manager)
    provider = _provider(spans=spans)
    assert cache.enable_kv_cache(provider.model)
    params = SamplingParams(temperature=0.0, max_tokens=8)
    entries = [(prompt, None, None, 8) for prompt in _PROMPTS]

    step_logits: list[torch.Tensor] = []
    select = provider._select_tokens

    def record(logits, params):
        step_logits.append(logits.clone())
        return select(logits, params)

    provider._select_tokens = record
    with torch.no_grad():
        batch = provider._build_batch(entries)
        assert batch.or_mask is not None and int(batch.leftpad.max()) > 0
        generated = provider._decode_batch_cached(batch, params)
    provider._select_tokens = select

    max_error = 0.0
    for row, prompt in enumerate(_PROMPTS):
        full = prompt + generated[row]
        reference = _uncached_logits(provider, full[:-1])[len(prompt) - 1 :]
        cached = torch.stack([step[row] for step in step_logits])
        max_error = max(max_error, float((cached - reference).abs().max()))
        # Greedy tokens of the uncached reference are the cached ones.
        assert reference.argmax(dim=-1).tolist() == generated[row]
    print(
        f"cached vs uncached logits max |d| ({'per-image' if spans else 'all-images'}): "
        f"{max_error:.3g}"
    )
    assert max_error < 1e-5, max_error

    # The provider's own uncached (one request at a time) decode yields the same tokens.
    for row, prompt in enumerate(_PROMPTS):
        ids = torch.tensor([prompt])
        is_image = torch.isin(ids[0], torch.tensor(_IMAGE_IDS))
        with torch.no_grad():
            tokens = provider._decode_loop_uncached(ids, provider._embed(ids), is_image, params)
        assert tokens == generated[row]


def test_mask_changes_the_outputs() -> None:
    """The image mask is not a no-op: per-image, all-image and causal reads differ."""
    prompt = _PROMPTS[0]
    with torch.no_grad():
        per_image = _uncached_logits(_provider(spans=True), prompt)
        all_images = _uncached_logits(_provider(spans=False), prompt)
        causal = _provider().model.lm(
            torch.tensor([prompt]), input_embeddings=_provider()._embed(torch.tensor([prompt]))
        )[0]
    assert float((per_image - causal).abs().max()) > 1e-3
    assert float((per_image - all_images).abs().max()) > 1e-3
    # Before the first image token the prompt is causal text in every read.
    assert torch.allclose(per_image[:1], causal[:1], atol=1e-6)


def test_image_span_ids_and_mask() -> None:
    is_image = torch.tensor([[False, True, True, False, True, True, True, False]])
    assert image_span_ids(is_image).tolist() == [[0, 1, 1, 0, 2, 2, 2, 0]]
    mask = image_attention_or_mask(is_image, spans=True)[0, 0]
    assert bool(mask[1, 2]) and bool(mask[4, 6]) and not bool(mask[1, 4])
    legacy = image_attention_or_mask(is_image, spans=False)[0, 0]
    assert bool(legacy[1, 4])


def test_image_span_ids_match_olmo_core() -> None:
    multimodal = pytest.importorskip("olmo_core.nn.vision.multimodal")
    if not hasattr(multimodal, "image_span_ids_from_token_types"):
        pytest.skip("OLMo-core without image_span_ids_from_token_types")
    generator = torch.Generator().manual_seed(0)
    is_image = torch.rand(4, 50, generator=generator) > 0.5
    expected = multimodal.image_span_ids_from_token_types(is_image.long())
    assert torch.equal(image_span_ids(is_image), expected)


@pytest.mark.parametrize(
    "model_config, expected",
    [
        ({"bidirectional_image_attention": True}, True),
        ({"bidirectional_image_attention": False}, False),
        ({}, None),
    ],
)
def test_checkpoint_flag_is_read_from_the_model_config(model_config, expected) -> None:
    info = MultimodalCheckpointInfo(
        format="olmo_core_dcp", config={"model": model_config}, model_config=model_config
    )
    assert preprocessing.checkpoint_bidirectional_image_attention(info) is expected


def _maxtext_ssmax_lengths(prompt: list[int]) -> list[int]:
    """MaxText's Scalable-Softmax count for one unpadded row (``attentions.py`` with
    ``image_span_tail``): position + 1, plus, for an image token, the distance to its span's
    last token."""
    is_image = [token in _IMAGE_IDS for token in prompt]
    lengths = []
    for t, image in enumerate(is_image):
        end = t
        while image and end + 1 < len(prompt) and is_image[end + 1]:
            end += 1
        lengths.append(t + 1 + (end - t))
    return lengths


def test_cached_prefill_ssmax_lengths_match_maxtext(monkeypatch) -> None:
    """The visible lengths Scalable-Softmax uses at the eval's left-padded cached prefill equal
    MaxText's formula on each unpadded prompt (two images per prompt), in every attention
    layer; decode steps count plain positions."""
    from olmo_core.nn.attention import Attention

    recorded: list[torch.Tensor] = []
    original = Attention._apply_scalable_softmax

    def spy(self, q, cu_doc_lens, *args, **kwargs):
        ones = original(self, torch.ones_like(q), cu_doc_lens, *args, **kwargs)
        recorded.append((ones[:, :, 0, 0] / self.ssmax_scale[0]).exp())
        return original(self, q, cu_doc_lens, *args, **kwargs)

    monkeypatch.setattr(Attention, "_apply_scalable_softmax", spy)
    provider = _provider(spans=True)
    assert cache.enable_kv_cache(provider.model)
    params = SamplingParams(temperature=0.0, max_tokens=3)
    with torch.no_grad():
        batch = provider._build_batch([(prompt, None, None, 3) for prompt in _PROMPTS])
        provider._decode_batch_cached(batch, params)
    n_layers = len(_ATTENTION_LAYERS)
    prefill, decode = recorded[:n_layers], recorded[n_layers:]
    seq_len = batch.ids.shape[1]
    for lengths in prefill:
        for row, prompt in enumerate(_PROMPTS):
            pad = seq_len - len(prompt)
            expected = torch.tensor(_maxtext_ssmax_lengths(prompt), dtype=torch.float32)
            assert torch.allclose(lengths[row, pad:], expected, rtol=1e-5)
    for step, lengths in enumerate(decode[::n_layers]):
        expected = torch.tensor([[len(prompt) + step + 1] for prompt in _PROMPTS])
        assert torch.allclose(lengths, expected.float(), rtol=1e-5)
