"""Cached, batched decoding for language models whose blocks use different RoPE configs.

Molmo2-O-7B applies YaRN to the layers in ``rope_scaling_layers`` and plain RoPE to the
rest, so the shared sin/cos pair the provider used to pass to every block cannot serve it.
These tests build a tiny real OLMo-core LM with that mix and check that the provider's
cached, left-padded batch decode reproduces per-request uncached greedy decoding.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("olmo_core.nn.transformer")

from olmo_eval.common.types.base import SamplingParams  # noqa: E402
from olmo_eval.inference.providers.olmo_core_vlm import cache  # noqa: E402
from olmo_eval.inference.providers.olmo_core_vlm.provider import (  # noqa: E402
    OlmoCoreVLMProvider,
    _PreparedBatch,
)

VOCAB = 64
N_LAYERS = 4
#: OLMo-core's ``KVCacheManager`` stores keys and values in bfloat16, so cached logits of
#: this fp32 model differ from uncached ones by ~1e-3 (logit scale ~0.2) whatever the RoPE.
_TOLERANCE = 5e-3


def _tiny_lm(scaled_layers: tuple[int, ...]):
    from olmo_core.nn.attention import AttentionBackendName
    from olmo_core.nn.rope import YaRNRoPEScalingConfig
    from olmo_core.nn.transformer import TransformerConfig

    cfg = TransformerConfig.olmo3_1M(
        vocab_size=VOCAB,
        n_layers=N_LAYERS,
        n_heads=2,
        head_dim=16,
        sliding_window=None,
        attn_backend=AttentionBackendName.torch,
    )
    scaling = YaRNRoPEScalingConfig(factor=8.0, beta_fast=32, beta_slow=1, old_context_len=4)
    overrides = {}
    for layer in scaled_layers:
        block = cfg.block.copy()  # type: ignore[union-attr]
        rope = block.sequence_mixer.rope.copy()  # type: ignore[union-attr]
        rope.scaling = scaling
        block.sequence_mixer.rope = rope  # type: ignore[union-attr]
        overrides[layer] = block
    cfg.block_overrides = overrides or None
    torch.manual_seed(0)
    lm = cfg.build(init_device="cpu")
    lm.init_weights(device=torch.device("cpu"))
    return lm.eval()


def _uncached_greedy(lm, prompt: list[int], steps: int) -> tuple[list[int], torch.Tensor]:
    """Greedy tokens and each step's logits from full re-forwards of one unpadded request."""
    ids = torch.tensor([prompt])
    tokens: list[int] = []
    logits: list[torch.Tensor] = []
    with torch.inference_mode():
        for _ in range(steps):
            step = lm(ids)[0, -1].float()
            logits.append(step)
            tokens.append(int(step.argmax()))
            ids = torch.cat([ids, torch.tensor([[tokens[-1]]])], dim=1)
    return tokens, torch.stack(logits)


def _cached_batch_logits(lm, prompts: list[list[int]], forced: list[list[int]]) -> torch.Tensor:
    """Run the provider's cached, left-padded batch decode, feeding the ``forced`` tokens
    (teacher forcing, so near-tied logits of a random model cannot fork the sequences),
    and return each row's per-step logits ``(rows, steps, vocab)``."""
    model = SimpleNamespace(lm=lm)
    assert cache.enable_kv_cache(model)
    steps = len(forced[0])
    seq_len = max(len(p) for p in prompts)
    ids = torch.zeros(len(prompts), seq_len, dtype=torch.long)
    leftpad = torch.zeros(len(prompts), dtype=torch.int32)
    for row, prompt in enumerate(prompts):
        leftpad[row] = seq_len - len(prompt)
        ids[row, seq_len - len(prompt) :] = torch.tensor(prompt)
    batch = _PreparedBatch(
        ids=ids,
        embeddings=lm.embeddings(ids),
        or_mask=None,
        image_span_ids=None,
        position_ids=(torch.arange(seq_len)[None, :] - leftpad[:, None].long()).clamp_min(0),
        leftpad=leftpad,
        budgets=[steps] * len(prompts),
    )
    seen: list[torch.Tensor] = []

    def select(logits, params):
        seen.append(logits.clone())
        return [row[len(seen) - 1] for row in forced]

    provider = SimpleNamespace(
        model=model,
        device=torch.device("cpu"),
        stop_token_ids=frozenset(),
        _embed=lm.embeddings,
        _lm_accepts_image_span_ids=lambda: False,
        _select_tokens=select,
    )
    with torch.inference_mode():
        generated = OlmoCoreVLMProvider._decode_batch_cached(
            provider,
            batch,
            SamplingParams(max_tokens=steps),  # type: ignore[arg-type]
        )
    assert generated == forced
    return torch.stack(seen, dim=1)


@pytest.mark.parametrize(
    "scaled_layers",
    [(0, 1, 2), (), (0, 1, 2, 3)],
    ids=["mixed-yarn", "all-plain", "all-yarn"],
)
def test_cached_batched_decode_matches_uncached(scaled_layers: tuple[int, ...]) -> None:
    lm = _tiny_lm(scaled_layers)
    torch.manual_seed(1)
    prompts = [torch.randint(0, VOCAB, (n,)).tolist() for n in (9, 5, 13)]
    steps = 12  # positions run well past the YaRN layers' 4-token original context
    reference = [_uncached_greedy(lm, prompt, steps) for prompt in prompts]
    cached = _cached_batch_logits(lm, prompts, [tokens for tokens, _ in reference])
    for row, (_, logits) in enumerate(reference):
        diff = (cached[row] - logits).abs().max().item()
        assert diff < _TOLERANCE, f"row {row}: cached logits max|diff| = {diff:.3e}"


def test_tolerance_separates_yarn_from_plain_rope() -> None:
    """The same weights with and without the YaRN layers differ by far more than
    :data:`_TOLERANCE`, so a block decoded with the wrong RoPE tables would fail above."""
    torch.manual_seed(1)
    prompt = torch.randint(0, VOCAB, (13,)).tolist()
    _, mixed = _uncached_greedy(_tiny_lm((0, 1, 2)), prompt, 4)
    _, plain = _uncached_greedy(_tiny_lm(()), prompt, 4)
    assert (mixed - plain).abs().max().item() > 10 * _TOLERANCE


def test_rope_buffers_shared_config_returns_one_pair_and_mixed_installs_per_block_tables() -> None:
    plain = SimpleNamespace(lm=_tiny_lm(()))
    sin, cos = cache.rope_buffers(plain, 32)
    assert sin is not None and cos is not None and sin.shape[0] == 32
    assert all(
        getattr(block.attention.rope, "_decode_tables", None) is None
        for block in plain.lm.blocks.values()
    )

    mixed = SimpleNamespace(lm=_tiny_lm((0, 1, 2)))
    assert cache.rope_buffers(mixed, 32) == (None, None)
    tables = [block.attention.rope._decode_tables for block in mixed.lm.blocks.values()]
    assert tables[0][0] is tables[1][0] is tables[2][0]
    assert not torch.equal(tables[0][0], tables[3][0])  # YaRN rows differ from plain ones
    cache.free_kv_caches(mixed)
    assert all(block.attention.rope._decode_tables is None for block in mixed.lm.blocks.values())
