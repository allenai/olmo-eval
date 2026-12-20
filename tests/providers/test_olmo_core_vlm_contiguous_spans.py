"""``image_spans="contiguous"`` (ledger H308): one span per contiguous run of image tokens, span ids
passed for Scalable-Softmax, legacy input layout."""

import types

import pytest
import torch

from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

IMG = (100278, 100279, 100280, 100281, 100282)


def _prov(contiguous: bool, per_image_layout: bool = False):
    p = object.__new__(OlmoCoreVLMProvider)
    p.image_structural_token_ids = IMG
    p.device = torch.device("cpu")
    p.per_image_layout = per_image_layout
    p.contiguous_image_spans = contiguous
    p.low_res_im_start_id = 100282
    return p


def test_contiguous_spans_are_runs_of_image_tokens():
    # text, image run (low-res start inside it), text, image run, two runs back to back merge
    ids = torch.tensor([[1, 100282, 100278, 100280, 100279, 2, 100282, 100280, 100279, 100282, 3]])
    spans = _prov(True)._image_span_ids(ids)
    assert spans.tolist() == [[0, 1, 1, 1, 1, 0, 2, 2, 2, 2, 0]]


def test_legacy_without_contiguous_is_one_span():
    ids = torch.tensor([[1, 100280, 2, 100280, 3]])
    assert _prov(False)._image_span_ids(ids).tolist() == [[0, 1, 0, 1, 0]]


def test_per_image_layout_splits_at_low_res_start_unchanged():
    ids = torch.tensor([[1, 100282, 100280, 100282, 100280]])
    assert _prov(False, per_image_layout=True)._image_span_ids(ids).tolist() == [[0, 1, 1, 2, 2]]


@pytest.mark.parametrize("contiguous,expected", [(True, True), (False, False)])
def test_span_ids_reach_ssmax_only_with_contiguous_on_legacy_layout(contiguous, expected):
    p = _prov(contiguous)

    class Attn:
        def _apply_scalable_softmax(self, q, cu, position_ids=None, start_pos=None, image_span_ids=None):
            return q

    p.model = types.SimpleNamespace(lm=types.SimpleNamespace(blocks={"0": types.SimpleNamespace(attention=Attn())}))
    assert p._lm_accepts_image_span_ids() is expected
