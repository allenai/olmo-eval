"""Tests for v9 single-digit coordinate formats (spaced_digits and coord_tokens) in olmo-eval."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from olmo_eval.evals.vision.scoring.count_parsing import extract_image_points, parse_count


def test_extract_image_points_spaced_digits_single_and_multi_digit_indices():
    pts_str = " ".join(
        f"{i} {i % 10} {(i + 1) % 10} {(i + 2) % 10} {(i + 3) % 10} {(i + 4) % 10} {(i + 5) % 10}"
        for i in range(1, 12)
    )
    tag = f'<points coords="1 {pts_str}">apple</points>'
    pts = extract_image_points(tag, image_w=1000.0, image_h=1000.0)
    assert len(pts) == 11
    for i, (x, y) in enumerate(pts, start=1):
        exp_x = float(f"{i % 10}{(i + 1) % 10}{(i + 2) % 10}")
        exp_y = float(f"{(i + 3) % 10}{(i + 4) % 10}{(i + 5) % 10}")
        assert x == pytest.approx(exp_x)
        assert y == pytest.approx(exp_y)
    assert parse_count(f"Counting the {tag} shows a total of 11.") == 11


def test_extract_image_points_coord_tokens():
    tag = (
        '<points coords="1 1 <|coord_0|><|coord_4|><|coord_2|> '
        '<|coord_7|><|coord_8|><|coord_9|> '
        '2 <|coord_5|><|coord_0|><|coord_0|> <|coord_1|><|coord_2|><|coord_3|>">cat</points>'
    )
    pts = extract_image_points(tag, image_w=100.0, image_h=200.0)
    np.testing.assert_allclose(pts, [(4.2, 157.8), (50.0, 24.6)], atol=1e-6)
    assert parse_count(f"Counting the {tag} shows a total of 2.") == 2


def test_olmo_core_vlm_provider_unmasks_coord_tokens_only():
    from olmo_eval.inference.providers.olmo_core_vlm.provider import OlmoCoreVLMProvider

    prov = object.__new__(OlmoCoreVLMProvider)
    prov._first_extra_token_id = 100278
    prov._allowed_extra_token_ids = tuple(range(100284, 100294))

    class _Params:
        do_sample = False
        temperature = 0.0
        top_k = None
        top_p = 1.0

    # Highest logit is on <|coord_5|> (100289): must NOT be masked out.
    logits = torch.full((1, 100352), -10.0)
    logits[0, 100280] = 50.0  # <im_patch>: MUST be masked out!
    logits[0, 100300] = 40.0  # unused padded row: MUST be masked out!
    logits[0, 100289] = 5.0   # <|coord_5|>: MUST survive!
    picked = prov._select_tokens(logits, _Params())
    assert picked == [100289]
