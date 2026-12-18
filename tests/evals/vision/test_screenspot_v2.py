"""Tests for ScreenSpot-v2 GUI click/box grounding benchmark."""

from __future__ import annotations

from dataclasses import replace

import pytest

import olmo_eval.evals  # noqa: F401
from olmo_eval.common.types import Instance, LMOutput, LMRequest, RequestType, Response
from olmo_eval.evals.tasks.common.registry import get_task
from olmo_eval.evals.vision.benchmarks.screenspot_v2 import (
    _METRICS,
    ScreenSpotV2Scorer,
    extract_click_point,
    screenspot_v2_dir,
)
from olmo_eval.runners.processing.utils import compute_task_hash


def _make_inst(platform: str, data_type: str, bbox_xywh=(100, 100, 100, 100)) -> Instance:
    return Instance(
        question='gui_grounding: Click on the interactive element: "Save"',
        gold_answer=None,
        metadata={
            "image_size": (1000, 1000),
            "bbox_xywh": list(bbox_xywh),
            "platform": platform,
            "data_type": data_type,
        },
    )


def _score_resp(inst: Instance, text: str) -> Response:
    scorer = ScreenSpotV2Scorer()
    out = LMOutput(text=text)
    sc = scorer.score(inst, out)
    return Response(
        instance=inst,
        request=LMRequest(request_type=RequestType.CHAT, prompt=inst.question),
        outputs=[out],
        scores={scorer.name: sc},
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ('<points coords="1 1 150 150">Save</points>', (150.0, 150.0)),
        ('<points coords="1 1 1 5 0 1 5 0">Save</points>', (150.0, 150.0)),
        (
            '<points coords="1 1 <|coord_1|><|coord_5|><|coord_0|> '
            '<|coord_1|><|coord_5|><|coord_0|>">Save</points>',
            (150.0, 150.0),
        ),
        ('<boxes coords="1 1 100 100 200 200">Save</boxes>', (150.0, 150.0)),
        ('<boxes coords="1 1 1 0 0 1 0 0 2 0 0 2 0 0">Save</boxes>', (150.0, 150.0)),
        (
            '<boxes coords="1 1 <|coord_1|><|coord_0|><|coord_0|> '
            "<|coord_1|><|coord_0|><|coord_0|> "
            "<|coord_2|><|coord_0|><|coord_0|> "
            '<|coord_2|><|coord_0|><|coord_0|>">Save</boxes>',
            (150.0, 150.0),
        ),
    ],
)
def test_extract_click_point_all_formats(text: str, expected: tuple[float, float]):
    pt = extract_click_point(text, image_w=1000.0, image_h=1000.0)
    assert pt == pytest.approx(expected)


def test_screenspot_v2_scoring_and_platform_metrics():
    resps = [
        _score_resp(_make_inst("mobile", "text"), '<points coords="1 1 150 150">a</points>'),
        _score_resp(_make_inst("mobile", "icon"), '<points coords="1 1 500 500">b</points>'),
        _score_resp(
            _make_inst("desktop", "text"),
            '<boxes coords="1 1 120 120 180 180">c</boxes>',
        ),
        _score_resp(_make_inst("web", "icon"), "unparseable garbage"),
    ]
    by_name = {m.name: m.compute(resps) for m in _METRICS}
    assert by_name["accuracy"] == pytest.approx(0.5)
    assert by_name["parse_rate"] == pytest.approx(0.75)
    assert by_name["mobile_acc"] == pytest.approx(0.5)
    assert by_name["mobile_text_acc"] == pytest.approx(1.0)
    assert by_name["mobile_icon_acc"] == pytest.approx(0.0)
    assert by_name["desktop_text_acc"] == pytest.approx(1.0)
    assert by_name["web_icon_acc"] == pytest.approx(0.0)


def test_screenspot_v2_registration_and_real_instances():
    t_click = get_task("screenspot_v2")
    t_box = get_task("screenspot_v2_box")
    assert t_click.primary_metric.name == "accuracy"
    assert t_box.primary_metric.name == "accuracy"
    # Prompt family changes task hash
    h_base = compute_task_hash(t_click.config.to_dict())
    h_alt = compute_task_hash(
        replace(t_click.config, system_prompt_style="demo_or_style_v2").to_dict()
    )
    assert h_base != h_alt

    # Verify full 1,272 staged benchmark loads cleanly
    assert screenspot_v2_dir().is_dir()
    insts = list(t_click.instances)
    assert len(insts) == 1272
    assert insts[0].question.startswith('gui_grounding: Click on the interactive element: "')
    box_insts = list(t_box.instances)
    assert len(box_insts) == 1272
    assert box_insts[0].question.startswith(
        'gui_grounding: Draw a bounding box around the interactive element: "'
    )


def test_screenspot_v2_rejects_malformed_explicit_tags():
    """Malformed explicit <boxes> or <points> tags must never fall back to legacy parsing."""
    assert extract_click_point('<boxes coords="1 1 200 200">Save</boxes>', 1000, 1000) is None
    assert extract_click_point('<bboxes coords="1 1 200 200">Save</bboxes>', 1000, 1000) is None
    assert extract_click_point('<points coords="1 1">Save</points>', 1000, 1000) is None
    # Explicit malformed <points> followed by legacy Click(...) must NOT fall back
    assert (
        extract_click_point('<points coords="1 1">bad</points> Click(50.0,50.0)', 1000, 1000)
        is None
    )
    # Explicit malformed <boxes> followed by legacy Click(...) must NOT fall back
    assert (
        extract_click_point('<boxes coords="1 1 200 200">bad</boxes> Click(50.0,50.0)', 1000, 1000)
        is None
    )
    # Reversed box corners (x1 > x2 or y1 > y2) must be rejected in both int & spaced formats
    assert (
        extract_click_point('<boxes coords="1 1 700 800 300 200">Save</boxes>', 1000, 1000) is None
    )
    assert (
        extract_click_point('<boxes coords="1 1 100 800 300 200">Save</boxes>', 1000, 1000) is None
    )
    assert (
        extract_click_point('<boxes coords="1 1 7 0 0 8 0 0 3 0 0 2 0 0">Save</boxes>', 1000, 1000)
        is None
    )
    # Out-of-range box coordinates (> 1000) must be rejected even if center is in-bounds
    assert (
        extract_click_point('<boxes coords="1 1 100 100 1200 1300">Save</boxes>', 1000, 1000)
        is None
    )
    assert extract_click_point('<points coords="1 1 1200 500">Save</points>', 1000, 1000) is None
    # Prefix-of-overlong-number and trailing-token malformed payloads must be rejected
    assert extract_click_point('<points coords="1 1 971 017699">x</points>', 960, 540) is None
    assert (
        extract_click_point('<boxes coords="1 1 948 144 994 207 777">x</boxes>', 960, 540) is None
    )
    assert extract_click_point('<points coords="1 1 150 150 999">x</points>', 1000, 1000) is None
    assert extract_click_point('<points coords="1 1 0150 150">x</points>', 1000, 1000) is None
    assert (
        extract_click_point('<boxes coords="1 1 1 0 0 1 0 0 2 0 0 2 0 0 5">x</boxes>', 1000, 1000)
        is None
    )
    # Multi-point & multi-box valid complete groups still parse the first prediction
    assert extract_click_point(
        '<points coords="1 1 150 250 2 400 500">Save</points>', 1000, 1000
    ) == pytest.approx((150.0, 250.0))
    assert extract_click_point(
        '<boxes coords="1 1 100 200 300 400 2 500 500 700 700">Save</boxes>', 1000, 1000
    ) == pytest.approx((200.0, 300.0))
    # Untagged legacy answer still parses via legacy fallback
    assert extract_click_point("Click(50.0,50.0)", 1000, 1000) == pytest.approx((500.0, 500.0))
    # Valid 4-coord box still extracts center (500, 500)
    assert extract_click_point(
        '<boxes coords="1 1 400 400 600 600">Save</boxes>', 1000, 1000
    ) == pytest.approx((500.0, 500.0))


_DESKTOP_MISS_BOX = '<boxes coords="1 1 000 000 050 050">x</boxes>'
_DESKTOP_HIT_BOX = '<boxes coords="1 1 948 144 994 207">x</boxes>'
_DESKTOP_BAD_BOX = '<boxes coords="1 1 948 144 994 207 777">x</boxes>'
_DESKTOP_HIT_PT = '<points coords="1 1 971 176">x</points>'
_DESKTOP_MISS_PT = '<points coords="1 1 010 010">x</points>'


@pytest.mark.parametrize(
    "response_text,expected_score,expected_parsed,expected_xy",
    [
        # Mixed valid box + point in text order: first prediction decides score
        (f"{_DESKTOP_MISS_BOX} {_DESKTOP_HIT_PT}", 0.0, 1.0, (24.0, 13.5)),
        (f"{_DESKTOP_HIT_BOX} {_DESKTOP_MISS_PT}", 1.0, 1.0, (932.16, 94.77)),
        (f"{_DESKTOP_MISS_PT} {_DESKTOP_HIT_BOX}", 0.0, 1.0, (9.6, 5.4)),
        (f"{_DESKTOP_HIT_PT} {_DESKTOP_MISS_BOX}", 1.0, 1.0, (932.16, 95.04)),
        # Malformed box before or after a valid point must fail parsing and score 0
        (f"{_DESKTOP_BAD_BOX} {_DESKTOP_HIT_PT}", 0.0, 0.0, None),
        (f"{_DESKTOP_HIT_PT} {_DESKTOP_BAD_BOX}", 0.0, 0.0, None),
        # Incomplete second opener must fail parsing and score 0
        (f'{_DESKTOP_HIT_PT} <points coords="1 1', 0.0, 0.0, None),
        (f'{_DESKTOP_HIT_BOX} <boxes coords="1 1', 0.0, 0.0, None),
        ('<points coords="1 1 <points coords="1 1 971 176">x</points>', 0.0, 0.0, None),
        # Duplicate coords attribute inside a single opener must fail parsing
        (
            '<points coords="1 1 971 017699" coords="1 1 971 176">x</points>',
            0.0,
            0.0,
            None,
        ),
        (
            '<points coords="1 1 971 176" coords="1 1 971 176">x</points>',
            0.0,
            0.0,
            None,
        ),
        (
            '<boxes coords="1 1 200 200" coords="1 1 948 144 994 207">x</boxes>',
            0.0,
            0.0,
            None,
        ),
        # Alias tags (<tracks>, <bboxes>) obey the same text-order & validation rules
        (
            '<bboxes coords="1 1 948 144 994 207">x</bboxes> '
            '<tracks coords="1 1 010 010">x</tracks>',
            1.0,
            1.0,
            (932.16, 94.77),
        ),
        (
            '<tracks coords="1 1 971 176">x</tracks> <bboxes coords="1 1 200 200">x</bboxes>',
            0.0,
            0.0,
            None,
        ),
        # Untagged legacy coordinate control still works
        ("Click(97.1, 17.6)", 1.0, 1.0, (932.16, 95.04)),
    ],
)
def test_screenspot_v2_ordered_mixed_tag_scoring(
    response_text: str,
    expected_score: float,
    expected_parsed: float,
    expected_xy: tuple[float, float] | None,
):
    """First explicit tag wins in text order while every explicit tag is strictly validated."""
    # Exact geometry of screenspot_desktop_v2.json target 0 ("close this window", 960x540)
    inst = Instance(
        question='gui_grounding: Click on the interactive element: "close this window"',
        gold_answer=None,
        metadata={
            "image_size": (960, 540),
            "bbox_xywh": [910.0, 78.0, 44.0, 34.0],
            "platform": "desktop",
            "data_type": "icon",
        },
    )
    resp = _score_resp(inst, response_text)
    res = resp.outputs[0].metadata["screenspot_v2_result"]
    assert resp.scores["screenspot_v2"] == pytest.approx(expected_score)
    assert res["correct"] == pytest.approx(expected_score)
    assert res["parsed"] == pytest.approx(expected_parsed)
    if expected_xy is None:
        assert res["pred_xy"] is None
    else:
        assert res["pred_xy"] == pytest.approx(list(expected_xy))
