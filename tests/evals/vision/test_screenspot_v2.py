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
            '<|coord_1|><|coord_0|><|coord_0|> '
            '<|coord_2|><|coord_0|><|coord_0|> '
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
