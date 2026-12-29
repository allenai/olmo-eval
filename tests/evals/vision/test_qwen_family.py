"""The Qwen prompt family (``-o prompt_templates=qwen``) for evaluating Qwen VL baselines.

Under this family the stage-1 tasks send Qwen's own prompts and score Qwen's own answer formats:
JSON ``point_2d`` points on a 0-1000 grid for pointing, a sentence answer for counting. Other
families are untouched, which these tests also pin.
"""

from __future__ import annotations

import numpy as np
import pytest

from olmo_eval.common.types import Instance, LMOutput
from olmo_eval.evals.tasks.common.registry import get_task
from olmo_eval.evals.vision.scoring.count_parsing import (
    extract_image_points,
    extract_qwen_points,
    parse_count,
    parse_qwen_count,
)
from olmo_eval.evals.vision.scoring.counting import PointCountScorer
from olmo_eval.evals.vision.scoring.prompts import (
    ANSWER_FORMAT_KEY,
    QWEN_CAPTION_PROMPT,
    qwen_count_prompt,
    qwen_pointing_prompt,
)

QWEN = {"prompt_templates": "qwen"}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_qwen_points_scale_from_the_1000_grid():
    text = '```json\n[{"point_2d": [500, 250], "label": "cow"}, {"point_2d": [100, 900]}]\n```'
    assert extract_qwen_points(text, 200, 400) == [(100.0, 100.0), (20.0, 360.0)]


def test_qwen_points_survive_a_truncated_list():
    text = '[{"point_2d": [10, 20], "label": "a"}, {"point_2d": [30, 40], "lab'
    assert extract_qwen_points(text, 1000, 1000) == [(10.0, 20.0), (30.0, 40.0)]


def test_qwen_boxes_score_by_center_when_there_are_no_points():
    text = '[{"bbox_2d": [100, 200, 300, 400], "label": "cow"}]'
    assert extract_qwen_points(text, 1000, 1000) == [(200.0, 300.0)]


def test_empty_qwen_answer_has_no_points():
    assert extract_qwen_points("[]", 100, 100) == []


def test_molmo_parser_ignores_qwen_json():
    """Molmo scoring is unchanged: its parser does not read Qwen's JSON."""
    assert extract_image_points('[{"point_2d": [500, 250]}]', 100, 100) == []


@pytest.mark.parametrize(
    ("answer", "count"),
    [
        ("There are 5 cows in the image.", 5),
        ("There are **12** apples.", 12),
        ("I can see three birds.", 3),
        ("There are no dogs in the image.", 0),
        ('[{"point_2d": [1, 2]}, {"point_2d": [3, 4]}]', 2),
        ("7", 7),
        ("Let's count:\n1. One cow on the left.\n2. Another cow.\n\nFinal Answer: **8**", 8),
        ("1. A man in a cap\n2. A woman\n\n**Answer: four**", 4),
        ("1 (mid-ground) + 3 (background)\nTotal = 1 + 3 = **4 sheep**", 4),
        ("There are 2 answers here, final answer: 6", 6),
        ("1. The cow on the left.\n2. Another cow.\n\nThere are 8 cows.\n\n\\boxed{8}", 8),
        ("1. Man in a cap.\n2. Woman.\n3. Child.\n\nCounting these, there are 9 people.\n\n\n9", 9),
        ("There are 7 jets.\n1. Top\n2. Middle\n3.", 7),
        # A total after a colon, and a closing sentence after an enumerated list.
        ("A 2 × 4 grid:\n\n1. Card 017\n2. Card 018\n\n**Total: 8 figurines.**", 8),
        ("1. The top row has 4.\n2. The bottom row has 4.\n\n\nThere are 8 figurines.", 8),
        ("1. Left\n2. Right\n\nThere are a total of twelve chairs in the image.", 12),
    ],
)
def test_qwen_count_reads_the_stated_count(answer: str, count: int):
    assert parse_qwen_count(answer) == count


def test_molmo_count_parsing_is_unchanged():
    # The Molmo parser takes the last word; a Qwen sentence would read as zero there.
    assert parse_count("There are 5 cows in the image.") == 0


def test_count_scorer_follows_the_answer_format():
    scorer = PointCountScorer()
    output = LMOutput(text="There are 4 cows in the image.")
    qwen = Instance(question="q", metadata={"count": 4, ANSWER_FORMAT_KEY: "qwen"})
    molmo = Instance(question="q", metadata={"count": 4})
    assert scorer.score(qwen, output) == 1.0
    assert scorer.score(molmo, LMOutput(text=output.text)) == 0.0


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def test_pointing_prompt_is_qwens_grounding_wording():
    assert qwen_pointing_prompt("cows") == (
        "Locate every cows in the image with points, report their point coordinates in JSON "
        'format like this: {"point_2d": [x, y], "label": "cows"}'
    )


@pytest.mark.parametrize(
    "task_name", ["pixmo_points_eval_mp", "sa_co_gold_subset_mp", "sa_co_gold_point_4k_mp"]
)
def test_mp_pointing_tasks_send_the_qwen_prompt(task_name: str):
    task = get_task(task_name, QWEN)
    assert task.format_query("red apple", 0) == qwen_pointing_prompt("red apple")


def test_mp_pointing_default_family_is_unchanged():
    assert get_task("pixmo_points_eval_mp").format_query("cows", 0) != qwen_pointing_prompt("cows")


def test_pixmo_count_sends_a_plain_question():
    assert get_task("pixmo_count", QWEN)._question_for("Cows", 3) == qwen_count_prompt("cows")


def test_dense_caption_sends_the_qwen_instruction():
    assert get_task("dense_caption", QWEN)._question(0) == QWEN_CAPTION_PROMPT


@pytest.mark.parametrize("task_name", ["olmocr_bench", "cc_ocr_multi_scene_en"])
def test_ocr_tasks_keep_the_benchmark_instruction(task_name: str):
    task = get_task(task_name, QWEN)
    assert task._question("Read the text.") == "Read the text."


def test_qwen_points_land_in_the_mask():
    """End to end through the pointing scorer: a 0-1000 point maps into the right mask."""
    pytest.importorskip("pycocotools")
    from pycocotools import mask as mask_utils

    from olmo_eval.evals.vision.scoring.pointing import PointingScorer

    mask = np.zeros((10, 20), dtype=np.uint8)  # height 10, width 20
    mask[2:5, 10:15] = 1
    rle = mask_utils.encode(np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("ascii")
    # Center of the mask is x=12, y=3 -> (600, 300) on the 1000 grid.
    instance = Instance(
        question="q",
        metadata={
            "pointing_annotators": [[rle]],
            "image_size": (20, 10),
            ANSWER_FORMAT_KEY: "qwen",
        },
    )
    output = LMOutput(text='[{"point_2d": [600, 300], "label": "x"}]')
    assert PointingScorer().score(instance, output) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Gemma / Nemotron baseline families
# ---------------------------------------------------------------------------


def test_gemma_boxes_are_y_first_and_score_by_center():
    text = 'Here are the cats.\n```json\n[{"box_2d": [100, 200, 300, 600], "label": "cat"}]\n```'
    # center (y=200, x=400) on the 0-1000 grid -> (x=0.4*W, y=0.2*H)
    assert extract_qwen_points(text, 1000, 500) == [(400.0, 100.0)]


def test_gemma_pointing_prompt_is_its_detection_prompt():
    task = get_task("pixmo_points_eval_mp", {"prompt_templates": "gemma"})
    assert task.format_query("red apple", 0) == "detect red apple, output only ```json"


@pytest.mark.parametrize("family", ["gemma", "nemotron", "muse"])
def test_baseline_families_share_qwens_caption_and_count_questions(family: str):
    cfg = {"prompt_templates": family}
    assert get_task("pixmo_count", cfg)._question_for("Cows", 3) == qwen_count_prompt("cows")
    assert get_task("dense_caption", cfg)._question(0) == QWEN_CAPTION_PROMPT


@pytest.mark.parametrize("family", ["nemotron", "muse"])
def test_nemotron_and_muse_pointing_use_the_qwen_prompt(family: str):
    task = get_task("sa_co_gold_point_4k_mp", {"prompt_templates": family})
    assert task.format_query("cows", 0) == qwen_pointing_prompt("cows")


@pytest.mark.parametrize("family", ["gemma", "nemotron", "muse"])
def test_count_scorer_reads_baseline_answers(family: str):
    instance = Instance(question="q", metadata={"count": 3, ANSWER_FORMAT_KEY: family})
    output = LMOutput(text="There are three cows.")
    assert PointCountScorer().score(instance, output) == 1.0


def test_gemma_points_are_y_first_only_for_the_gemma_family():
    text = '```json\n[{"point": [200, 400], "label": "cat"}]\n```'
    assert extract_qwen_points(text, 1000, 500, gemma=True) == [(400.0, 100.0)]
    assert extract_qwen_points(text, 1000, 500) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        # Inkling 2 Mini usually answers in fractions of the image...
        ('[{"point_2d": [0.25, 0.5], "label": "a"}]', [(50.0, 50.0)]),
        # ...and sometimes on Qwen's 0-1000 grid; the scale is chosen per answer.
        ('[{"point_2d": [250, 500], "label": "a"}]', [(50.0, 50.0)]),
        ('[{"point_2d": [1, 1]}]', [(200.0, 100.0)]),
    ],
)
def test_extract_qwen_points_reads_fractional_answers_per_answer(text, expected) -> None:
    got = extract_qwen_points(text, 200, 100, unit_scale_if_fractional=True)
    assert got == pytest.approx(expected)


def test_extract_qwen_points_keeps_the_0_1000_grid_by_default() -> None:
    assert extract_qwen_points('[{"point_2d": [0.5, 0.5]}]', 200, 100) == pytest.approx(
        [(0.1, 0.05)]
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        # MiniCPM-V 4.7's documented grounding answer, and the older <box> form (0-1000 grid).
        ("\\boxed{[100, 200, 300, 400]}", [(40.0, 30.0)]),
        ("<box>100 200 300 400</box> \\boxed{[0, 0, 1000, 1000]}", [(40.0, 30.0), (100.0, 50.0)]),
        # JSON points win when present.
        ('[{"point_2d": [500, 500]}] \\boxed{[0, 0, 10, 10]}', [(100.0, 50.0)]),
    ],
)
def test_extract_qwen_points_reads_minicpm_boxes(text, expected) -> None:
    got = extract_qwen_points(text, 200, 100, minicpm=True)
    assert got == pytest.approx(expected)
    assert extract_qwen_points("\\boxed{[100, 200, 300, 400]}", 200, 100) == []
