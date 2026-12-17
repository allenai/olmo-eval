"""ScreenSpot-v2 — GUI click & bounding-box grounding benchmark (1,272 test examples).

Evaluates GUI element grounding across Mobile (501), Desktop (334), and Web (437) screenshots
split into ``text`` and ``icon`` targets. A prediction is scored correct when the predicted
click point (or center of a predicted bounding box) falls inside the ground-truth element
bounding box ``[x, y, w, h]``.

Supports all v9 coordinate formats (``html-v2``, ``spaced_digits``, ``coord_tokens``) for both
``<points>`` and ``<boxes>`` tags.

Two registered tasks share the same 1,272 instances and scorer:
  - ``screenspot_v2``: click prompt (``Click on the interactive element: "<instruction>"``)
  - ``screenspot_v2_box``: box prompt
    (``Draw a bounding box around the interactive element: "<instruction>"``)

Data root resolution:
  1. ``$SCREENSPOT_V2_DIR``
  2. ``/weka/oe-training-default/rustin/v7-recipe/v9-data/eval/screenspot_v2``
  3. ``/weka/oe-training-default/webolmo/datasets/screenspot_v2``
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from olmo_eval.common.metrics.base import Metric
from olmo_eval.common.scorers.base import Scorer
from olmo_eval.common.types import Instance, LMOutput, Response, SamplingParams, Split
from olmo_eval.evals.tasks.common import register
from olmo_eval.evals.vision.scoring.common import response_text
from olmo_eval.evals.vision.scoring.count_parsing import (
    _COORD_TOKEN_RE,
    extract_image_points,
)
from olmo_eval.evals.vision.tasks.base import VisionTask
from olmo_eval.evals.vision.tasks.pointing import StylePrefixMixin

DEFAULT_SCREENSPOT_V2_DIRS = (
    "/weka/oe-training-default/rustin/v7-recipe/v9-data/eval/screenspot_v2",
    "/weka/oe-training-default/webolmo/datasets/screenspot_v2",
)
_PLATFORMS = ("mobile", "desktop", "web")

# Matches <boxes coords="1 1 x1 y1 x2 y2"> across html-v2 (3-4 digit ints) and spaced_digits.
_BOXES_TAG_RE = re.compile(r'<(?:boxes|bboxes)\b[^>]*\bcoords="([0-9\t:;, .]+)"/?>')
_BOX_QUAD_INT_RE = re.compile(
    r"\b([0-9]+)\s+([0-9]{3,4})\s+([0-9]{3,4})\s+([0-9]{3,4})\s+([0-9]{3,4})\b"
)
_BOX_QUAD_SPACED_RE = re.compile(
    r"\b([0-9]+)\s+"
    r"([0-9])\s+([0-9])\s+([0-9])\s+"
    r"([0-9])\s+([0-9])\s+([0-9])\s+"
    r"([0-9])\s+([0-9])\s+([0-9])\s+"
    r"([0-9])\s+([0-9])\s+([0-9])\b"
)


def screenspot_v2_dir() -> Path:
    """Locate the ScreenSpot-v2 benchmark directory (fails fast if missing)."""
    env_dir = os.environ.get("SCREENSPOT_V2_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"SCREENSPOT_V2_DIR={env_dir!r} does not exist.")
    for cand in DEFAULT_SCREENSPOT_V2_DIRS:
        p = Path(cand)
        if p.is_dir():
            return p
    raise FileNotFoundError(
        "ScreenSpot-v2 directory not found; set SCREENSPOT_V2_DIR to the folder "
        "containing screenspot_{desktop,mobile,web}_v2.json and imgs/."
    )


def extract_click_point(text: str, image_w: float, image_h: float) -> tuple[float, float] | None:
    """Extract the first predicted click point ``(x, y)`` in image pixel coordinates.

    Checks ``<boxes>`` / ``<bboxes>`` tags (returning the predicted box center) before
    legacy bare-number point fallbacks so ``<boxes coords="1 1 x1 y1 x2 y2">`` is never
    mis-parsed as the top-left corner ``(x1, y1)``. Supports ``html-v2``, ``spaced_digits``,
    and ``coord_tokens`` for both ``<points>`` and ``<boxes>``.
    """
    norm_text = _COORD_TOKEN_RE.sub(r"\1", text) if "<|coord_" in text else text

    # 1. Explicit <points> tag (unified format)
    if "<points" in norm_text or "<tracks" in norm_text:
        pts = extract_image_points(text, image_w, image_h)
        if pts:
            return pts[0]

    # 2. Explicit <boxes> / <bboxes> tag -> center point ((x1+x2)/2, (y1+y2)/2)
    for m in _BOXES_TAG_RE.finditer(norm_text):
        body = m.group(1)
        parts = body.strip().split(None, 1)
        payload = parts[1] if len(parts) == 2 else body
        qm = _BOX_QUAD_INT_RE.search(payload)
        if qm:
            x1, y1, x2, y2 = (float(qm.group(i)) for i in range(2, 6))
            cx = 0.5 * (x1 + x2) / 1000.0 * image_w
            cy = 0.5 * (y1 + y2) / 1000.0 * image_h
            if 0.0 <= cx <= image_w and 0.0 <= cy <= image_h:
                return (cx, cy)
        sm = _BOX_QUAD_SPACED_RE.search(payload)
        if sm:
            x1 = float("".join(sm.group(2, 3, 4)))
            y1 = float("".join(sm.group(5, 6, 7)))
            x2 = float("".join(sm.group(8, 9, 10)))
            y2 = float("".join(sm.group(11, 12, 13)))
            cx = 0.5 * (x1 + x2) / 1000.0 * image_w
            cy = 0.5 * (y1 + y2) / 1000.0 * image_h
            if 0.0 <= cx <= image_w and 0.0 <= cy <= image_h:
                return (cx, cy)

    # 3. Legacy / bare-coordinate fallback
    pts = extract_image_points(text, image_w, image_h)
    if pts:
        return pts[0]
    return None


@dataclass(frozen=True, slots=True)
class ScreenSpotV2Scorer(Scorer):
    """Score click-in-box accuracy for ScreenSpot-v2."""

    name: str = "screenspot_v2"

    def score(self, instance: Instance, output: LMOutput) -> float:
        meta = instance.metadata
        image_w, image_h = (float(v) for v in meta["image_size"])
        gx, gy, gw, gh = (float(v) for v in meta["bbox_xywh"])
        pred = extract_click_point(response_text(output).strip(), image_w, image_h)
        parsed = pred is not None
        hit = False
        if pred is not None:
            px, py = pred
            hit = (gx <= px <= gx + gw) and (gy <= py <= gy + gh)
        if output.metadata is None:
            output.metadata = {}
        output.metadata["screenspot_v2_result"] = {
            "correct": 1.0 if hit else 0.0,
            "parsed": 1.0 if parsed else 0.0,
            "platform": str(meta["platform"]),
            "data_type": str(meta["data_type"]),
            "pred_xy": list(pred) if pred is not None else None,
        }
        return 1.0 if hit else 0.0


def _ss_results(responses: Sequence[Response]) -> Iterator[dict[str, Any]]:
    for response in responses:
        for output in response.outputs:
            if output.metadata and "screenspot_v2_result" in output.metadata:
                yield output.metadata["screenspot_v2_result"]


def _ss_result(response: Response) -> dict[str, Any] | None:
    for output in response.outputs:
        if output.metadata and "screenspot_v2_result" in output.metadata:
            return output.metadata["screenspot_v2_result"]
    return None


@dataclass(frozen=True)
class ScreenSpotV2Metric(Metric):
    """Subset mean of ``correct`` or ``parsed`` over optional ``(platform, data_type)`` filters."""

    name: str  # type: ignore[misc]
    scorer: Scorer  # type: ignore[misc]
    field: str = "correct"
    platform: str | None = None
    data_type: str | None = None

    def _matches(self, res: dict[str, Any]) -> bool:
        if self.platform is not None and res.get("platform") != self.platform:
            return False
        return self.data_type is None or res.get("data_type") == self.data_type

    def compute(self, responses: Sequence[Response]) -> float:
        vals = [float(r[self.field]) for r in _ss_results(responses) if self._matches(r)]
        return sum(vals) / len(vals) if vals else 0.0

    def compute_instance(self, response: Response) -> float | None:
        res = _ss_result(response)
        if res is None or not self._matches(res):
            return None
        return float(res[self.field])

    def supports_pairwise_scorer_fallback(self) -> bool:
        return self.field == "correct" and self.platform is None and self.data_type is None


_SCORER = ScreenSpotV2Scorer()
_METRICS: tuple[Metric, ...] = (
    ScreenSpotV2Metric(name="accuracy", scorer=_SCORER, field="correct"),
    ScreenSpotV2Metric(name="parse_rate", scorer=_SCORER, field="parsed"),
    ScreenSpotV2Metric(name="mobile_acc", scorer=_SCORER, platform="mobile"),
    ScreenSpotV2Metric(name="desktop_acc", scorer=_SCORER, platform="desktop"),
    ScreenSpotV2Metric(name="web_acc", scorer=_SCORER, platform="web"),
    ScreenSpotV2Metric(name="text_acc", scorer=_SCORER, data_type="text"),
    ScreenSpotV2Metric(name="icon_acc", scorer=_SCORER, data_type="icon"),
    ScreenSpotV2Metric(name="mobile_text_acc", scorer=_SCORER, platform="mobile", data_type="text"),
    ScreenSpotV2Metric(name="mobile_icon_acc", scorer=_SCORER, platform="mobile", data_type="icon"),
    ScreenSpotV2Metric(
        name="desktop_text_acc", scorer=_SCORER, platform="desktop", data_type="text"
    ),
    ScreenSpotV2Metric(
        name="desktop_icon_acc", scorer=_SCORER, platform="desktop", data_type="icon"
    ),
    ScreenSpotV2Metric(name="web_text_acc", scorer=_SCORER, platform="web", data_type="text"),
    ScreenSpotV2Metric(name="web_icon_acc", scorer=_SCORER, platform="web", data_type="icon"),
)


def _image_header_size(path: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _build_instances(question_for: Callable[[str], str]) -> Iterator[Instance]:
    root = screenspot_v2_dir()
    img_dir = root / "imgs"
    size_cache: dict[str, tuple[int, int]] = {}
    for platform in _PLATFORMS:
        jpath = root / f"screenspot_{platform}_v2.json"
        if not jpath.is_file():
            jpath = root / "test" / f"screenspot_{platform}_v2.json"
        rows = json.loads(jpath.read_text())
        for idx, row in enumerate(rows):
            fn = str(row["img_filename"])
            img_path = str(img_dir / fn)
            if img_path not in size_cache:
                size_cache[img_path] = _image_header_size(img_path)
            instruction = str(row["instruction"]).strip()
            yield Instance(
                question=question_for(instruction),
                gold_answer=None,
                metadata={
                    "image_path": img_path,
                    "image_size": size_cache[img_path],
                    "bbox_xywh": [float(v) for v in row["bbox"]],
                    "platform": platform,
                    "data_type": str(row.get("data_type") or "unknown").lower(),
                    "data_source": str(row.get("data_source") or ""),
                    "instruction": instruction,
                    "example_id": f"screenspot_v2_{platform}_{idx:04d}",
                },
            )


@register("screenspot_v2")
class ScreenSpotV2Task(StylePrefixMixin, VisionTask):
    """ScreenSpot-v2 evaluated with Decision 5 click-point prompts (outputs ``<points>``)."""

    style = "gui_grounding"
    default_system_prompt_style = "style_and_length_v2"
    dependencies = ["pillow"]
    sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
    metrics = _METRICS
    primary_metric = _METRICS[0]
    split = Split.TEST

    def _build_instances(self) -> Iterator[Instance]:
        return _build_instances(
            lambda instr: self.apply_family_prefix(f'Click on the interactive element: "{instr}"')
        )


@register("screenspot_v2_box")
class ScreenSpotV2BoxTask(StylePrefixMixin, VisionTask):
    """ScreenSpot-v2 evaluated with Decision 5 box prompts (box center scored against GT box)."""

    style = "gui_grounding"
    default_system_prompt_style = "style_and_length_v2"
    dependencies = ["pillow"]
    sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
    metrics = _METRICS
    primary_metric = _METRICS[0]
    split = Split.TEST

    def _build_instances(self) -> Iterator[Instance]:
        return _build_instances(
            lambda instr: self.apply_family_prefix(
                f'Draw a bounding box around the interactive element: "{instr}"'
            )
        )
