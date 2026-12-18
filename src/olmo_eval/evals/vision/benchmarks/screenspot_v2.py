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
    _extract_points_v1,
)
from olmo_eval.evals.vision.tasks.base import VisionTask
from olmo_eval.evals.vision.tasks.pointing import StylePrefixMixin

DEFAULT_SCREENSPOT_V2_DIRS = (
    "/weka/oe-training-default/rustin/v7-recipe/v9-data/eval/screenspot_v2",
    "/weka/oe-training-default/webolmo/datasets/screenspot_v2",
)
_PLATFORMS = ("mobile", "desktop", "web")

# Strict whole-tag and whole-payload coordinate validation for explicit tags.
_EXPLICIT_TAG_START_RE = re.compile(r"<(points|tracks|boxes|bboxes)(?![A-Za-z0-9_-])")
_COORDS_ATTR_NAME_RE = re.compile(r"\bcoords\s*=")
_COORDS_ATTR_VALUE_RE = re.compile(r'\bcoords="([^"]*)"')
_ALLOWED_PAYLOAD_RE = re.compile(r"^[0-9\t:;, .]+$")
_GROUP_SPLIT_RE = re.compile(r"[\t;,:]+")
_FRAME_IDX_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
_INT_ID_RE = re.compile(r"^[0-9]+$")
_COORD_INT_RE = re.compile(r"^(?:[0-9]{3}|1000)$")
_SINGLE_DIGIT_RE = re.compile(r"^[0-9]$")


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


def _valid_box_center(
    x1: float, y1: float, x2: float, y2: float, image_w: float, image_h: float
) -> tuple[float, float] | None:
    if not (0.0 <= x1 <= x2 <= 1000.0 and 0.0 <= y1 <= y2 <= 1000.0):
        return None
    cx = 0.5 * (x1 + x2) / 1000.0 * image_w
    cy = 0.5 * (y1 + y2) / 1000.0 * image_h
    return (cx, cy)


def _split_strict_groups(body: str) -> list[list[str]] | None:
    stripped = body.strip()
    if not stripped or not _ALLOWED_PAYLOAD_RE.fullmatch(stripped):
        return None
    raw_groups = _GROUP_SPLIT_RE.split(stripped)
    groups: list[list[str]] = []
    for raw in raw_groups:
        toks = raw.strip().split()
        if not toks or not _FRAME_IDX_RE.fullmatch(toks[0]) or len(toks) < 2:
            return None
        groups.append(toks[1:])
    return groups if groups else None


def _parse_strict_points_payload(
    body: str, image_w: float, image_h: float
) -> list[tuple[float, float]] | None:
    """Validate an entire ``<points>``/``<tracks>`` coords payload with zero unconsumed tokens."""
    groups = _split_strict_groups(body)
    if groups is None:
        return None
    pts: list[tuple[float, float]] = []
    for rest in groups:
        if len(rest) % 3 == 0:
            grp_pts: list[tuple[float, float]] = []
            ok_int = True
            for i in range(0, len(rest), 3):
                pid, xs, ys = rest[i], rest[i + 1], rest[i + 2]
                if not (
                    _INT_ID_RE.fullmatch(pid)
                    and _COORD_INT_RE.fullmatch(xs)
                    and _COORD_INT_RE.fullmatch(ys)
                ):
                    ok_int = False
                    break
                x, y = float(xs), float(ys)
                if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
                    ok_int = False
                    break
                grp_pts.append((x / 1000.0 * image_w, y / 1000.0 * image_h))
            if ok_int:
                pts.extend(grp_pts)
                continue
        if len(rest) % 7 == 0:
            grp_pts = []
            ok_sp = True
            for i in range(0, len(rest), 7):
                pid = rest[i]
                digits = rest[i + 1 : i + 7]
                if not _INT_ID_RE.fullmatch(pid) or not all(
                    _SINGLE_DIGIT_RE.fullmatch(d) for d in digits
                ):
                    ok_sp = False
                    break
                x = float("".join(digits[:3]))
                y = float("".join(digits[3:6]))
                grp_pts.append((x / 1000.0 * image_w, y / 1000.0 * image_h))
            if ok_sp:
                pts.extend(grp_pts)
                continue
        return None
    return pts if pts else None


def _parse_strict_boxes_payload(
    body: str, image_w: float, image_h: float
) -> list[tuple[float, float]] | None:
    """Validate an entire ``<boxes>``/``<bboxes>`` coords payload with zero unconsumed tokens."""
    groups = _split_strict_groups(body)
    if groups is None:
        return None
    centers: list[tuple[float, float]] = []
    for rest in groups:
        if len(rest) % 5 == 0:
            grp_c: list[tuple[float, float]] = []
            ok_int = True
            for i in range(0, len(rest), 5):
                pid, x1s, y1s, x2s, y2s = rest[i : i + 5]
                if not (
                    _INT_ID_RE.fullmatch(pid)
                    and _COORD_INT_RE.fullmatch(x1s)
                    and _COORD_INT_RE.fullmatch(y1s)
                    and _COORD_INT_RE.fullmatch(x2s)
                    and _COORD_INT_RE.fullmatch(y2s)
                ):
                    ok_int = False
                    break
                center = _valid_box_center(
                    float(x1s), float(y1s), float(x2s), float(y2s), image_w, image_h
                )
                if center is None:
                    ok_int = False
                    break
                grp_c.append(center)
            if ok_int:
                centers.extend(grp_c)
                continue
        if len(rest) % 13 == 0:
            grp_c = []
            ok_sp = True
            for i in range(0, len(rest), 13):
                pid = rest[i]
                digits = rest[i + 1 : i + 13]
                if not _INT_ID_RE.fullmatch(pid) or not all(
                    _SINGLE_DIGIT_RE.fullmatch(d) for d in digits
                ):
                    ok_sp = False
                    break
                x1 = float("".join(digits[0:3]))
                y1 = float("".join(digits[3:6]))
                x2 = float("".join(digits[6:9]))
                y2 = float("".join(digits[9:12]))
                center = _valid_box_center(x1, y1, x2, y2, image_w, image_h)
                if center is None:
                    ok_sp = False
                    break
                grp_c.append(center)
            if ok_sp:
                centers.extend(grp_c)
                continue
        return None
    return centers if centers else None


def extract_click_point(text: str, image_w: float, image_h: float) -> tuple[float, float] | None:
    """Extract the first predicted click point ``(x, y)`` in image pixel coordinates.

    Scans all explicit ``<points>``/``<tracks>`` and ``<boxes>``/``<bboxes>`` openers in text
    order, requiring every opener to be complete with exactly one valid ``coords="..."`` payload
    (rejecting truncated/overlong digits, trailing tokens, reversed box corners, out-of-range
    coordinates, incomplete openers, duplicate ``coords`` attributes, or legacy fallback when
    any explicit opener is present). Saves only the first predicted point or box center while
    continuing to validate all subsequent explicit tags, and reserves legacy parsing strictly
    for answers with no explicit openers. Supports ``html-v2``, ``spaced_digits``, and
    ``coord_tokens`` for both ``<points>`` and ``<boxes>``.
    """
    norm_text = _COORD_TOKEN_RE.sub(r"\1", text) if "<|coord_" in text else text

    first_point: tuple[float, float] | None = None
    found_explicit = False
    for m in _EXPLICIT_TAG_START_RE.finditer(norm_text):
        found_explicit = True
        gt_idx = norm_text.find(">", m.end())
        if gt_idx == -1:
            return None
        attrs = norm_text[m.end() : gt_idx]
        if not attrs or not attrs[0].isspace() or "<" in attrs:
            return None
        if len(_COORDS_ATTR_NAME_RE.findall(attrs)) != 1:
            return None
        coord_matches = _COORDS_ATTR_VALUE_RE.findall(attrs)
        if len(coord_matches) != 1:
            return None
        parser = (
            _parse_strict_points_payload
            if m.group(1) in ("points", "tracks")
            else _parse_strict_boxes_payload
        )
        parsed = parser(coord_matches[0], image_w, image_h)
        if not parsed:
            return None
        if first_point is None:
            first_point = parsed[0]

    if found_explicit:
        return first_point

    # Legacy / bare-coordinate fallback ONLY when there are no explicit openers
    pts = _extract_points_v1(norm_text, image_w, image_h)
    return pts[0] if pts else None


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
