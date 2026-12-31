"""Count parsing for CountBench QA / PixMo Count (the ``point_count`` style).

Vendored from ``mm_olmo/olmo/eval/molmo_prediction_evaluators.py``
(``PointCountEval``) and the universal point-extraction regexes in
``mm_olmo/olmo/preprocessing/point_formatter.py`` (``UnifiedPointFormatter``
and ``PointFormattingV1``).  Behavior is preserved exactly.

The parse ladder for a predicted count:
    1. last whitespace token as int
    2. last token as a number word ("one" … "twenty")
    3. ``"a total of N"`` regex
    4. a bare "none" → 0
    5. fall back to counting the points the model emitted
"""

from __future__ import annotations

import contextlib
import re

WORD_TO_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "zero": 0,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

# --- UnifiedPointFormatter regexes (coordinate_scale="1000", image_sep="\t") ---
_COORD_REGEX = re.compile(r"<(?:points|tracks|bboxes).*? coords=\"([0-9\t:;, .]+)\"/?>")
_FRAME_REGEX = re.compile(r"(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)")
_POINTS_REGEX = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")


def _extract_points_unified(text: str, image_w: float, image_h: float) -> list[tuple[float, float]]:
    all_points: list[tuple[float, float]] = []
    for coord in _COORD_REGEX.finditer(text):
        for point_grp in _FRAME_REGEX.finditer(coord.group(1)):
            for triplet in _POINTS_REGEX.finditer(point_grp.group(2)):
                x = float(triplet.group(2)) / 1000 * image_w
                y = float(triplet.group(3)) / 1000 * image_h
                if 0 <= x <= image_w and 0 <= y <= image_h:
                    all_points.append((x, y))
    return all_points


def _extract_points_v1(text: str, image_w: float, image_h: float) -> list[tuple[float, float]]:
    """Legacy point-format fallback chain (``PointFormattingV1``)."""
    all_points: list[tuple[float, float]] = []

    def _scaled(x: float, y: float, bound: float, scale: float) -> tuple[float, float] | None:
        if max(x, y) > bound:
            return None  # treat as an invalid output
        return x / scale * image_w, y / scale * image_h

    for match in re.finditer(r"Click\(([0-9]+\.[0-9]), ?([0-9]+\.[0-9])\)", text):
        point = _scaled(float(match.group(1)), float(match.group(2)), 100, 100.0)
        if point is not None:
            all_points.append(point)
    if all_points:
        return all_points

    for match in re.finditer(r"[0-9]+ ([0-9]{3}) ([0-9]{3})", text):
        point = _scaled(float(match.group(1)), float(match.group(2)), 1000, 1000.0)
        if point is not None:
            all_points.append(point)
    if all_points:
        return all_points

    for match in re.finditer(r"[0-9]+ ([0-9]+\.[0-9]) ([0-9]+\.[0-9])", text):
        point = _scaled(float(match.group(1)), float(match.group(2)), 100, 100.0)
        if point is not None:
            all_points.append(point)
    if all_points:
        return all_points

    for match in re.finditer(r"\(([0-9]+\.[0-9]),? ?([0-9]+\.[0-9])\)", text):
        point = _scaled(float(match.group(1)), float(match.group(2)), 100, 100.0)
        if point is not None:
            all_points.append(point)
    for match in re.finditer(
        r'x\d*="\s*([0-9]+(?:\.[0-9]+)?)"\s+y\d*="\s*([0-9]+(?:\.[0-9]+)?)"', text
    ):
        point = _scaled(float(match.group(1)), float(match.group(2)), 100, 100.0)
        if point is not None:
            all_points.append(point)
    for match in re.finditer(r"(?:\d+|p)\s*=\s*([0-9]{3})\s*,\s*([0-9]{3})", text):
        point = _scaled(int(match.group(1)) / 10.0, int(match.group(2)) / 10.0, 100, 100.0)
        if point is not None:
            all_points.append(point)
    return all_points


def extract_image_points(
    text: str, image_w: float = 100, image_h: float = 100
) -> list[tuple[float, float]]:
    """Universal point extraction: unified format first, then legacy formats."""
    points = _extract_points_unified(text, image_w, image_h)
    if points:
        return points
    return _extract_points_v1(text, image_w, image_h)


def parse_count(original_pred: str) -> int:
    """Parse the predicted count from a ``point_count``-style response."""
    pred = original_pred.lower().rstrip(".").strip()
    pred_int: int | None = None
    parts = pred.split()

    if parts:
        with contextlib.suppress(ValueError):
            pred_int = int(parts[-1].strip(". "))

        if pred_int is None and parts[-1] in WORD_TO_NUM:
            pred_int = WORD_TO_NUM[parts[-1]]

    if pred_int is None:
        match = re.match(".*a total of ([0-9]+).*", pred)
        if match:
            pred_int = int(match.group(1))

    if pred_int is None:
        match = re.match(".*\\bnone\\b.*", pred, re.IGNORECASE)
        if match:
            pred_int = 0

    if pred_int is None:
        pred_int = len(extract_image_points(pred, 100, 100))

    return pred_int


# ---------------------------------------------------------------------------
# Qwen answer format (``prompt_templates=qwen``)
# ---------------------------------------------------------------------------

#: One ``"point_2d": [x, y]`` entry of Qwen's JSON grounding output.
_QWEN_POINT_REGEX = re.compile(r'"point_2d"\s*:\s*\[\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\]')
#: One ``"bbox_2d": [x1, y1, x2, y2]`` entry, scored by its center when no point is given.
_QWEN_BOX_REGEX = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\]'
)
#: MiniCPM-V 4.7's documented grounding answer, ``\boxed{[x1, y1, x2, y2]}`` (0-1000 grid), and
#: the ``<box>x1 y1 x2 y2</box>`` form of older MiniCPM-V builds.
_MINICPM_BOX_REGEX = re.compile(
    r"\\boxed\{\s*\[?\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\]?\s*\}"
    r"|<box>\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s+(-?[0-9.]+)\s+(-?[0-9.]+)\s*</box>"
)
#: One Gemma ``"box_2d": [y_min, x_min, y_max, x_max]`` entry (note the y-first order).
_GEMMA_BOX_REGEX = re.compile(
    r'"box_2d"\s*:\s*\[\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\]'
)
#: One Gemma ``"point": [y, x]`` entry (y first, 0-1000 grid), what Gemma 4 answers its
#: detection prompt with for point-like objects. Only read for the ``gemma`` family, since the
#: bare ``"point"`` key has no fixed axis order across model families.
_GEMMA_POINT_REGEX = re.compile(r'"point"\s*:\s*\[\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\]')
#: Qwen3-VL-family grounding coordinates are relative, on a 0-1000 grid.
QWEN_COORD_SCALE = 1000.0


def extract_qwen_points(
    text: str,
    image_w: float,
    image_h: float,
    *,
    gemma: bool = False,
    unit_scale_if_fractional: bool = False,
    minicpm: bool = False,
) -> list[tuple[float, float]]:
    """Points in image pixels from Qwen's JSON grounding output.

    Reads every ``"point_2d": [x, y]`` entry (or, if there are none, every ``"bbox_2d"`` center,
    or else every Gemma ``"box_2d": [y_min, x_min, y_max, x_max]`` center)
    with a regex rather than ``json.loads``, so a list cut off by the token budget still yields
    the points before the cut. Coordinates are on Qwen's 0-1000 grid and scale as
    ``x / 1000 * width``, as in Qwen's grounding cookbook.

    :param gemma: Also read Gemma 4's ``"point": [y, x]`` entries (checked first). On Gemma 4's
        PixMo-Points answers, reading them as [y, x] scores F1 50.8 vs 40.8 as [x, y].
    :param unit_scale_if_fractional: Read an answer whose coordinates are all within [0, 1] as
        fractions of the image rather than on the 0-1000 grid. Inkling 2 Mini answers in
        fractions about 92% of the time and on the 0-1000 grid otherwise (PixMo-Points, max
        reasoning: 1,003 vs 84 of 1,087 answers with points), so the scale is chosen per answer.
    :param minicpm: If there are no JSON entries, read MiniCPM-V's ``\\boxed{[x1, y1, x2, y2]}``
        / ``<box>x1 y1 x2 y2</box>`` boxes (0-1000 grid) by their centers.
    """
    if gemma:
        yx = [(float(x), float(y)) for y, x in _GEMMA_POINT_REGEX.findall(text)]
        if yx:
            return [(x / QWEN_COORD_SCALE * image_w, y / QWEN_COORD_SCALE * image_h) for x, y in yx]
    raw = [(float(x), float(y)) for x, y in _QWEN_POINT_REGEX.findall(text)]
    if not raw:
        raw = [
            ((float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2)
            for x1, y1, x2, y2 in _QWEN_BOX_REGEX.findall(text)
        ]
    if not raw:
        raw = [
            ((float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2)
            for y1, x1, y2, x2 in _GEMMA_BOX_REGEX.findall(text)
        ]
    if not raw and minicpm:
        for match in _MINICPM_BOX_REGEX.findall(text):
            x1, y1, x2, y2 = (float(v) for v in (match[:4] if match[0] else match[4:]))
            raw.append(((x1 + x2) / 2, (y1 + y2) / 2))
    scale = QWEN_COORD_SCALE
    if unit_scale_if_fractional and raw and all(0.0 <= c <= 1.0 for xy in raw for c in xy):
        scale = 1.0
    return [(x / scale * image_w, y / scale * image_h) for x, y in raw]


_COUNT_WORDS = "|".join(sorted(WORD_TO_NUM, key=len, reverse=True))
#: "final answer: 8", "answer: four" (lowercased, markdown stars removed).
_ANSWER_COUNT_REGEX = re.compile(r"\banswer\b\W*(\d+|" + _COUNT_WORDS + r")\b")
#: "\\boxed{8}", the final-answer convention of reasoning models.
_BOXED_COUNT_REGEX = re.compile(r"\\boxed\{\s*(\d+)\s*\}")
#: A bare number alone on the answer's last line (no trailing period: "4." is an unfinished item).
_TRAILING_COUNT_REGEX = re.compile(r"\n\s*(\d+)\s*$")
#: An enumerated list ("1. ..." / "1) ...") anywhere in the answer.
_LIST_START_REGEX = re.compile(r"^\s*1[.)]\s", re.M)
#: "total = 1 + 3 = 4" or "total: 8 figurines" on one line.
_TOTAL_COUNT_REGEX = re.compile(r"\btotal\b(?:[^\n]*=|\s*:)\s*(\d+)")
#: "There are 8 figurines in the image." as the answer's last line.
_CLOSING_SENTENCE_REGEX = re.compile(
    r"\n\s*there (?:are|is)(?: a total of)? (\d+|" + _COUNT_WORDS + r")\b[^\n]*$"
)


def parse_qwen_count(original_pred: str) -> int:
    """The count in a Qwen answer to a plain "How many ...?" question.

    A stated final count wins: ``\\boxed{8}``, a bare total closing an enumerated list, "Final
    Answer: 8", "Total = 5 + 3 = 8", "Total: 8", or a "There are 8 ..." sentence closing an
    enumerated list; otherwise the answer is a
    sentence ("There are 5 cows in the image."), so the first number, written in digits or as a
    word, is the count. An answer with no number reads as zero when it
    says so ("no", "none", "zero"), and as its number of points when it points instead.
    """
    boxed = _BOXED_COUNT_REGEX.findall(original_pred)
    if boxed:
        return int(boxed[-1])
    trailing = _TRAILING_COUNT_REGEX.search(original_pred)
    if trailing and _LIST_START_REGEX.search(original_pred):
        # An enumerated count closed by the bare total on its own last line ("1. ...\n\n9").
        return int(trailing.group(1))
    pred = original_pred.lower().replace("*", " ")
    # A model that counts out loud ("1. one cow on the left ... Final Answer: 8") states its
    # count last: read the last "answer: N", then the last "total ... = N", before the first number.
    stated = _ANSWER_COUNT_REGEX.findall(pred) or _TOTAL_COUNT_REGEX.findall(pred)
    if stated:
        value = stated[-1]
        return int(value) if value.isdigit() else WORD_TO_NUM[value]
    closing = _CLOSING_SENTENCE_REGEX.search(pred.rstrip())
    if closing and _LIST_START_REGEX.search(original_pred):
        # An enumerated count closed by a sentence ("1. ...\n\nThere are 8 figurines.").
        value = closing.group(1)
        return int(value) if value.isdigit() else WORD_TO_NUM[value]
    tokens = re.findall(r"[a-z]+|\d+", pred)
    for token in tokens:
        if token.isdigit():
            return int(token)
        if token in WORD_TO_NUM:
            return WORD_TO_NUM[token]
    points = extract_qwen_points(pred, 100, 100)
    if points:
        return len(points)
    return 0
