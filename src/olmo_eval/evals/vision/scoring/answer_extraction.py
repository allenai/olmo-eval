"""Answer extraction for third-party baselines on the image-QA benchmarks.

Molmo/OLMo checkpoints answer these benchmarks tersely (a letter, a word), which is what the
vendored scorers expect. Baselines run under ``-o prompt_templates=<baseline family>`` often
answer in a sentence or with markdown ("**Answer:** 42.", "The answer is (C) because ..."), so
their text is reduced to the answer first and then handed to the same scorers; the metric
definitions do not change. Both extractors are conservative: when nothing matches, the text goes
to the scorer as it is (the multiple-choice scorers have their own vendored fallback parsers).

Only instances tagged with :data:`~olmo_eval.evals.vision.scoring.prompts.ANSWER_FORMAT_KEY`
take this path, so default-family scoring is untouched.
"""

from __future__ import annotations

import re
import string
from collections.abc import Sequence

from olmo_eval.common.types import Instance
from olmo_eval.evals.vision.scoring.prompts import ANSWER_FORMAT_KEY, is_baseline_family

__all__ = [
    "baseline_mc_text",
    "baseline_short_text",
    "extract_mc_letter",
    "extract_short_answer",
    "is_baseline_instance",
]

#: "Answer:", "Final answer:", "**Answer:**", "The answer is" -- the text after the last one wins.
_ANSWER_MARKER_RE = re.compile(
    r"\banswer\s*(?:\*{1,2}|_{1,2})?\s*(?::|\bis\b\s*:?)\s*", re.IGNORECASE
)
#: As above, plus "the correct option is" / "option:" / "choice is", for multiple choice.
_MC_MARKER_RE = re.compile(
    r"\b(?:answer|option|choice)\s*(?:\*{1,2}|_{1,2})?\s*(?::|\bis\b\s*:?)\s*", re.IGNORECASE
)
#: A leading option letter: "B", "(B)", "B.", "B)", "B:", "**B**", "**B.** cat".
_LEADING_LETTER_RE = re.compile(r"^[\s*_`\"'\[]*(\()?([A-Z])(\))?(?![A-Za-z0-9'])\s*([.):,*_\]]?)")
_LONE_LETTER_RE = re.compile(r"^[^A-Za-z0-9]*([A-Za-z])[^A-Za-z0-9]*$")
#: A letter set off by parentheses or bold anywhere in the text: "(C)", "**C**", "**C.**".
_MARKED_LETTER_RE = re.compile(r"\(([A-Z])\)|\*\*\(?([A-Z])\)?[.:)]?\*\*")
_ABBREVIATION_RE = re.compile(
    r"(?:\b[A-Za-z]\.|\.[A-Za-z]{1,2}\.|\b(?:Dr|Mr|Mrs|Ms|Jr|Sr|St|Inc|Ltd|Co|Corp|No|vs|etc)\.)$"
)


def is_baseline_instance(instance: Instance) -> bool:
    """Whether ``instance`` was prompted under a baseline family (and so needs extraction)."""
    return is_baseline_family(instance.metadata.get(ANSWER_FORMAT_KEY))


def _strip_markup(text: str) -> str:
    """Drop markdown emphasis / code ticks and wrapping quotes around ``text``."""
    text = text.strip()
    text = re.sub(r"(\*{1,3}|_{2}|`+)", "", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def _strip_trailing_period(text: str) -> str:
    """Drop one sentence-final period, keeping abbreviations ("U.S.", "a.m.", "Dr.")."""
    if text.endswith(".") and not text.endswith("..") and not _ABBREVIATION_RE.search(text):
        return text[:-1].rstrip()
    return text


def extract_short_answer(text: str) -> str:
    """The short answer in a baseline's response.

    The text after the last "Answer:" / "Final answer:" / "the answer is" marker (its first
    line) when there is one; markdown emphasis, wrapping quotes and a sentence-final period are
    removed. A multi-line response without a marker is returned unchanged for the scorer's own
    cleanup.
    """
    stripped = text.strip()
    markers = list(_ANSWER_MARKER_RE.finditer(stripped))
    if markers:
        tail = _strip_markup(stripped[markers[-1].end() :])
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        if lines:
            return _strip_trailing_period(_strip_markup(lines[0]))
    if "\n" in stripped:
        return text
    return _strip_trailing_period(_strip_markup(stripped))


def _normalize_option(text: str) -> str:
    text = _strip_markup(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,;:!?\"'()[]")


def _match_option_text(text: str, options: Sequence[str], letters: str) -> str | None:
    """The letter of the one option whose text ``text`` states, else ``None``."""
    normalized = _normalize_option(text)
    if not normalized:
        return None
    named = [
        (letter, _normalize_option(opt)) for letter, opt in zip(letters, options, strict=False)
    ]
    exact = [letter for letter, opt in named if opt and opt == normalized]
    if len(exact) == 1:
        return exact[0]
    if exact:
        return None
    contained = [
        (letter, opt)
        for letter, opt in named
        if len(opt) > 1 and re.search(rf"(?<![a-z0-9]){re.escape(opt)}(?![a-z0-9])", normalized)
    ]
    # An option that is part of a longer matched option ("image" inside "image 2") does not count.
    contained = [
        (letter, opt)
        for letter, opt in contained
        if not any(opt != other and opt in other for _, other in contained)
    ]
    if len(contained) == 1:
        return contained[0][0]
    return None


def _leading_letter(text: str, options: Sequence[str], letters: str) -> str | None:
    """An option letter that opens ``text``: "(B) cat", "B. cat", "B) cat", "**B**", "B"."""
    match = _LEADING_LETTER_RE.match(text)
    if match is None or match.group(2) not in letters:
        return None
    letter = match.group(2)
    rest = text[match.end() :].strip()
    delimited = bool(match.group(1) or match.group(3) or match.group(4))
    if delimited or not rest:
        return letter
    # "A cat ..." opens with an article unless the rest is that option's own text.
    index = letters.index(letter)
    if index < len(options) and _normalize_option(rest) == _normalize_option(options[index]):
        return letter
    return None


def extract_mc_letter(text: str, options: Sequence[str], letters: str | None = None) -> str | None:
    """The option letter a baseline chose, or ``None`` when the response does not say.

    Tried in order: a lone letter ("B", "(b)", "**B**", "B."); the letter after the last
    "Answer:" / "the answer is" / "option" marker; a letter that opens the response ("B) cat",
    "(B) cat", "B. cat"); the option text after the marker, or the whole response, naming exactly
    one option; and finally a single distinct parenthesized or bold letter anywhere.

    :param options: The option texts in prompt order (empty when unknown).
    :param letters: The valid letters; defaults to one per option from ``A``.
    """
    if letters is None:
        letters = string.ascii_uppercase[: len(options)]
    stripped = (text or "").strip()
    if not stripped or not letters:
        return None

    lone = _LONE_LETTER_RE.match(stripped)
    if lone is not None:
        letter = lone.group(1).upper()
        if letter in letters:
            return letter

    markers = list(_MC_MARKER_RE.finditer(stripped))
    tail = stripped[markers[-1].end() :] if markers else None
    if tail is not None:
        match = _LEADING_LETTER_RE.match(tail)
        if match is not None and match.group(2) in letters:
            return match.group(2)

    letter = _leading_letter(stripped, options, letters)
    if letter is not None:
        return letter

    for candidate in (tail, stripped):
        if candidate:
            # Only the first sentence/line of a marker's tail names the answer.
            first = candidate.strip().splitlines()[0] if candidate is tail else candidate
            letter = _match_option_text(first, options, letters)
            if letter is not None:
                return letter

    marked = {a or b for a, b in _MARKED_LETTER_RE.findall(stripped)} & set(letters)
    if len(marked) == 1:
        return marked.pop()
    return None


def baseline_short_text(instance: Instance, text: str) -> str:
    """``text`` reduced to its short answer for a baseline instance, else unchanged."""
    return extract_short_answer(text) if is_baseline_instance(instance) else text


def baseline_mc_text(
    instance: Instance, text: str, options: Sequence[str], letters: str | None = None
) -> str:
    """The chosen letter for a baseline instance when one is stated, else ``text`` unchanged."""
    if not is_baseline_instance(instance):
        return text
    return extract_mc_letter(text, options, letters) or text
