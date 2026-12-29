"""Answer extraction for third-party baselines on the image-QA benchmarks.

Molmo/OLMo checkpoints answer these benchmarks tersely (a letter, a word), which is what the
vendored scorers expect. Baselines run under ``-o prompt_templates=<baseline family>`` often
answer in a sentence or with markdown ("**Answer:** 42.", "The answer is (C) because ..."), so
their text is reduced to the answer first and then handed to the same scorers; the metric
definitions do not change. Both extractors are conservative: when nothing matches, the text goes
to the scorer as it is (the multiple-choice scorers have their own vendored fallback parsers).

A model that explains first and answers last ("... so the value is 186,600 GBP.\n\n186600",
"... corresponds to option D.\n\nD") is read from its final paragraph, ``\\boxed{...}`` is
unwrapped, and a sentence with a single bold span ("... is **6/7**.") is read from that span. A
one-paragraph answer with none of these is handled exactly as before.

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
    "normalize_numeric_answer",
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


#: ``\\boxed{...}``, the final-answer convention of reasoning models (one level of nested braces).
_BOXED_RE = re.compile(r"\\boxed\{\s*((?:[^{}]|\{[^{}]*\})*?)\s*\}")
_LATEX_TEXT_RE = re.compile(r"\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
#: A paragraph that is one bold span and nothing else: "**1970**".
_ALL_BOLD_RE = re.compile(r"^\*\*([^*\n]+)\*\*$")
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n\s*")
#: A final paragraph longer than this is not a short answer.
_MAX_FINAL_ANSWER_WORDS = 10
#: A bold span longer than this is emphasis, not the answer.
_MAX_BOLD_ANSWER_WORDS = 6
_THOUSANDS = " ,\u00a0\u202f"
#: A number with optional currency, thousands separators, percent sign and up to four unit words:
#: "186,600 GBP", "12 000", "70.535 million", "$3.00", "40.3%", "12,000 million U.S. dollars".
_NUMERIC_ANSWER_RE = re.compile(
    r"^(?:about|approximately|around|roughly|~)?\s*[$€£¥]?\s*"
    rf"(-?\d{{1,3}}(?:[{_THOUSANDS}]\d{{3}})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"
    r"\s*(%)?((?:\s*[A-Za-z$€£¥.]+){0,4})\s*$",
    re.IGNORECASE,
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


def _unbox(text: str) -> str | None:
    """The content of the last ``\\boxed{...}`` in ``text`` (``\\text{...}`` unwrapped)."""
    boxed = _BOXED_RE.findall(text)
    if not boxed:
        return None
    return _LATEX_TEXT_RE.sub(r"\1", boxed[-1]).strip()


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _PARAGRAPH_BREAK_RE.split(text.strip()) if p.strip()]


def _final_paragraph(text: str) -> str | None:
    """The one-line last paragraph of a response with several paragraphs, else ``None``."""
    paragraphs = _paragraphs(text)
    if len(paragraphs) < 2 or "\n" in paragraphs[-1]:
        return None
    return paragraphs[-1]


def extract_short_answer(text: str) -> str:
    """The short answer in a baseline's response.

    Tried in order: the content of the last ``\\boxed{...}``; a first paragraph that is one bold
    span, with the explanation after it ("**1970**\n\nAccording to ..."); the text after the
    last "Answer:" / "Final answer:" / "the answer is" marker (its first line); the final
    paragraph, when the response has several and the last is one short line, shorter than what
    precedes it (reasoning, then the answer on its own); and the one bold span of a response
    that has exactly one ("... is **6/7**."). Markdown emphasis, wrapping quotes and a
    sentence-final period are removed. A one-line response with none of these is only cleaned
    that way, and any other multi-line response is returned unchanged for the scorer's own
    cleanup.
    """
    stripped = text.strip()
    boxed = _unbox(stripped)
    if boxed:
        return _strip_trailing_period(_strip_markup(boxed))
    paragraphs = _paragraphs(stripped)
    lead = _ALL_BOLD_RE.match(paragraphs[0]) if len(paragraphs) > 1 else None
    if lead is not None:
        return extract_short_answer(lead.group(1))
    markers = list(_ANSWER_MARKER_RE.finditer(stripped))
    if markers:
        tail = _strip_markup(stripped[markers[-1].end() :])
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        if lines:
            return _strip_trailing_period(_strip_markup(lines[0]))
    final = _final_paragraph(stripped)
    if (
        final is not None
        and len(final.split()) <= _MAX_FINAL_ANSWER_WORDS
        and len(final) < len(stripped) - len(final) - 1
    ):
        return _strip_trailing_period(_strip_markup(final))
    bold = {span.strip() for span in _BOLD_RE.findall(stripped)}
    if len(bold) == 1:
        span = _strip_trailing_period(_strip_markup(bold.pop()))
        if span and not span.endswith(":") and len(span.split()) <= _MAX_BOLD_ANSWER_WORDS:
            return span
    if "\n" in stripped:
        return text
    return _strip_trailing_period(_strip_markup(stripped))


def _as_number(text: str) -> float | None:
    try:
        return float(text.strip().rstrip("%").replace(",", ""))
    except ValueError:
        return None


def normalize_numeric_answer(text: str, references: Sequence[str]) -> str:
    """A numeric answer written with separators or a unit, reduced to the bare number.

    Applies only when every reference is itself a bare number (optionally with ``%``) and
    ``text`` is one number with thousands separators, a currency sign and/or a few unit words:
    "186,600 GBP" and "186 600" become "186600", "70.535 million" becomes "70.535". A percent
    sign is kept ("40.3 %" becomes "40.3%"). Anything else is returned unchanged.
    """
    references = [str(ref) for ref in references]
    if not references or any(_as_number(ref) is None for ref in references):
        return text
    match = _NUMERIC_ANSWER_RE.match(text.strip())
    if match is None:
        return text
    return re.sub(rf"[{_THOUSANDS}]", "", match.group(1)) + (match.group(2) or "")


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


def _closing_letter(paragraph: str, options: Sequence[str], letters: str) -> str | None:
    """The letter a final paragraph states and nothing else: "D", "**B**", "Answer: (D)",
    "(C) Point C" or "B. Prefrontal cortex" (the letter followed by that option's own text)."""
    markers = list(_MC_MARKER_RE.finditer(paragraph))
    if markers:
        paragraph = paragraph[markers[-1].end() :]
    lone = _LONE_LETTER_RE.match(paragraph)
    if lone is not None:
        letter = lone.group(1).upper()
        return letter if letter in letters else None
    match = _LEADING_LETTER_RE.match(paragraph)
    if match is None or match.group(2) not in letters:
        return None
    letter = match.group(2)
    index = letters.index(letter)
    rest = _normalize_option(paragraph[match.end() :])
    if index < len(options) and rest and rest == _normalize_option(options[index]):
        return letter
    return None


def extract_mc_letter(text: str, options: Sequence[str], letters: str | None = None) -> str | None:
    """The option letter a baseline chose, or ``None`` when the response does not say.

    Tried in order: a lone letter ("B", "(b)", "**B**", "B."); a boxed letter
    (``\\boxed{B}``); the letter that is all of the final paragraph of a response with several
    ("...\n\nD", "...\n\n(C) Point C" with option C's own text); the letter after the last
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

    boxed = _unbox(stripped)
    if boxed:
        lone = _LONE_LETTER_RE.match(boxed)
        if lone is not None and lone.group(1).upper() in letters:
            return lone.group(1).upper()

    # Reasoning, then the answer as its own last paragraph: "...\n\nD", "...\n\n(C) Point C".
    final = _final_paragraph(stripped)
    if final is not None:
        letter = _closing_letter(final, options, letters)
        if letter is not None:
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
