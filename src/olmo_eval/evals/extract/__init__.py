"""Answer extraction utilities for tasks."""

from .answer_format import (
    OLMO_3_ANSWER_REGEX_TEMPLATES,
    ExtractedAnswer,
    extract_answer_with_format,
)
from .code import extract_code, extract_code_before_fence, indent_code
from .emoji import has_qualified_emoji, qualified_emoji_sequences
from .math import MathExtractor, extract_math_answer, is_equiv, normalize_final_answer
from .mcq import ANSWER_LINE_PATTERN, extract_mcq_answer
from .reasoning import (
    TraceState,
    extract_think_answer,
    extract_think_answer_only,
    trace_state,
    trace_unfinished,
    visible_answer,
)
from .sanitize import sanitize_code

__all__ = [
    "ANSWER_LINE_PATTERN",
    "ExtractedAnswer",
    "OLMO_3_ANSWER_REGEX_TEMPLATES",
    "extract_answer_with_format",
    "extract_code",
    "extract_code_before_fence",
    "extract_math_answer",
    "extract_mcq_answer",
    "indent_code",
    "is_equiv",
    "MathExtractor",
    "normalize_final_answer",
    "sanitize_code",
    "extract_think_answer",
    "extract_think_answer_only",
    "has_qualified_emoji",
    "qualified_emoji_sequences",
    "TraceState",
    "trace_state",
    "trace_unfinished",
    "visible_answer",
]
