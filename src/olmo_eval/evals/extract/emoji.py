"""Unicode emoji detection utilities shared across emoji evaluation tasks."""

from __future__ import annotations

from collections.abc import Collection

import emoji

_QUALIFIED_EMOJI_STATUSES = {
    emoji.STATUS["fully_qualified"],
    emoji.STATUS["minimally_qualified"],
}


def qualified_emoji_sequences(
    text: str,
    *,
    accept_unqualified: Collection[str] = (),
) -> list[str]:
    """Return normalized Unicode emoji sequences found in ``text``.

    Matches fully and minimally qualified sequences via
    ``emoji.analyze(..., join_emoji=False)``, excluding text-presentation
    (``U+FE0E``) forms and stripping ``U+FE0F`` for comparison.

    When ``accept_unqualified`` is given, unqualified matches whose
    ``U+FE0F``-stripped form is in that collection are also returned (still
    excluding ``U+FE0E``). This lets explicit-request scorers accept a
    requested glyph whose variation selector was dropped by a model or
    tokenizer without loosening general emoji detection.
    """
    allowed_unqualified = {glyph.replace("\ufe0f", "") for glyph in accept_unqualified}
    matches: list[str] = []
    for token in emoji.analyze(text, join_emoji=False):
        match = token.value
        if not isinstance(match, emoji.EmojiMatch) or match.data is None:
            continue
        if text.startswith("\ufe0e", match.end):
            continue
        normalized = token.chars.replace("\ufe0f", "")
        status = match.data["status"]
        if status in _QUALIFIED_EMOJI_STATUSES or (
            status == emoji.STATUS["unqualified"] and normalized in allowed_unqualified
        ):
            matches.append(normalized)
    return matches


def has_qualified_emoji(text: str) -> bool:
    """Return whether ``text`` contains at least one qualified Unicode emoji."""
    return bool(qualified_emoji_sequences(text))
