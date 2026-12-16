"""Tests for shared Unicode emoji extraction helpers."""

from olmo_eval.evals.extract import has_qualified_emoji, qualified_emoji_sequences


def test_qualified_emoji_sequences_handles_unicode_variants():
    assert qualified_emoji_sequences("Plain text with © 2026 and #42.") == []
    assert qualified_emoji_sequences("1️⃣ 👩🏽‍💻 🇨🇦 🇫🇷") == ["1\u20e3", "👩🏽‍💻", "🇨🇦", "🇫🇷"]
    # Minimally qualified ZWJ sequence is included.
    assert qualified_emoji_sequences("\U0001f468\u200d\u2764\u200d\U0001f468") == [
        "\U0001f468\u200d\u2764\u200d\U0001f468"
    ]
    # Unqualified and text-presentation forms are excluded by default.
    assert qualified_emoji_sequences("❄ 🖼 🛠 1\u20e3 ❄\ufe0e ❤\ufe0e") == []
    assert has_qualified_emoji("Hello 🌿") is True
    assert has_qualified_emoji("Hello ❄\ufe0e") is False


def test_accept_unqualified_matches_requested_glyph_without_fe0f():
    assert qualified_emoji_sequences("Snow ❄", accept_unqualified=["❄️"]) == ["❄"]
    assert qualified_emoji_sequences("Museum 🖼", accept_unqualified=["🖼️"]) == ["🖼"]
    assert qualified_emoji_sequences("Tools 🛠", accept_unqualified=["🛠️"]) == ["🛠"]
    assert qualified_emoji_sequences("Step 1\u20e3", accept_unqualified=["1️⃣"]) == ["1\u20e3"]
    # Text presentation (U+FE0E) and unrelated unqualified symbols remain excluded.
    assert qualified_emoji_sequences("Snow ❄\ufe0e ©", accept_unqualified=["❄️"]) == []
