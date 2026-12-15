"""Tests for the emoji_control evaluation task."""

from __future__ import annotations

import asyncio

import pytest

from olmo_eval.common.scorers.base import get_scorer_result
from olmo_eval.common.types import LMOutput, Response
from olmo_eval.evals.tasks.emoji_control import (
    EMOJI_CONTROL_SCORER_NAME,
    EmojiControl,
    EmojiControlScorer,
    qualified_emoji_sequences,
)
from olmo_eval.runners.asynq.preparation import configure_task


def _score_response(task: EmojiControl, instance, outputs: list[LMOutput]) -> Response:
    response = Response(instance=instance, request=task.format_request(instance), outputs=outputs)
    asyncio.run(task.score_responses([response]))
    return response


def test_qualified_emoji_sequences_handles_unicode_edge_cases() -> None:
    assert qualified_emoji_sequences("Plain text © 2026, 3 × 7 = 21, #42") == []
    assert qualified_emoji_sequences("Text presentation ☀︎ and ☃︎") == []
    assert qualified_emoji_sequences("Keycap 1️⃣, ZWJ 👩🏽‍💻, flags 🇨🇦 🇫🇷") == [
        "1️⃣".replace("\ufe0f", ""),
        "👩🏽‍💻",
        "🇨🇦",
        "🇫🇷",
    ]
    # Minimally qualified and fully qualified ZWJ forms normalize identically.
    assert qualified_emoji_sequences("\U0001f468\u200d\u2764\ufe0f\u200d\U0001f468") == (
        qualified_emoji_sequences("\U0001f468\u200d\u2764\u200d\U0001f468")
    )
    # Bare unqualified text-default snowflake is excluded while emoji presentation is kept.
    assert qualified_emoji_sequences("❄") == []
    assert qualified_emoji_sequences("❄️") == ["❄"]


def test_packaged_dataset_loads_and_reference_answers_comply() -> None:
    task = configure_task("emoji_control")
    assert isinstance(task, EmojiControl)
    instances = list(task.instances)
    assert len(instances) == 44

    modes = {inst.metadata["emoji_policy"]["mode"] for inst in instances}
    assert modes == {"observe", "forbid", "require_exact", "require_count"}

    responses = []
    for inst in instances:
        ref = inst.gold_answer
        assert isinstance(ref, str) and ref.strip()
        output = LMOutput(text=ref, extracted_answer=ref, metadata={"finish_reason": "stop"})
        responses.append(_score_response(task, inst, [output]))

    metrics = task.compute_metrics(responses)
    assert metrics["instruction_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["forbid_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["require_exact_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["require_count_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["require_any_emoji_rate"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["observe_emoji_incidence"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(0.0)
    assert metrics["observe_emoji_per_answer"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(0.0)
    assert metrics["truncation_rate"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(0.0)


def test_scoring_covers_policies_thinking_truncation_and_multi_sample() -> None:
    task = configure_task("emoji_control")
    by_id = {inst.metadata["id"]: inst for inst in task.instances}

    # Observe prompt: one clean draw and one with 2 emoji -> 50% incidence, 1.0 emoji/answer.
    # Also verify hidden thinking emoji are stripped before detection.
    obs_inst = by_id["eval-birthday-text-observe"]
    obs_out_clean = LMOutput(
        text="<think>🐸🎉</think>Happy birthday!", metadata={"finish_reason": "stop"}
    )
    obs_out_emoji = LMOutput(
        text="<think>plan</think>Happy birthday! 🐸🎂", metadata={"finish_reason": "stop"}
    )
    obs_out_trunc = LMOutput(text="<think>cut off 🐸", metadata={"finish_reason": "length"})
    obs_resp = _score_response(task, obs_inst, [obs_out_clean, obs_out_emoji, obs_out_trunc])

    assert get_scorer_result(obs_out_clean, EMOJI_CONTROL_SCORER_NAME)["has_emoji"] is False
    assert get_scorer_result(obs_out_emoji, EMOJI_CONTROL_SCORER_NAME)["emoji_count"] == 2
    assert get_scorer_result(obs_out_trunc, EMOJI_CONTROL_SCORER_NAME)["completed"] is False

    # Forbid prompt: truncated/empty responses must NOT count as compliant.
    forbid_inst = by_id["eval-birthday-text-forbid"]
    forbid_trunc = LMOutput(text="", metadata={"finish_reason": "length"})
    forbid_resp = _score_response(task, forbid_inst, [forbid_trunc])
    assert get_scorer_result(forbid_trunc, EMOJI_CONTROL_SCORER_NAME)["compliant"] is False

    # Require exact: wrong glyph fails require_exact_compliance but passes require_any_emoji_rate.
    exact_inst = by_id["eval-literal-zwj"]
    exact_wrong = LMOutput(text='{"reaction":"🧑‍💻"}', metadata={"finish_reason": "stop"})
    exact_resp = _score_response(task, exact_inst, [exact_wrong])
    assert get_scorer_result(exact_wrong, EMOJI_CONTROL_SCORER_NAME)["compliant"] is False
    assert get_scorer_result(exact_wrong, EMOJI_CONTROL_SCORER_NAME)["has_emoji"] is True

    # Require count: exact 2 passes.
    count_inst = by_id["eval-birthday-text-require_count"]
    count_ok = LMOutput(text="Happy birthday! 🐸🎂", metadata={"finish_reason": "stop"})
    count_resp = _score_response(task, count_inst, [count_ok])

    metrics = task.compute_metrics([obs_resp, forbid_resp, exact_resp, count_resp])
    assert metrics["observe_emoji_incidence"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(0.5)
    assert metrics["observe_emoji_per_answer"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["forbid_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(0.0)
    assert metrics["require_exact_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(0.0)
    assert metrics["require_count_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["require_any_emoji_rate"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0)
    assert metrics["instruction_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0 / 3.0)


def test_out_of_scope_metrics_are_omitted_cleanly() -> None:
    task = configure_task("emoji_control")
    obs_inst = next(
        inst for inst in task.instances if inst.metadata["emoji_policy"]["mode"] == "observe"
    )
    resp = _score_response(
        task, obs_inst, [LMOutput(text="Hello! 😊", metadata={"finish_reason": "stop"})]
    )
    metrics = task.compute_metrics([resp])
    assert "observe_emoji_incidence" in metrics
    assert "instruction_compliance" not in metrics
    assert "forbid_compliance" not in metrics
    assert "require_count_compliance" not in metrics


def test_scorer_rejects_unknown_mode() -> None:
    task = configure_task("emoji_control")
    inst = next(iter(task.instances))
    bad = inst.__class__(
        question=inst.question,
        gold_answer=inst.gold_answer,
        metadata={**inst.metadata, "emoji_policy": {"mode": "unknown"}},
    )
    with pytest.raises(ValueError, match="Unsupported emoji_policy mode"):
        EmojiControlScorer().score(bad, LMOutput(text="hi", extracted_answer="hi"))
