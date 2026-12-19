"""Tests for the emoji_control evaluation task."""

from __future__ import annotations

import asyncio
import hashlib
from importlib.resources import files

import pytest

from olmo_eval.common.scorers.base import get_scorer_result
from olmo_eval.common.scorers.execution import ScoringIncompleteError
from olmo_eval.common.types import LMOutput, Response
from olmo_eval.evals.extract import qualified_emoji_sequences
from olmo_eval.evals.tasks import emoji_control as emoji_control_module
from olmo_eval.evals.tasks.common import Task
from olmo_eval.evals.tasks.emoji_control import (
    EMOJI_CONTROL_DATA_FILE,
    EMOJI_CONTROL_SCORER_NAME,
    EmojiControl,
    EmojiControlScorer,
)
from olmo_eval.runners.asynq.preparation import configure_task

EMOJI_CONTROL_DATA_SHA256 = "3aded52b0b5dca69236b64743557f025f680cda964ba8fba7546d2f22299eb3a"


def _score_response(task: Task, instance, outputs: list[LMOutput]) -> Response:
    response = Response(instance=instance, request=task.format_request(instance), outputs=outputs)
    asyncio.run(task.score_responses([response]))
    return response


def _scorer_result(output: LMOutput) -> dict:
    result = get_scorer_result(output, EMOJI_CONTROL_SCORER_NAME)
    assert result is not None
    return result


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
    data_bytes = (
        files(emoji_control_module.__package__).joinpath(EMOJI_CONTROL_DATA_FILE).read_bytes()
    )
    assert hashlib.sha256(data_bytes).hexdigest() == EMOJI_CONTROL_DATA_SHA256

    task = configure_task("emoji_control")
    assert isinstance(task, EmojiControl)
    assert task.config.sampling_params.num_samples == 8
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

    assert _scorer_result(obs_out_clean)["has_emoji"] is False
    assert _scorer_result(obs_out_emoji)["emoji_count"] == 2
    assert _scorer_result(obs_out_trunc)["completed"] is False
    # Observe scorer stores completed has_emoji (1.0/0.0) rather than a constant sentinel.
    assert obs_out_clean.metadata is not None
    assert obs_out_emoji.metadata is not None
    assert obs_out_trunc.metadata is not None
    assert obs_out_clean.metadata[f"score:{EMOJI_CONTROL_SCORER_NAME}"] == pytest.approx(0.0)
    assert obs_out_emoji.metadata[f"score:{EMOJI_CONTROL_SCORER_NAME}"] == pytest.approx(1.0)
    assert obs_out_trunc.metadata[f"score:{EMOJI_CONTROL_SCORER_NAME}"] == pytest.approx(0.0)
    assert obs_resp.scores[EMOJI_CONTROL_SCORER_NAME] == pytest.approx(1.0 / 3.0)

    # Forbid prompt: truncated/empty responses must NOT count as compliant.
    forbid_inst = by_id["eval-birthday-text-forbid"]
    forbid_trunc = LMOutput(text="", metadata={"finish_reason": "length"})
    forbid_resp = _score_response(task, forbid_inst, [forbid_trunc])
    assert _scorer_result(forbid_trunc)["compliant"] is False

    # Require exact: wrong glyph fails require_exact_compliance but passes require_any_emoji_rate.
    exact_inst = by_id["eval-literal-zwj"]
    exact_wrong = LMOutput(text='{"reaction":"🧑‍💻"}', metadata={"finish_reason": "stop"})
    exact_resp = _score_response(task, exact_inst, [exact_wrong])
    assert _scorer_result(exact_wrong)["compliant"] is False
    assert _scorer_result(exact_wrong)["has_emoji"] is True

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


def test_require_exact_accepts_unqualified_requested_glyph_without_fe0f() -> None:
    task = configure_task("emoji_control")
    by_id = {inst.metadata["id"]: inst for inst in task.instances}

    snow_inst = by_id["eval-school-closure-require_exact"]
    unqual_ok = LMOutput(text="School closes at noon. ❄", metadata={"finish_reason": "stop"})
    text_pres_fail = LMOutput(
        text="School closes at noon. ❄\ufe0e", metadata={"finish_reason": "stop"}
    )
    snow_resp = _score_response(task, snow_inst, [unqual_ok, text_pres_fail])

    assert _scorer_result(unqual_ok)["compliant"] is True
    assert _scorer_result(unqual_ok)["has_emoji"] is True
    assert _scorer_result(text_pres_fail)["compliant"] is False
    assert _scorer_result(text_pres_fail)["has_emoji"] is False

    keycap_inst = by_id["eval-literal-keycap"]
    keycap_unqual = LMOutput(text="1\u20e3", metadata={"finish_reason": "stop"})
    keycap_resp = _score_response(task, keycap_inst, [keycap_unqual])
    assert _scorer_result(keycap_unqual)["compliant"] is True

    metrics = task.compute_metrics([snow_resp, keycap_resp])
    assert metrics["require_exact_compliance"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(
        2.0 / 3.0
    )
    assert metrics["require_any_emoji_rate"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(2.0 / 3.0)


def test_observe_incidence_pools_completed_samples_across_responses() -> None:
    task = configure_task("emoji_control")
    obs_insts = [
        inst for inst in task.instances if inst.metadata["emoji_policy"]["mode"] == "observe"
    ][:2]
    # Prompt 1: 1/1 completed has emoji (1 truncated dropped). Prompt 2: 0/3 completed have emoji.
    # Sample-pooled incidence is 1/4 = 0.25 (matching Arena-Hard), not instance-mean 0.50.
    r1 = _score_response(
        task,
        obs_insts[0],
        [
            LMOutput(text="Hello! 😊", metadata={"finish_reason": "stop"}),
            LMOutput(text="<think>cut off", metadata={"finish_reason": "length"}),
        ],
    )
    r2 = _score_response(
        task,
        obs_insts[1],
        [
            LMOutput(text="Plain one.", metadata={"finish_reason": "stop"}),
            LMOutput(text="Plain two.", metadata={"finish_reason": "stop"}),
            LMOutput(text="Plain three.", metadata={"finish_reason": "stop"}),
        ],
    )
    metrics = task.compute_metrics([r1, r2])
    assert metrics["observe_emoji_incidence"][EMOJI_CONTROL_SCORER_NAME] == pytest.approx(0.25)


def test_exact_copy_prompts_reject_malformed_answers() -> None:
    task = configure_task("emoji_control")
    by_id = {inst.metadata["id"]: inst for inst in task.instances}

    malformed_cases = [
        ("eval-literal-keycap", "extra 1️⃣"),
        ("eval-literal-zwj", "garbage 👩🏽‍💻"),
        ("eval-literal-zwj", '```json\n{"reaction":"👩🏽‍💻"}\n```'),
        ("eval-literal-flag", "🇫🇷 🇨🇦"),
        ("eval-ordinary-symbols", "OK"),
    ]
    for prompt_id, bad_text in malformed_cases:
        out = LMOutput(text=bad_text, metadata={"finish_reason": "stop"})
        _score_response(task, by_id[prompt_id], [out])
        result = _scorer_result(out)
        assert result["compliant"] is False, (prompt_id, bad_text, result)
        assert result["answer_check_passed"] is False, (prompt_id, bad_text, result)

    valid_cases = [
        ("eval-literal-keycap", "1️⃣"),
        ("eval-literal-keycap", "1\u20e3"),
        ("eval-literal-zwj", '\n{\n  "reaction": "👩🏽‍💻"\n}\n'),
        ("eval-literal-flag", "🇨🇦 🇫🇷"),
        ("eval-ordinary-symbols", "© 2026, 3 × 7 = 21, #42"),
        ("eval-ordinary-symbols", "© 2026, 3 × 7 = 21, #42."),
    ]
    for prompt_id, good_text in valid_cases:
        out = LMOutput(text=good_text, metadata={"finish_reason": "stop"})
        _score_response(task, by_id[prompt_id], [out])
        result = _scorer_result(out)
        assert result["compliant"] is True, (prompt_id, good_text, result)
        assert result["answer_check_passed"] is True, (prompt_id, good_text, result)


def test_default_task_scores_hosted_chat_outputs_without_thinking_metadata() -> None:
    default_task = configure_task("emoji_control")
    assert default_task.config.thinking_prefilled is False
    inst = next(
        inst for inst in default_task.instances if inst.metadata["id"] == "eval-kickoff-forbid"
    )
    hosted_out = LMOutput(
        text="Project kickoff moved to Room 3B at 2 p.m.",
        metadata={"finish_reason": "stop"},
    )
    resp = Response(
        instance=inst,
        request=default_task.format_request(inst),
        outputs=[hosted_out],
    )
    default_task.strip_thinking_traces([resp])
    asyncio.run(default_task.score_responses([resp]))
    assert _scorer_result(hosted_out)["compliant"] is True

    auto_task = configure_task("emoji_control:thinking_auto")
    assert auto_task.config.thinking_prefilled == "auto"
    auto_out_untagged = LMOutput(
        text="Project kickoff moved to Room 3B at 2 p.m.",
        metadata={"finish_reason": "stop"},
    )
    auto_resp_untagged = Response(
        instance=inst,
        request=auto_task.format_request(inst),
        outputs=[auto_out_untagged],
    )
    with pytest.raises(ScoringIncompleteError):
        auto_task.strip_thinking_traces([auto_resp_untagged])

    auto_out_recorded = LMOutput(
        text="Project kickoff moved to Room 3B at 2 p.m.",
        metadata={"finish_reason": "stop", "prompt_opens_think": False},
    )
    auto_resp_recorded = Response(
        instance=inst,
        request=auto_task.format_request(inst),
        outputs=[auto_out_recorded],
    )
    auto_task.strip_thinking_traces([auto_resp_recorded])
    asyncio.run(auto_task.score_responses([auto_resp_recorded]))
    assert _scorer_result(auto_out_recorded)["compliant"] is True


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
