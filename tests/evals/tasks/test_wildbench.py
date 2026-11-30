"""Tests for the WildBench tasks."""

import asyncio
import hashlib
import json
import logging
import random
import re
from dataclasses import replace

import pytest
from click.testing import CliRunner

from olmo_eval.cli import tasks as tasks_command
from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.scorers.base import get_scorer_result, set_scorer_result
from olmo_eval.common.scorers.llm_judge import JudgeParseError
from olmo_eval.common.types import Instance, LMOutput, LMRequest, RequestType, Response, Split
from olmo_eval.data import DataLoader
from olmo_eval.evals.tasks import wildbench
from olmo_eval.evals.tasks.common import get_task, task_exists
from olmo_eval.evals.tasks.constants.wildbench import PAIRWISE_TEMPLATE, SCORE_TEMPLATE
from olmo_eval.evals.tasks.wildbench import (
    EMPTY_RESPONSE,
    JUDGE_ATTEMPTS,
    OUTPUTS_REVISION,
    REFERENCE_MODELS,
    WILDBENCH_JUDGE,
    WILDBENCH_REVISION,
    WBRewardMetric,
    WBRewardTaskMacroMetric,
    WBScoreMetric,
    WBScoreTaskMacroMetric,
    WildBenchRewardScorer,
    WildBenchScoreScorer,
    clear_output,
    judge_value,
    pairwise_prompt,
    pairwise_reward,
    parse_choice,
    parse_score,
    score_prompt,
    shorten,
)
from olmo_eval.runners.io.builders import build_predictions
from olmo_eval.runners.processing.utils import compute_task_hash

BASE_SPECS = ("wildbench_score", "wildbench_reward")
SPECS = (*BASE_SPECS, *(f"{spec}:thinking" for spec in BASE_SPECS))
SCORE = "wildbench_score_judge"
REWARD = "wildbench_reward_judge"
JUDGES = {"wildbench_score": wildbench._SCORE_JUDGE, "wildbench_reward": wildbench._REWARD_JUDGE}
DEFAULT_JUDGE_CONFIG = {
    "model": "gpt-5-mini-2025-08-07",
    "max_tokens": 8192,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "response_format": {"type": "json_object"},
}

DOC = {
    "id": "ae006110bb364606",
    "session_id": "ae006110bb364606",
    "conversation_input": [
        {"role": "user", "content": "Write a haiku about rain."},
        {"role": "assistant", "content": "Soft rain on the roof."},
        {"role": "user", "content": "Now one about snow."},
    ],
    "references": {"gpt-4": "unused"},
    "length": 2,
    "checklist": ["Is it a haiku?", "Is it about snow?"],
    "intent": "The user wants a haiku.",
    "primary_tag": "Creative Writing",
    "secondary_tags": ["Editing", "Reasoning"],
}


def _doc(session_id: str, **fields) -> dict:
    return {**DOC, "id": session_id, "session_id": session_id, **fields}


def _output(text: str) -> LMOutput:
    """An output with its answer extracted, as the task does before scoring."""
    output = LMOutput(text=text)
    output.extracted_answer = get_task("wildbench_score").extract_answer(output)
    return output


def _judge(replies):
    """A judge that replies by what its prompt holds, recording every prompt it receives.

    ``replies`` is one reply for every prompt, or maps a text in the prompt to its reply; a
    reply given as a list is used once per call, in order. A prompt that matches nothing
    makes the judge fail, as an unavailable API would.
    """
    calls: list[str] = []

    async def judge(prompt: str, *, system_prompt: str | None = None) -> str:
        calls.append(prompt)
        if isinstance(replies, str):
            return replies
        for marker, reply in replies.items():
            if marker in prompt:
                return reply.pop(0) if isinstance(reply, list) else reply
        raise RuntimeError("judge unavailable")

    return judge, calls


@pytest.fixture
def patch_judge(monkeypatch):
    """Swap the judge callable on the scorer shared by a task's registered metrics."""

    def apply(spec: str, judge) -> None:
        monkeypatch.setitem(JUDGES[spec].__dict__, "judge_fn", judge)

    return apply


def _with_references(instance: Instance, response_is_a: bool = True, **references) -> Instance:
    instance.metadata["references"] = {
        "gpt4t": "GPT answer.",
        "haiku": "Haiku answer.",
        "llama": "Llama answer.",
        **references,
    }
    instance.metadata["response_is_a"] = response_is_a
    return instance


def _reward_instance(response_is_a: bool = True, **references) -> Instance:
    return _with_references(
        get_task("wildbench_reward").process_doc(DOC), response_is_a, **references
    )


def _response(task, instance: Instance, text: str) -> Response:
    return Response(
        instance=instance, request=task.format_request(instance), outputs=[LMOutput(text=text)]
    )


def _verdicts(output: LMOutput, judge: str) -> dict | None:
    """The verdicts a judge recorded on an output; None if it recorded that it had none."""
    result = get_scorer_result(output, judge)
    assert result is not None, f"{judge} recorded nothing"
    return result["verdicts"]


def _raw(output: LMOutput, judge: str):
    result = get_scorer_result(output, judge)
    assert result is not None, f"{judge} recorded nothing"
    return result["raw_judge_response"]


def _judged(verdicts: dict | None, judge: str, task: tuple[str, ...] = ("creative",)) -> Response:
    """A response whose verdicts by ``judge`` have already been recorded."""
    output = LMOutput(text="a")
    set_scorer_result(output, judge, {"verdicts": verdicts, "raw_judge_response": None})
    return Response(
        instance=Instance(question="q", metadata={"task": list(task)}),
        request=LMRequest(request_type=RequestType.CHAT, messages=()),
        outputs=[output],
    )


def _scored(score: float, task=("creative",), empty: bool = False) -> Response:
    return _judged({"score": score, "empty_response": empty}, SCORE, task)


def _rewarded(rewards: dict, task=("creative",)) -> Response:
    """``rewards`` maps a reference to its (reward, reward_k500)."""
    verdicts = {
        ref: {"choice": "A+", "skipped": None, "reward": r, "reward_k500": k}
        for ref, (r, k) in rewards.items()
    }
    return _judged(verdicts, REWARD, task)


class TestRegistration:
    @pytest.mark.parametrize("spec", SPECS)
    def test_specs_are_registered_chat_tasks(self, spec):
        assert task_exists(spec)
        assert get_task(spec).request_type == RequestType.CHAT

    def test_cli_lists_the_tasks_and_variants(self):
        result = CliRunner().invoke(tasks_command, ["-f", "wildbench"])

        assert result.exit_code == 0
        for name in (*BASE_SPECS, "thinking"):
            assert name in result.output

    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_data_is_pinned(self, spec):
        config = get_task(spec).config
        source = config.get_data_source()

        assert config.split == Split.TEST
        assert (source.path, source.subset, source.revision, source.split) == (
            "allenai/WildBench",
            "v2",
            WILDBENCH_REVISION,
            "test",
        )
        assert re.fullmatch(r"[0-9a-f]{40}", WILDBENCH_REVISION)
        assert re.fullmatch(r"[0-9a-f]{40}", OUTPUTS_REVISION)

    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_sampling_follows_the_reference(self, spec):
        params = get_task(spec).config.sampling_params

        assert (params.temperature, params.top_p, params.max_tokens) == (0.0, 1.0, 4096)

    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_thinking_variant_lifts_the_token_limit(self, spec):
        params = get_task(f"{spec}:thinking").config.sampling_params

        assert (params.temperature, params.top_p, params.max_tokens) == (0.6, 0.95, None)

    def test_score_metrics(self):
        config = get_task("wildbench_score").config

        assert [m.name for m in config.metrics] == [
            "any__any__wb_score_task_macro",
            "any__any__wb_score",
            "task__creative__wb_score",
            "task__planning_reasoning__wb_score",
            "task__math_data__wb_score",
            "task__info_advice__wb_score",
            "task__coding__wb_score",
        ]
        assert config.get_primary_metric().name == "any__any__wb_score_task_macro"
        assert {m.display_format() for m in config.metrics} == {"raw"}

    def test_reward_metrics(self):
        config = get_task("wildbench_reward").config

        assert [m.name for m in config.metrics] == [
            "any__any__reward_mix",
            "any__any__reward_mix_k500",
            "any__any__reward_mix_task_macro",
            "any__any__reward_gpt4t",
            "any__any__reward_gpt4t_k500",
            "any__any__reward_haiku",
            "any__any__reward_haiku_k500",
            "any__any__reward_llama",
            "any__any__reward_llama_k500",
        ]
        assert config.get_primary_metric().name == "any__any__reward_mix"
        assert {m.display_format() for m in config.metrics} == {"raw"}

    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_every_metric_shares_the_tasks_judge(self, spec):
        config = get_task(spec).config

        assert {id(metric.scorer()) for metric in config.metrics} == {id(JUDGES[spec])}
        assert config.get_primary_metric().scorer() is JUDGES[spec]

    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_declares_the_judge_api_key(self, spec):
        task = get_task(spec)

        assert task.judged
        assert task.config.required_secrets == ("OPENAI_API_KEY",)

    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_default_judge_settings_reach_the_task_config(self, spec):
        serialized = get_task(spec).config.to_dict()

        judge_fns = [metric["scorer"]["judge_fn"] for metric in serialized["metrics"]]
        assert all(
            {key: fn[key] for key in DEFAULT_JUDGE_CONFIG} == DEFAULT_JUDGE_CONFIG
            for fn in judge_fns
        )
        assert serialized["answer_extractor"] == "extract_final_answer"

    def test_default_judge_is_a_dated_snapshot(self):
        assert re.fullmatch(r"gpt-5-mini-\d{4}-\d{2}-\d{2}", WILDBENCH_JUDGE.model)

    def test_every_spec_has_its_own_task_hash(self):
        hashes = {compute_task_hash(get_task(spec).config.to_dict()) for spec in SPECS}
        assert len(hashes) == len(SPECS)

    @pytest.mark.parametrize(
        ("override", "changed"),
        [
            # The default effort belongs to the default model
            ({"judge_model": "gpt-5.5"}, {"model": "gpt-5.5", "reasoning_effort": None}),
            ({"judge_reasoning_effort": "high"}, {"reasoning_effort": "high"}),
            ({"judge_max_tokens": 64}, {"max_tokens": 64}),
            ({"judge_temperature": 0.5}, {"temperature": 0.5}),
        ],
        ids=["model", "reasoning-effort", "max-tokens", "temperature"],
    )
    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_a_judge_override_sets_the_judge_that_grades(self, spec, override, changed):
        task = get_task(spec, override)

        (judge,) = task._get_scorers().values()
        assert type(judge) is type(JUDGES[spec])
        assert judge is not JUDGES[spec]
        assert judge.name == JUDGES[spec].name
        assert {id(metric.scorer()) for metric in task.config.metrics} == {id(judge)}
        assert task.config.get_primary_metric().scorer() is judge
        # The overridden judge is still asked for JSON
        assert judge.judge_fn.__dict__["judge_config"] == {**DEFAULT_JUDGE_CONFIG, **changed}

    def test_the_judge_environment_override_applies(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        (judge,) = get_task("wildbench_reward")._get_scorers().values()

        config = judge.judge_fn.__dict__["judge_config"]
        assert (config["model"], config["reasoning_effort"]) == ("gpt-5.5", "high")
        assert config["response_format"] == {"type": "json_object"}

    def test_task_hash_tracks_a_judge_override(self):
        default = get_task("wildbench_score").config.to_dict()
        overridden = get_task("wildbench_score", {"judge_model": "gpt-5.5"}).config.to_dict()

        assert compute_task_hash(overridden) != compute_task_hash(default)
        assert {metric["scorer"]["judge_fn"]["model"] for metric in overridden["metrics"]} == {
            "gpt-5.5"
        }
        assert overridden["primary_metric"]["scorer"]["judge_fn"]["model"] == "gpt-5.5"


class TestTemplates:
    @pytest.mark.parametrize(
        "template,sha",
        [
            (SCORE_TEMPLATE, "4ee5dd146c8c24785903edad16e8c90b5cd64a7f"),
            (PAIRWISE_TEMPLATE, "f00b6e82d9e711234de85ea6da71f808413e450d"),
        ],
        ids=["score", "pairwise"],
    )
    def test_templates_match_the_reference_files(self, template, sha):
        """The templates hash to the reference files' git blob ids."""
        data = template.encode("utf-8")

        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == sha


class TestInstances:
    def test_conversation_and_judge_context(self):
        instance = get_task("wildbench_score").process_doc(DOC)

        assert instance.metadata["history"] == (
            "USER: Write a haiku about rain.\n\nASSISTANT: Soft rain on the roof.\n\n"
        )
        assert instance.metadata["last_query"] == "Now one about snow."
        assert instance.metadata["task"] == ["creative", "planning_reasoning"]

    def test_request_is_the_whole_conversation(self):
        task = get_task("wildbench_score")
        request = task.format_request(task.process_doc(DOC))

        assert request.messages == tuple(
            {"role": t["role"], "content": t["content"]} for t in DOC["conversation_input"]
        )
        assert request.system_prompt is None

    def test_a_conversation_must_end_with_a_user_turn(self):
        doc = _doc("x", conversation_input=DOC["conversation_input"][:2])

        with pytest.raises(ValueError, match="does not end with a user turn"):
            get_task("wildbench_score").process_doc(doc)

    def test_reward_instances_get_references_and_a_seeded_order(self, monkeypatch):
        docs = [_doc(f"s{i}") for i in range(6)]
        sources = []

        def load(self, source, streaming=False):
            sources.append(source)
            if source.path == "allenai/WildBench":
                return iter(docs)
            return iter(
                {"session_id": d["id"], "output": [f"{source.subset} on {d['id']}"]} for d in docs
            )

        monkeypatch.setattr(DataLoader, "load", load)
        instances = list(get_task("wildbench_reward").instances)

        rng = random.Random(42)
        assert [i.metadata["response_is_a"] for i in instances] == [
            rng.random() < 0.5 for _ in docs
        ]
        assert instances[2].metadata["references"] == {
            "gpt4t": "gpt-4-turbo-2024-04-09 on s2",
            "haiku": "claude-3-haiku-20240307 on s2",
            "llama": "Llama-2-70b-chat-hf on s2",
        }
        assert {s.revision for s in sources if s.path != "allenai/WildBench"} == {OUTPUTS_REVISION}

    def test_a_missing_reference_response_is_an_error(self, monkeypatch):
        def load(self, source, streaming=False):
            if source.path == "allenai/WildBench":
                return iter([DOC])
            return iter([])

        monkeypatch.setattr(DataLoader, "load", load)

        with pytest.raises(ValueError, match="has no response from gpt-4-turbo-2024-04-09"):
            list(get_task("wildbench_reward").instances)


class TestPrompts:
    def test_score_prompt(self):
        instance = get_task("wildbench_score").process_doc(DOC)
        long_answer = " ".join(["word"] * 1500)

        prompt = score_prompt(instance, long_answer)

        assert "{$" not in prompt
        assert "<|begin_of_history|>\n\nUSER: Write a haiku about rain.\n\n" in prompt
        assert "<|begin_of_query|>\n\nNow one about snow.\n\n<|end_of_query|>" in prompt
        assert "- Is it a haiku?\n- Is it about snow?\n" in prompt
        assert long_answer in prompt

    def test_pairwise_prompt_cuts_and_marks_empty_responses(self):
        instance = get_task("wildbench_reward").process_doc(DOC)

        prompt = pairwise_prompt(instance, shorten(" ".join(["w"] * 1001), 1000), "  ")

        assert "<|begin_of_response_A|>\n\n" + "w " * 999 + "w... (truncated)" in prompt
        assert f"<|begin_of_response_B|>\n\n{EMPTY_RESPONSE}\n\n" in prompt

    def test_only_the_pairwise_prompt_cuts_the_history_and_query(self):
        long_text = " ".join(["word"] * 1001)
        turns = [
            {"role": "user", "content": long_text},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": long_text},
        ]
        instance = get_task("wildbench_reward").process_doc(_doc("x", conversation_input=turns))

        pairwise = pairwise_prompt(instance, "a", "b")
        score = score_prompt(instance, "a")

        cut_query = " ".join(["word"] * 1000) + "... (truncated)"
        assert f"<|begin_of_query|>\n\n{cut_query}\n\n<|end_of_query|>" in pairwise
        # "USER:" is the history's first word
        cut_history = "USER: " + " ".join(["word"] * 999) + "... (truncated)"
        assert f"<|begin_of_history|>\n\n{cut_history}\n\n<|end_of_history|>" in pairwise
        assert f"<|begin_of_query|>\n\n{long_text}\n\n<|end_of_query|>" in score
        assert f"<|begin_of_history|>\n\n{instance.metadata['history']}\n\n" in score

    def test_shorten(self):
        assert shorten("a b c", 3) == "a b c"
        assert shorten("a b c d", 3) == "a b c... (truncated)"
        assert shorten("a b c d", -1) == "a b c d"

    def test_clear_output(self):
        assert clear_output(" a</s>b<|endoftext|><pad>c<end_of_turn>\n") == "a b  c"


class TestJudgeReplies:
    @pytest.mark.parametrize(
        "reply,expected",
        [
            ('{"strengths": "x", "score": "7"}', 7.0),
            ('{"score": 8}', 8.0),
            ('  {"score": "9"}  ', 9.0),
            ('The JSON: {"score": "6", "weaknesses": "bad "quote"}', 6.0),
        ],
    )
    def test_scores(self, reply, expected):
        assert parse_score(reply) == expected

    @pytest.mark.parametrize(
        "reply",
        ['{"score": "ten"}', '{"score": "NaN"}', '{"strengths": "x"}', "no json", "[]"],
    )
    def test_replies_without_a_score(self, reply):
        assert parse_score(reply) is None

    @pytest.mark.parametrize("choice", ["A++", "A+", "A=B", "B+", "B++"])
    def test_choices(self, choice):
        assert parse_choice(json.dumps({"choice": choice})) == choice

    def test_the_templates_trailing_comma_is_read_by_the_fallback(self):
        assert parse_choice('{\n  "analysis of A": "ok",\n  "choice": "B+",\n}') == "B+"

    @pytest.mark.parametrize("reply", ['{"choice": "A>B"}', '{"choice": "B+++"}', "A++"])
    def test_invalid_choices(self, reply):
        assert parse_choice(reply) is None

    def test_judge_value_needs_the_key(self):
        assert judge_value("nothing here", "score") is None

    def test_scorers_parse_judge_replies(self):
        assert WildBenchScoreScorer().parse_judge_response('{"score": "7"}') == 0.7
        assert WildBenchRewardScorer().parse_judge_response('{"choice": "A+"}') == 0.75
        with pytest.raises(JudgeParseError, match="no score"):
            WildBenchScoreScorer().parse_judge_response("?")
        with pytest.raises(JudgeParseError, match="no choice"):
            WildBenchRewardScorer().parse_judge_response('{"choice": "C"}')


class TestPairwiseReward:
    @pytest.mark.parametrize(
        "choice,response_is_a,expected",
        [
            ("A++", True, 1.0),
            ("A+", True, 0.5),
            ("A=B", True, 0.0),
            ("B+", True, -0.5),
            ("B++", True, -1.0),
            ("A++", False, -1.0),
            ("B+", False, 0.5),
        ],
    )
    def test_rewards(self, choice, response_is_a, expected):
        assert pairwise_reward(choice, response_is_a, 100, 100, -1) == expected

    def test_length_penalty_turns_a_long_slight_win_into_a_tie(self):
        assert pairwise_reward("A+", True, 701, 200, 500) == 0.0
        assert pairwise_reward("A+", True, 700, 200, 500) == 0.5
        assert pairwise_reward("A++", True, 2000, 200, 500) == 1.0
        assert pairwise_reward("B+", True, 100, 900, 500) == 0.0
        assert pairwise_reward("B+", True, 900, 100, 500) == -0.5


@pytest.mark.usefixtures("judge_test_env")
class TestScorers:
    @pytest.mark.anyio
    async def test_score_judge(self):
        reply = '{"strengths": "s", "weaknesses": "w", "score": "8"}'
        judge, calls = _judge(reply)
        instance = get_task("wildbench_score").process_doc(DOC)
        output = _output("<think>hmm</think>Snow falls.")

        score = await WildBenchScoreScorer(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == 0.8
        assert calls == [score_prompt(instance, "Snow falls.")]
        assert _verdicts(output, SCORE) == {"score": 8.0, "empty_response": False}
        assert _raw(output, SCORE) == reply

    @pytest.mark.anyio
    @pytest.mark.parametrize("text", ["<think>never finished", "", " \n ", "<pad></s>"])
    async def test_an_empty_response_scores_one_without_a_judge_call(self, text):
        judge, calls = _judge('{"score": "9"}')
        instance = get_task("wildbench_score").process_doc(DOC)
        output = _output(text)

        score = await WildBenchScoreScorer(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == 0.1
        assert calls == []
        assert _verdicts(output, SCORE) == {"score": 1.0, "empty_response": True}
        assert _raw(output, SCORE) is None

    @pytest.mark.anyio
    async def test_the_judge_sees_the_response_cleaned_as_the_reference_saves_it(self):
        judge, calls = _judge('{"score": "8"}')
        instance = get_task("wildbench_score").process_doc(DOC)

        await WildBenchScoreScorer(judge_fn=judge).ascore_with_context(
            instance, _output("Snow</s> falls.<|endoftext|>"), ScoringContext()
        )

        assert calls == [score_prompt(instance, "Snow  falls.")]

    @pytest.mark.anyio
    async def test_a_reply_without_a_score_is_asked_for_again(self):
        judge, calls = _judge({"Snow.": ["I refuse", '{"score": "6"}']})
        instance = get_task("wildbench_score").process_doc(DOC)
        output = LMOutput(text="Snow.")

        score = await WildBenchScoreScorer(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == 0.6
        assert len(calls) == 2
        assert _raw(output, SCORE) == '{"score": "6"}'

    @pytest.mark.anyio
    async def test_a_score_judge_with_no_score_leaves_the_output_unscored(self):
        judge, calls = _judge("I refuse")
        instance = get_task("wildbench_score").process_doc(DOC)
        output = LMOutput(text="Snow.")

        with pytest.raises(JudgeParseError, match="no score"):
            await WildBenchScoreScorer(judge_fn=judge).ascore_with_context(
                instance, output, ScoringContext()
            )

        assert len(calls) == JUDGE_ATTEMPTS
        assert _verdicts(output, SCORE) is None
        assert _raw(output, SCORE) == "I refuse"

    @pytest.mark.anyio
    async def test_reward_judge_compares_with_every_reference(self):
        judge, calls = _judge(
            {
                "GPT answer.": '{"choice": "A+"}',
                "Haiku answer.": '{"choice": "B++"}',
                "Llama answer.": '{"choice": "A=B"}',
            }
        )
        instance = _reward_instance(response_is_a=True)
        output = LMOutput(text="Snow falls.")

        score = await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert len(calls) == 3
        assert all("<|begin_of_response_A|>\n\nSnow falls.\n\n" in c for c in calls)
        assert {c.split("<|begin_of_response_B|>\n\n")[1].split("\n\n")[0] for c in calls} == {
            "GPT answer.",
            "Haiku answer.",
            "Llama answer.",
        }
        verdicts = _verdicts(output, REWARD)
        assert {ref: v["reward"] for ref, v in verdicts.items()} == {
            "gpt4t": 0.5,
            "haiku": -1.0,
            "llama": 0.0,
        }
        assert verdicts["gpt4t"] == {
            "choice": "A+",
            "skipped": None,
            "reward": 0.5,
            "reward_k500": 0.5,
        }
        assert _raw(output, REWARD) == {
            "gpt4t": '{"choice": "A+"}',
            "haiku": '{"choice": "B++"}',
            "llama": '{"choice": "A=B"}',
        }
        assert score == pytest.approx((-0.5 / 3 + 1) / 2)

    @pytest.mark.anyio
    async def test_the_response_is_b_when_drawn_so(self):
        judge, calls = _judge('{"choice": "A++"}')
        instance = _reward_instance(response_is_a=False)
        output = LMOutput(text="Snow falls.")

        await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert all("<|begin_of_response_B|>\n\nSnow falls.\n\n" in c for c in calls)
        assert {v["reward"] for v in _verdicts(output, REWARD).values()} == {-1.0}

    @pytest.mark.anyio
    async def test_empty_and_cut_pairs_are_ties_without_a_judge_call(self):
        judge, calls = _judge('{"choice": "A++"}')
        long_reference = " ".join(["word"] * 1200)
        instance = _reward_instance(haiku="   ", llama=long_reference)
        output = LMOutput(text="Snow falls.")

        await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        verdicts = _verdicts(output, REWARD)
        assert len(calls) == 1
        assert verdicts["haiku"] == {
            "choice": None,
            "skipped": "empty",
            "reward": 0.0,
            "reward_k500": 0.0,
        }
        assert verdicts["llama"]["skipped"] == "truncated"
        assert verdicts["gpt4t"]["reward"] == 1.0
        assert _raw(output, REWARD) == {"gpt4t": '{"choice": "A++"}', "haiku": None, "llama": None}

    @pytest.mark.anyio
    @pytest.mark.parametrize("text", ["", "<pad></s>"])
    async def test_an_empty_response_ties_every_reference(self, text):
        judge, calls = _judge('{"choice": "A++"}')
        output = LMOutput(text=text)

        score = await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
            _reward_instance(), output, ScoringContext()
        )

        assert calls == []
        assert score == 0.5
        assert {v["skipped"] for v in _verdicts(output, REWARD).values()} == {"empty"}

    @pytest.mark.anyio
    @pytest.mark.parametrize("words,judge_calls", [(1000, 3), (1001, 0)])
    async def test_a_response_over_1000_words_ties_every_reference(self, words, judge_calls):
        judge, calls = _judge('{"choice": "A=B"}')
        output = LMOutput(text=" ".join(["word"] * words))

        await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
            _reward_instance(), output, ScoringContext()
        )

        assert len(calls) == judge_calls
        assert {v["skipped"] for v in _verdicts(output, REWARD).values()} == {
            None if judge_calls else "truncated"
        }

    @pytest.mark.anyio
    async def test_no_choice_from_one_reference_leaves_the_output_unscored(self):
        judge, calls = _judge({"Haiku answer.": "?", "answer.": '{"choice": "A+"}'})
        output = LMOutput(text="Snow falls.")

        with pytest.raises(JudgeParseError, match="no choice against claude-3-haiku"):
            await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
                _reward_instance(), output, ScoringContext()
            )

        assert sum("Haiku answer." in c for c in calls) == JUDGE_ATTEMPTS
        assert _verdicts(output, REWARD) is None
        assert _raw(output, REWARD) == {
            "gpt4t": '{"choice": "A+"}',
            "haiku": "?",
            "llama": '{"choice": "A+"}',
        }

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("scorer_type", "name", "instance"),
        [
            (WildBenchScoreScorer, SCORE, lambda: get_task("wildbench_score").process_doc(DOC)),
            (WildBenchRewardScorer, REWARD, _reward_instance),
        ],
        ids=["score", "reward"],
    )
    async def test_records_and_reraises_a_judge_failure(self, scorer_type, name, instance):
        judge, _ = _judge({})
        output = LMOutput(text="Snow falls.")

        with pytest.raises(RuntimeError, match="judge unavailable"):
            await scorer_type(judge_fn=judge).ascore_with_context(
                instance(), output, ScoringContext()
            )

        assert _verdicts(output, name) is None

    @pytest.mark.anyio
    async def test_length_penalty_uses_the_cut_responses(self):
        judge, _ = _judge('{"choice": "A+"}')
        instance = _reward_instance(gpt4t="short", haiku="short", llama="short")
        output = LMOutput(text="x" * 600)

        await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        verdict = _verdicts(output, REWARD)["gpt4t"]
        assert (verdict["reward"], verdict["reward_k500"]) == (0.5, 0.0)

    @pytest.mark.anyio
    async def test_a_reasoning_judges_thinking_is_ignored(self):
        judge, _ = _judge('<think>Maybe {"score": "2"}?</think>\n{"score": "9"}')

        score = await WildBenchScoreScorer(judge_fn=judge).ascore_with_context(
            get_task("wildbench_score").process_doc(DOC), LMOutput(text="Snow."), ScoringContext()
        )

        assert score == 0.9

    @pytest.mark.anyio
    async def test_an_unfinished_judge_reasoning_block_holds_no_verdict(self):
        judge, calls = _judge('<think>Maybe {"choice": "A++"}')

        with pytest.raises(JudgeParseError):
            await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
                _reward_instance(), LMOutput(text="Snow."), ScoringContext()
            )

        assert len(calls) == 3 * JUDGE_ATTEMPTS

    @pytest.mark.anyio
    async def test_scorers_keep_their_own_verdicts_on_a_shared_output(self):
        high, _ = _judge('{"score": "9"}')
        low, _ = _judge('{"score": "3"}')
        instance = get_task("wildbench_score").process_doc(DOC)
        output = LMOutput(text="Snow.")

        await asyncio.gather(
            WildBenchScoreScorer(name="first", judge_fn=high).ascore_with_context(
                instance, output, ScoringContext()
            ),
            WildBenchScoreScorer(name="second", judge_fn=low).ascore_with_context(
                instance, output, ScoringContext()
            ),
        )

        assert _verdicts(output, "first") == {"score": 9.0, "empty_response": False}
        assert _verdicts(output, "second") == {"score": 3.0, "empty_response": False}

    @pytest.mark.anyio
    async def test_each_judge_call_holds_the_run_limiter(self):
        held: list[bool] = []
        context = ScoringContext(scoring_concurrency=1)

        async def judge(prompt, *, system_prompt=None):
            held.append(context.judge_limiter.locked())
            return '{"choice": "A=B"}'

        await WildBenchRewardScorer(judge_fn=judge).ascore_with_context(
            _reward_instance(), LMOutput(text="Snow."), context
        )

        assert held == [True, True, True]


class TestMetrics:
    """Metrics are derived from the verdicts their scorer recorded."""

    def test_wb_score_counts_empty_responses_but_categories_leave_them_out(self):
        responses = [_scored(9), _scored(7), _scored(1, empty=True)]

        assert WBScoreMetric().compute(responses) == pytest.approx((17 / 3 - 5) * 20)
        creative = WBScoreMetric(name="task__creative__wb_score")
        assert creative.compute(responses) == pytest.approx((8 - 5) * 20)
        assert creative.compute_instance(responses[2]) is None
        assert WBScoreMetric().compute_instance(responses[2]) == -80.0

    def test_categories_hold_every_conversation_tagged_with_them(self):
        responses = [_scored(9, task=("creative", "coding")), _scored(5, task=("coding",))]

        coding = WBScoreMetric(name="task__coding__wb_score")
        assert coding.compute(responses) == pytest.approx((7 - 5) * 20)
        assert coding.compute_instance(_scored(9, task=("math_data",))) is None

    def test_task_macro_divides_by_every_weight(self):
        responses = [_scored(10, task=("coding",)), _scored(5, task=("creative",))]

        # Coding 100 * 1.25 + creative 0 * 0.5, over the sum of all weights
        assert WBScoreTaskMacroMetric().compute(responses) == pytest.approx(125 / 4.75)
        assert WBScoreTaskMacroMetric().compute_instance(responses[0]) is None

    def test_score_task_macro_leaves_empty_responses_out(self):
        responses = [_scored(10, task=("coding",)), _scored(1, task=("coding",), empty=True)]

        assert WBScoreTaskMacroMetric().compute(responses) == pytest.approx(125 / 4.75)

    def test_rewards(self):
        responses = [
            _rewarded({"gpt4t": (1.0, 1.0), "haiku": (0.5, 0.0), "llama": (-0.5, -0.5)}),
            _rewarded({"gpt4t": (0.0, 0.0), "haiku": (0.5, 0.5), "llama": (1.0, 1.0)}),
        ]

        assert WBRewardMetric().compute(responses) == pytest.approx(100 * 2.5 / 6)
        mix_k500 = WBRewardMetric(name="any__any__reward_mix_k500")
        assert mix_k500.compute(responses) == pytest.approx(100 * 2.0 / 6)
        haiku = WBRewardMetric(name="any__any__reward_haiku")
        assert haiku.compute(responses) == 50.0
        assert WBRewardMetric(name="any__any__reward_gpt4t_k500").compute(responses) == 50.0

    def test_reward_task_macro(self):
        responses = [
            _rewarded({ref: (1.0, 1.0) for ref in REFERENCE_MODELS}, task=("math_data",)),
            _rewarded({ref: (-1.0, -1.0) for ref in REFERENCE_MODELS}, task=("info_advice",)),
        ]

        assert WBRewardTaskMacroMetric().compute(responses) == pytest.approx(
            (100 * 1.0 - 100 * 0.75) / 4.75
        )

    def test_reward_task_macro_leaves_skipped_pairs_out_of_each_reference(self):
        cut = _rewarded({ref: (0.0, 0.0) for ref in REFERENCE_MODELS}, task=("coding",))
        for verdict in _verdicts(cut.outputs[0], REWARD).values():
            verdict.update(choice=None, skipped="truncated")
        partly_cut = _rewarded(
            {"gpt4t": (1.0, 1.0), "haiku": (0.0, 0.0), "llama": (0.5, 0.5)}, task=("coding",)
        )
        _verdicts(partly_cut.outputs[0], REWARD)["haiku"].update(choice=None, skipped="empty")

        # The skipped pairs still tie in the overall reward
        assert WBRewardMetric().compute([cut, partly_cut]) == pytest.approx(100 * 1.5 / 6)
        # gpt4t's coding mean is 100 and llama's 50; haiku has no coding verdict
        assert WBRewardTaskMacroMetric().compute([cut, partly_cut]) == pytest.approx(
            (1.25 * 100 / 4.75 + 0 + 1.25 * 50 / 4.75) / 3
        )

    def test_unjudged_responses_are_left_out(self):
        responses = [_scored(9), _judged(None, SCORE)]

        assert WBScoreMetric().compute(responses) == pytest.approx(80.0)
        assert WBScoreMetric().compute_instance(responses[1]) is None
        assert WBScoreTaskMacroMetric().compute(responses) == pytest.approx(80 * 0.5 / 4.75)

    def test_a_response_without_outputs_is_left_out(self):
        response = Response(
            instance=Instance(question="q", metadata={"task": ["creative"]}),
            request=LMRequest(request_type=RequestType.CHAT, messages=()),
            outputs=[],
        )

        assert WBScoreMetric().compute_instance(response) is None

    def test_metrics_read_their_own_scorers_verdicts(self):
        response = _scored(9)
        set_scorer_result(
            response.outputs[0],
            "other",
            {"verdicts": {"score": 3.0, "empty_response": False}, "raw_judge_response": None},
        )
        other = WildBenchScoreScorer(name="other")

        assert WBScoreMetric().compute_instance(response) == 80.0
        assert WBScoreMetric(scorer=other).compute_instance(response) == -40.0

    def test_nothing_judged_scores_zero_with_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            value = WBScoreMetric().compute([_judged(None, SCORE)])

        assert value == 0.0
        assert any("has no responses judged by" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("name", ["wb_score", "any__wb_score", "any____wb_score"])
    def test_malformed_names_are_rejected_at_construction(self, name):
        with pytest.raises(ValueError, match="<subset>__<category>__<metric>"):
            WBScoreMetric(name=name)

    def test_comparison_settings(self):
        metrics = [*get_task("wildbench_score").config.metrics]
        metrics += get_task("wildbench_reward").config.metrics

        assert all(metric.higher_is_better() for metric in metrics)
        assert not any(metric.supports_scorer_fallback() for metric in metrics)


@pytest.mark.usefixtures("judge_test_env")
class TestEndToEnd:
    @pytest.mark.anyio
    async def test_score_run(self, patch_judge):
        task = get_task("wildbench_score")
        responses = [
            _response(task, task.process_doc(_doc("s0")), "<think>hmm</think>Snow 0."),
            _response(task, task.process_doc(_doc("s1")), "Snow 1."),
            _response(task, task.process_doc(_doc("s2")), "<think>never finished"),
        ]
        judge, calls = _judge({"Snow 0.": '{"score": "9"}', "Snow 1.": '{"score": "5"}'})
        patch_judge("wildbench_score", judge)

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert len(calls) == 2
        assert [r.scores[SCORE] for r in responses] == [0.9, 0.5, 0.1]
        # The empty response scores 1 overall and is left out of every category
        assert metrics["any__any__wb_score"][SCORE] == pytest.approx((15 / 3 - 5) * 20)
        assert metrics["task__creative__wb_score"][SCORE] == pytest.approx(40.0)
        assert metrics["task__coding__wb_score"][SCORE] == 0.0
        assert metrics["any__any__wb_score_task_macro"][SCORE] == pytest.approx(
            (40 * 0.5 + 40 * 1.25) / 4.75
        )

    @pytest.mark.anyio
    async def test_reward_run(self, patch_judge):
        task = get_task("wildbench_reward")
        responses = [
            _response(task, _with_references(task.process_doc(_doc("s0")), True), "Snow 0."),
            _response(task, _with_references(task.process_doc(_doc("s1")), False), "Snow 1."),
        ]
        judge, calls = _judge('{"choice": "A++"}')
        patch_judge("wildbench_reward", judge)

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert len(calls) == 6
        assert [r.scores[REWARD] for r in responses] == [1.0, 0.0]
        assert metrics["any__any__reward_mix"][REWARD] == 0.0
        assert metrics["any__any__reward_gpt4t_k500"][REWARD] == 0.0
        # Both conversations are creative and planning_reasoning
        assert metrics["any__any__reward_mix_task_macro"][REWARD] == pytest.approx(0.0)

    @pytest.mark.anyio
    async def test_a_failed_judge_call_is_counted_and_excluded(self, patch_judge, caplog):
        task = get_task("wildbench_score")
        responses = [
            _response(task, task.process_doc(_doc("s0")), "Snow 0."),
            _response(task, task.process_doc(_doc("s1")), "judge fails"),
        ]
        judge, _ = _judge({"Snow 0.": '{"score": "8"}'})
        patch_judge("wildbench_score", judge)

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        failed = responses[1].outputs[0]
        assert failed.metadata["scoring_errors"][SCORE]
        assert SCORE not in responses[1].scores
        assert _verdicts(failed, SCORE) is None
        assert any("judge unavailable" in r.getMessage() for r in caplog.records)
        assert metrics["any__any__wb_score"][SCORE] == pytest.approx(60.0)

    @pytest.mark.anyio
    async def test_judge_output_is_saved_with_the_predictions(self, patch_judge):
        task = get_task("wildbench_score")
        responses = [
            _response(task, task.process_doc(_doc("s0")), "Snow 0."),
            _response(task, task.process_doc(_doc("s1")), ""),
        ]
        judge, _ = _judge({"Snow 0.": '{"score": "8"}'})
        patch_judge("wildbench_score", judge)

        await task.score_responses(responses, ScoringContext())
        predictions = build_predictions(responses, metrics=task.config.metrics)

        assert [p["model_output"][0]["scorer_results"] for p in predictions] == [
            {
                SCORE: {
                    "verdicts": {"score": 8.0, "empty_response": False},
                    "raw_judge_response": '{"score": "8"}',
                }
            },
            {
                SCORE: {
                    "verdicts": {"score": 1.0, "empty_response": True},
                    "raw_judge_response": None,
                }
            },
        ]
        answered, unanswered = (p["instance_metrics"] for p in predictions)
        assert answered["any__any__wb_score"][SCORE] == pytest.approx(60.0)
        assert answered["task__creative__wb_score"][SCORE] == pytest.approx(60.0)
        assert unanswered["any__any__wb_score"][SCORE] == -80.0
        assert "task__creative__wb_score" not in unanswered
        assert "any__any__wb_score_task_macro" not in answered


class TestSingleSample:
    """WildBench grades exactly one response per conversation."""

    @pytest.fixture
    def loads(self, monkeypatch):
        """Record dataset loads, serving one instance instead of downloading the dataset."""
        calls: list[str | None] = []

        def load(self, split=None):
            calls.append(split)
            yield self.process_doc(DOC)

        for task_type in (wildbench.WildBenchScore, wildbench.WildBenchReward):
            monkeypatch.setattr(task_type, "_load_instances", load)
        return calls

    @pytest.mark.parametrize("spec", BASE_SPECS)
    def test_several_samples_are_rejected_before_the_dataset_loads(self, loads, spec):
        params = replace(wildbench.DEFAULT_SAMPLING, num_samples=2)
        task = get_task(spec, {"sampling_params": params})

        with pytest.raises(ValueError, match="num_samples must be 1"):
            list(task.instances)

        assert loads == []

    def test_a_single_sample_is_allowed(self, loads):
        task = get_task("wildbench_score")

        assert [instance.metadata["id"] for instance in task.instances] == [DOC["id"]]
        assert len(loads) == 1
