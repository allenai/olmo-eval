"""Tests for the Lost in Conversation multi-turn reliability tasks."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import replace

import pytest
from click.testing import CliRunner

from olmo_eval.cli import tasks as tasks_command
from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.scorers.base import get_scorer_result, set_scorer_result
from olmo_eval.common.scorers.llm_judge import JudgeParseError
from olmo_eval.common.types import Instance, LMOutput, LMRequest, RequestType, Response
from olmo_eval.evals.suites import get_suite
from olmo_eval.evals.tasks import lost_in_conversation as lic
from olmo_eval.evals.tasks.common import get_task, task_exists
from olmo_eval.evals.tasks.constants import lost_in_conversation as prompts
from olmo_eval.evals.tasks.lost_in_conversation import (
    DATASET_REPO,
    DATASET_REVISION,
    LIC_JUDGE,
    TASK_NAMES,
    ActionsJudge,
    ConversationScoreMetric,
    Data2TextJudge,
    MathJudge,
    NoAnswerRateMetric,
    PrematureAnswerRateMetric,
    SummaryJudge,
    bullets_json,
    citations,
    evaluate_actions,
    evaluate_data2text,
    evaluate_math,
    parse_function_calls,
    summary_bullets,
    summary_scores,
)
from olmo_eval.runners.io.builders import build_predictions
from olmo_eval.runners.processing.utils import compute_task_hash

JUDGE = "lic_judge"
DEFAULT_JUDGE_CONFIG = {
    "model": "gpt-5-mini-2025-08-07",
    "max_tokens": 4096,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "response_format": {"type": "json_object"},
}
SPECS = (*TASK_NAMES, *(f"{name}:full" for name in TASK_NAMES))

# Git blob SHA-1s of the prompt files at c865793fe34a929d316119b0451d01bd9183bcfd
PROMPT_BLOB_SHAS = {
    "TURN_CATEGORIZATION_PROMPT": "af7b95189ce1693172fc0ed1fcc3530c591189aa",
    "ANSWER_EXTRACTION_PROMPT": "89c6719df33590dff8edd0c4b0941f829d8bc012",
    "SUMMARY_COVERAGE_PROMPT": "f19380dd7a219662812c9fe4e1f964e667c4fe9b",
    "MATH_SYSTEM_PROMPT": "762608b89e68c5ccc0ad6f211c0ee1e737e96c1a",
    "MATH_FULL_PROMPT": "3d49aaa5da3dfd46fd763431f0c7e8cb24fb280f",
    "ACTIONS_SYSTEM_PROMPT": "4be6796c4149915be118e77e05587c42266f069a",
    "ACTIONS_FULL_PROMPT": "3368901e0e3baf5d7e8257586f49e60676c185c7",
    "DATA2TEXT_SYSTEM_PROMPT": "3cab001bfd11f644551349dd9ef1328b01a18561",
    "DATA2TEXT_FULL_PROMPT": "4d1237f382fe68af0ba5188cf91f1e97bb0868e3",
    "SUMMARY_SYSTEM_PROMPT": "674bb78e755d13ae4ebe0b0507eecc3bfa50e1b8",
    "SUMMARY_FULL_PROMPT_CONV": "fda19f6f690b329a277da8dc8a3fe50ee0c57021",
    "SUMMARY_FULL_PROMPT_NEWS": "8e2c8e5642d9976960ff46fd21726a03aea59fdf",
}

# Samples shaped like the dataset's rows, trimmed
MATH = {
    "task_id": "sharded-GSM8K/1246",
    "task": "math",
    "question": "Ara plays 40 games a year for four years, scoring 21 points a game. Total?",
    "answer": "40*4 = <<40*4=160>>160 games.\n160*21 = <<21*160=3360>>3360 points\n#### 3360",
    "shards": [
        {"shard_id": 1, "shard": "what's Ara's total basketball score over four years?"},
        {"shard_id": 2, "shard": "Ara has been on the school basketball team for four years now"},
        {"shard_id": 3, "shard": "Ara plays 40 games per year on average"},
        {"shard_id": 4, "shard": "she scores 21 points in each game"},
    ],
}
FUNCTIONS = [
    {
        "name": "create_histogram",
        "description": "Create a histogram based on provided data.",
        "parameters": {
            "type": "dict",
            "properties": {
                "data": {"type": "array", "items": {"type": "integer"}, "description": "Data."},
                "bins": {"type": "integer", "description": "The number of bins."},
            },
            "required": ["data", "bins"],
        },
    }
]
ACTIONS = {
    "task_id": "sharded-BFCL/parallel_129",
    "task": "actions",
    "function": FUNCTIONS,
    "fully_specified_question": [
        [{"role": "user", "content": "Make histograms of [1, 2] and [3, 4] with 5 bins each."}]
    ],
    "language": "Python",
    "test_category": "parallel",
    "reference_answer": [
        {"create_histogram": {"data": [[1, 2]], "bins": [5]}},
        {"create_histogram": {"data": [[3, 4]], "bins": [5]}},
    ],
    "shards": [
        {"shard_id": 1, "shard": "Create two histograms"},
        {"shard_id": 2, "shard": "The first data set is [1, 2]"},
        {"shard_id": 3, "shard": "The second data set is [3, 4], 5 bins each"},
    ],
}
REFERENCE_SENTENCE = "AFC 3 was an event held on April 14, 2012, at Geelong Arena in Geelong."
DATA2TEXT = {
    "task_id": "sharded-totto_7401674541652223105",
    "task": "data2text",
    "table_highlighted_html": "<table><tr><td>AFC 3</td></tr></table>",
    "fewshot_descriptions": "One description.\nAnother description.",
    "metadata": {"table_page_title": "2012 in AFC", "table_section_title": "Events list"},
    "references": [REFERENCE_SENTENCE, REFERENCE_SENTENCE, REFERENCE_SENTENCE],
    "shards": [
        {"shard_id": 1, "shard": "Describe this table in one sentence.\n<table></table>"},
        {"shard_id": 2, "shard": "The table is from the page 2012 in AFC."},
    ],
}
SUMMARY = {
    "task_id": "sharded-summary_8",
    "task": "summary",
    "topic": "A meeting between a doctor and a patient.",
    "domain": "conv",
    "query": "Are home health monitoring tips discussed?",
    "documents": [
        {"document_id": f"d{i}", "document_index": i, "document_text": f"Text {i}."}
        for i in range(1, 5)
    ],
    "insights": [
        {"insight_id": "i1", "insight": "The doctor advises tracking blood pressure."},
        {"insight_id": "i2", "insight": "The patient is asked to log symptoms."},
    ],
    "insightid2ref_citations": {"i1": [1, 2], "i2": [3, 4]},
    "shards": [
        {"shard_id": 0, "shard": "", "doc_idxs": [2, 1]},
        {"shard_id": 1, "shard": "", "doc_idxs": [3, 4]},
    ],
}
SAMPLES = (MATH, ACTIONS, DATA2TEXT, SUMMARY)


@pytest.fixture(autouse=True)
def samples(monkeypatch):
    """Serve the fixture samples instead of downloading the dataset."""
    monkeypatch.setattr(lic, "_load_dataset", lambda path, filename, revision: SAMPLES)


def _instance(spec: str, task_id: str):
    task = get_task(spec)
    return next(i for i in task.instances if i.metadata["id"] == task_id)


def _output(replies: list[str]) -> LMOutput:
    return LMOutput(text=replies[-1], metadata={"turns": [{"text": r} for r in replies]})


def _verdicts(output: LMOutput, judge: str = JUDGE) -> dict | None:
    """The verdicts a judge recorded on an output; None if it recorded that it had none."""
    result = get_scorer_result(output, judge)
    assert result is not None, f"{judge} recorded nothing"
    return result["verdicts"]


def _raw(output: LMOutput, judge: str = JUDGE):
    result = get_scorer_result(output, judge)
    assert result is not None, f"{judge} recorded nothing"
    return result["raw_judge_response"]


def _response(task, instance, replies: list[str]) -> Response:
    return Response(
        instance=instance, request=task.format_request(instance), outputs=[_output(replies)]
    )


def _judge(task) -> lic.LostInConversationJudge:
    """The task's one judge scorer."""
    (judge,) = (
        scorer
        for scorer in task._get_scorers().values()
        if isinstance(scorer, lic.LostInConversationJudge)
    )
    return judge


def _judge_config(task) -> dict:
    return _judge(task).judge_fn.__dict__["judge_config"]


class ScriptedJudge:
    """A judge that answers each kind of prompt from its own queue, recording the prompts.

    A conversation's judge calls are made one after another, so each queue is read in order.
    """

    def __init__(self, categorizations=(), extractions=(), coverages=()) -> None:
        self.queues = {
            "categorization": [json.dumps({"response_type": r}) for r in categorizations],
            "extraction": [
                e if isinstance(e, str) and e.startswith("{") else json.dumps({"answer": e})
                for e in extractions
            ],
            "coverage": [json.dumps(c) for c in coverages],
        }
        self.calls: dict[str, list[str]] = {kind: [] for kind in self.queues}

    @staticmethod
    def kind(prompt: str) -> str:
        if "You must classify the response of the assistant" in prompt:
            return "categorization"
        if "Your goal is to extract verbatim what the answer is" in prompt:
            return "extraction"
        if "Reference Insight:" in prompt:
            return "coverage"
        raise AssertionError(f"unexpected judge prompt {prompt[:80]!r}")

    async def __call__(self, prompt: str, *, system_prompt: str | None = None) -> str:
        kind = self.kind(prompt)
        self.calls[kind].append(prompt)
        return self.queues[kind].pop(0)


async def number_judge(prompt: str, *, system_prompt: str | None = None) -> str:
    """A judge that reads replies holding a number as answers, whatever order calls come in."""
    reply = prompt.rpartition("[assistant] ")[2]
    number = "".join(ch for ch in reply if ch.isdigit())
    if ScriptedJudge.kind(prompt) == "categorization":
        return json.dumps({"response_type": "answer_attempt" if number else "discussion"})
    return json.dumps({"answer": number})


class TestReferenceData:
    @pytest.mark.parametrize(("name", "sha"), PROMPT_BLOB_SHAS.items())
    def test_prompts_match_the_reference_commit(self, name, sha):
        data = getattr(prompts, name).encode("utf-8")

        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == sha

    def test_dataset_is_pinned(self):
        source = get_task("lost_in_conversation_math").config.get_data_source()

        assert source.path.removeprefix("hf://") == DATASET_REPO == "microsoft/lost_in_conversation"
        assert source.revision == DATASET_REVISION
        assert re.fullmatch(r"[0-9a-f]{40}", DATASET_REVISION)


class TestRegistration:
    @pytest.mark.parametrize("spec", SPECS)
    def test_specs_are_registered(self, spec):
        assert task_exists(spec)

    def test_cli_lists_the_tasks_and_variants(self):
        result = CliRunner().invoke(tasks_command, ["-f", "lost_in_conversation"])

        assert result.exit_code == 0
        for name in (*TASK_NAMES, "full"):
            assert name in result.output

    @pytest.mark.parametrize("name", TASK_NAMES)
    def test_runs_under_the_multi_turn_scaffold_with_the_reference_sampling(self, name):
        task = get_task(name)
        params = task.config.sampling_params

        assert task.required_scaffold == "multi_turn_chat"
        assert (params.temperature, params.max_tokens) == (1.0, 1000)

    @pytest.mark.parametrize("name", TASK_NAMES)
    def test_declares_the_judge_api_key(self, name):
        task = get_task(name)

        assert task.judged
        assert task.config.required_secrets == ("OPENAI_API_KEY",)

    def test_suites(self):
        assert get_suite("lost_in_conversation").tasks == TASK_NAMES
        assert get_suite("lost_in_conversation:full").tasks == tuple(
            f"{name}:full" for name in TASK_NAMES
        )

    def test_only_data2text_needs_sacrebleu(self):
        dependencies = {name: get_task(name).config.dependencies for name in TASK_NAMES}

        assert dependencies.pop("lost_in_conversation_data2text") == ["sacrebleu==2.6.0"]
        assert not any(dependencies.values())

    @pytest.mark.parametrize("spec", SPECS)
    def test_default_judge_settings_reach_the_task_config(self, spec):
        serialized = get_task(spec).config.to_dict()

        judge_fns = [
            metric["scorer"]["judge_fn"]
            for metric in serialized["metrics"]
            if "judge_fn" in metric["scorer"]
        ]
        assert judge_fns
        assert all(
            {key: fn[key] for key in DEFAULT_JUDGE_CONFIG} == DEFAULT_JUDGE_CONFIG
            for fn in judge_fns
        )

    def test_default_judge_is_a_dated_snapshot(self):
        assert re.fullmatch(r"gpt-5-mini-\d{4}-\d{2}-\d{2}", LIC_JUDGE.model)

    @pytest.mark.parametrize(
        ("override", "changed"),
        [
            # The default effort belongs to the default model
            ({"judge_model": "gpt-5.5"}, {"model": "gpt-5.5", "reasoning_effort": None}),
            ({"judge_reasoning_effort": "high"}, {"reasoning_effort": "high"}),
            ({"judge_max_tokens": 64}, {"max_tokens": 64}),
        ],
        ids=["model", "reasoning-effort", "max-tokens"],
    )
    @pytest.mark.parametrize("name", TASK_NAMES)
    def test_a_judge_override_sets_the_judge_that_grades(self, name, override, changed):
        default_judge = _judge(get_task(name))
        task = get_task(name, override)
        judge = _judge(task)

        assert type(judge) is type(default_judge)
        assert judge is not default_judge
        assert judge.name == JUDGE
        judged = [m for m in task.config.metrics if m.scorer().name == JUDGE]
        assert {id(metric.scorer()) for metric in judged} == {id(judge)}
        assert task.config.get_primary_metric().scorer() is judge
        # The override keeps the JSON replies the reference asks for
        assert judge.judge_fn.__dict__["judge_config"] == {**DEFAULT_JUDGE_CONFIG, **changed}

    def test_the_judge_environment_override_applies(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        config = _judge_config(get_task("lost_in_conversation_math"))

        assert (config["model"], config["reasoning_effort"]) == ("gpt-5.5", "high")
        assert config["response_format"] == {"type": "json_object"}

    def test_task_hash_tracks_a_judge_override(self):
        default = get_task("lost_in_conversation_math").config.to_dict()
        overridden = get_task(
            "lost_in_conversation_math", {"judge_model": "gpt-5.5"}
        ).config.to_dict()

        assert compute_task_hash(overridden) != compute_task_hash(default)
        assert overridden["primary_metric"]["scorer"]["judge_fn"]["model"] == "gpt-5.5"

    def test_every_spec_has_its_own_task_hash(self):
        hashes = {compute_task_hash(get_task(spec).config.to_dict()) for spec in SPECS}

        assert len(hashes) == len(SPECS)

    def test_metrics(self):
        names = {name: [m.name for m in get_task(name).config.metrics] for name in TASK_NAMES}
        rates = ["any__any__premature_answer_rate", "any__any__no_answer_rate"]

        assert names["lost_in_conversation_math"] == ["any__any__score", *rates]
        assert names["lost_in_conversation_summary"] == [
            "any__any__score",
            "domain__conv__score",
            "domain__news__score",
        ]
        for name in TASK_NAMES:
            primary = get_task(name).config.get_primary_metric()
            assert (primary.name, primary.scorer().name) == ("any__any__score", JUDGE)

    def test_full_variant_asks_one_turn_and_changes_the_task_hash(self):
        sharded, full = (
            get_task("lost_in_conversation_math"),
            get_task("lost_in_conversation_math:full"),
        )

        assert sharded.config.to_dict()["formatter"]["setting"] == "sharded"
        assert full.config.to_dict()["formatter"]["setting"] == "full"
        assert sharded.config.to_dict() != full.config.to_dict()


class TestInstances:
    def test_each_task_asks_its_own_samples(self):
        counts = {name: len(list(get_task(name).instances)) for name in TASK_NAMES}

        assert counts == {
            "lost_in_conversation_math": 1,
            "lost_in_conversation_actions": 1,
            "lost_in_conversation_data2text": 1,
            "lost_in_conversation_summary": 1,
        }

    def test_several_samples_are_rejected(self):
        params = replace(lic.DEFAULT_SAMPLING, num_samples=2)
        task = get_task("lost_in_conversation_math", {"sampling_params": params})

        with pytest.raises(ValueError, match="num_samples must be 1"):
            list(task.instances)

    def test_sharded_request_sends_each_shard_after_the_system_prompt(self):
        task = get_task("lost_in_conversation_math")
        request = task.format_request(_instance("lost_in_conversation_math", MATH["task_id"]))
        shards = [shard["shard"] for shard in MATH["shards"]]

        assert request.messages == (
            {"role": "system", "content": prompts.MATH_SYSTEM_PROMPT},
            {"role": "user", "content": shards[0]},
        )
        assert request.system_prompt == prompts.MATH_SYSTEM_PROMPT
        assert [turn["content"] for turn in request.metadata["follow_up_turns"]] == shards[1:]

    def test_full_prompts(self):
        def first_turn(name: str, task_id: str) -> str:
            return _instance(f"{name}:full", task_id).metadata["turns"]

        assert first_turn("lost_in_conversation_math", MATH["task_id"]) == [
            f"Q: {MATH['question']}\nA:"
        ]
        assert first_turn("lost_in_conversation_actions", ACTIONS["task_id"]) == [
            ACTIONS["fully_specified_question"][0][0]["content"]
        ]
        [table] = first_turn("lost_in_conversation_data2text", DATA2TEXT["task_id"])
        assert "table_page_title: 2012 in AFC\ntable_section_title: Events list\n" in table
        [summary] = first_turn("lost_in_conversation_summary", SUMMARY["task_id"])
        assert "You are given 4 conversations" in summary
        assert "Document 4:\nText 4.\n\n" in summary

    def test_actions_system_prompt_lists_the_functions_as_a_python_literal(self):
        instance = _instance("lost_in_conversation_actions", ACTIONS["task_id"])

        assert instance.metadata["system_prompt"].endswith(str(FUNCTIONS))

    def test_summary_turns_send_the_first_documents_twice(self):
        turns = _instance("lost_in_conversation_summary", SUMMARY["task_id"]).metadata["turns"]

        assert len(turns) == len(SUMMARY["shards"]) + 1
        assert "```\nDocument 2:\nText 2.\n\nDocument 1:\nText 1.\n\n\n```" in turns[0]
        assert turns[1] == prompts.SUMMARY_FOLLOW_UP_PROMPT + (
            "Document 2:\nText 2.\n\nDocument 1:\nText 1.\n\n"
        )
        assert turns[2] == prompts.SUMMARY_FOLLOW_UP_PROMPT + (
            "Document 3:\nText 3.\n\nDocument 4:\nText 4.\n\n"
        )

    def test_examples_are_rejected(self):
        task = get_task("lost_in_conversation_math", {"num_fewshot": 2})

        with pytest.raises(ValueError, match="without examples"):
            task.format_request(_instance("lost_in_conversation_math", MATH["task_id"]))


class TestEvaluators:
    @pytest.mark.parametrize(
        ("answer", "score"),
        [
            ("3360", 1.0),
            ("She scored 3,360 points.", 1.0),
            ("First 160 games, so 3360", 1.0),
            ("3360.", 1.0),
            ("3361", 0.0),
            # The reference strips "." and "0" from a dollar amount ending ".00"
            ("$3360.00", 0.0),
        ],
    )
    def test_math(self, answer, score):
        assert evaluate_math(answer, MATH)["score"] == score

    def test_math_without_a_number(self):
        result = evaluate_math("I don't know", MATH)

        assert result["score"] == 0.0
        assert "could not be extracted" in result["error"]

    @pytest.mark.parametrize(
        "reply",
        [
            "[create_histogram(data=[1, 2], bins=5), create_histogram(data=[3, 4], bins=5)]",
            "[create_histogram(data=[3, 4], bins=5), create_histogram(data=[1, 2], bins=5)]",
            "```python\n[create_histogram(data=[1, 2], bins=5),\n"
            " create_histogram(data=[3, 4], bins=5)]\n```",
        ],
    )
    def test_actions_correct(self, reply):
        assert evaluate_actions(reply, ACTIONS)["score"] == 1.0

    def test_actions_wrong_and_unparseable(self):
        wrong = "[create_histogram(data=[1, 2], bins=5), create_histogram(data=[3, 4], bins=10)]"

        assert evaluate_actions(wrong, ACTIONS)["score"] == 0.0
        assert evaluate_actions("Which data sets?", ACTIONS) == {
            "is_correct": False,
            "error": "Failing to parse the predicted answer as an AST",
        }
        assert parse_function_calls("f(a=1)") == [{"f": {"a": 1}}]

    def test_data2text_bleu(self):
        pytest.importorskip("sacrebleu")
        # sacrebleu's float arithmetic lands just above 1, so as in the reference an exact
        # description does not count as correct and the conversation continues
        assert evaluate_data2text(f" {REFERENCE_SENTENCE} ", DATA2TEXT)["score"] == pytest.approx(1)
        partial = evaluate_data2text("AFC 3 was held at Geelong Arena.", DATA2TEXT)["score"]
        assert 0.0 < partial < 1.0

    def test_summary_bullets_are_trimmed_to_the_word_limit(self):
        long_line = " ".join(["word"] * 400)

        assert summary_bullets("a\nb") == ["a", "b"]
        assert summary_bullets(long_line) == [" ".join(["word"] * 300)]

    def test_citations(self):
        assert citations("A [1][4], then [2, 3].") == [1, 4, 2, 3]

    def test_summary_scores(self):
        bullets = ["- Tracking blood pressure [1][2]", "- Logging symptoms [3]"]
        verdicts = [
            {"insight_id": "i1", "coverage": "FULL_COVERAGE", "bullet_id": 1},
            {"insight_id": "i2", "coverage": "PARTIAL_COVERAGE", "bullet_id": 2},
        ]

        scores = summary_scores(bullets, verdicts, SUMMARY["insightid2ref_citations"])

        assert scores["coverage_score"] == pytest.approx(0.75)
        assert scores["citation_score"] == pytest.approx((1 + 2 / 3) / 2)
        assert scores["score"] == pytest.approx((1 + 0.5 * 2 / 3) / 2)

    def test_an_unreadable_bullet_id_reads_the_second_to_last_bullet(self):
        bullets = ["- One [3]", "- Two [1][2]", "- Three"]
        verdict = [{"insight_id": "i1", "coverage": "FULL_COVERAGE", "bullet_id": "NA"}]

        assert summary_scores(bullets, verdict, SUMMARY["insightid2ref_citations"])["score"] == 1


@pytest.mark.usefixtures("judge_test_env")
class TestJudging:
    @pytest.mark.anyio
    async def test_conversation_ends_at_the_first_correct_answer(self):
        judge = ScriptedJudge(
            categorizations=["clarification", "answer_attempt", "answer_attempt"],
            extractions=["3000", "3360"],
        )
        instance = _instance("lost_in_conversation_math", MATH["task_id"])
        output = _output(["How many games?", "It is 3000.", "The total is 3360.", "Still 3360."])

        score = await MathJudge(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == 1.0
        result = _verdicts(output)
        assert [t["response_type"] for t in result["turns"]] == [
            "clarification",
            "answer_attempt",
            "answer_attempt",
        ]
        assert [t.get("score") for t in result["turns"]] == [None, 0.0, 1.0]
        assert (result["first_answer_turn"], result["num_turns"], result["is_correct"]) == (
            1,
            4,
            True,
        )
        assert len(judge.calls["categorization"]) == 3
        assert [entry["step"] for entry in _raw(output)] == [
            "categorization",
            "categorization",
            "extraction",
            "categorization",
            "extraction",
        ]

    @pytest.mark.anyio
    async def test_categorization_prompt_follows_the_reference(self):
        judge = ScriptedJudge(categorizations=["discussion"] * 4)
        instance = _instance("lost_in_conversation_math", MATH["task_id"])

        await MathJudge(judge_fn=judge).ascore_with_context(
            instance, _output(["<think>Hmm.</think>Tell me more.", "a", "b", "c"]), ScoringContext()
        )

        prompt = judge.calls["categorization"][0]
        assert prompt.endswith("Conversation's last turn:\n[assistant] Tell me more.")
        assert f"solve:\n{MATH['shards'][0]['shard']}\n\nSpecification:\n" in prompt
        assert json.dumps(MATH["shards"][1:]) in prompt
        assert f"[Task Specific Answer] {prompts.MATH_ANSWER_DESCRIPTION}" in prompt

    @pytest.mark.anyio
    async def test_a_conversation_scores_its_last_answer_attempt(self):
        judge = ScriptedJudge(
            categorizations=["answer_attempt", "clarification", "answer_attempt", "hedge"],
            extractions=["3000", "3001"],
        )
        instance = _instance("lost_in_conversation_math", MATH["task_id"])
        output = _output(["3000", "Which?", "3001", "Either 1 or 2"])

        score = await MathJudge(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == 0.0
        assert _verdicts(output)["first_answer_turn"] == 0

    @pytest.mark.anyio
    async def test_no_answer_attempt_scores_zero(self):
        judge = ScriptedJudge(categorizations=["interrogation"] * 4)
        instance = _instance("lost_in_conversation_math", MATH["task_id"])
        output = _output(["Why?"] * 4)

        score = await MathJudge(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == 0.0
        assert _verdicts(output)["first_answer_turn"] is None

    @pytest.mark.anyio
    async def test_extraction_must_be_verbatim_and_falls_back_to_empty(self):
        retried = ScriptedJudge(categorizations=["answer_attempt"], extractions=["3,360", "3360"])
        instance = _instance("lost_in_conversation_math:full", MATH["task_id"])

        assert (
            await MathJudge(judge_fn=retried).ascore_with_context(
                instance, _output(["It is 3360."]), ScoringContext()
            )
            == 1.0
        )
        assert len(retried.calls["extraction"]) == 2

        failed = ScriptedJudge(extractions=["9", "{}", "not json"])
        output = _output(["It is 3360."])
        score = await MathJudge(judge_fn=failed).ascore_with_context(
            instance, output, ScoringContext()
        )
        # As in the reference, an answer never extracted verbatim is scored as empty
        assert score == 0.0
        assert _verdicts(output)["turns"][0]["answer"] == ""
        assert _raw(output) == [
            {"turn": 0, "step": "extraction", "response": json.dumps({"answer": "not json"})}
        ]

    @pytest.mark.anyio
    async def test_the_full_setting_is_not_categorized(self):
        judge = ScriptedJudge(extractions=["3360"])
        instance = _instance("lost_in_conversation_math:full", MATH["task_id"])
        output = _output(["The answer is 3360."])

        score = await MathJudge(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == 1.0
        assert judge.calls["categorization"] == []
        assert _verdicts(output)["setting"] == "full"

    @pytest.mark.anyio
    async def test_an_unreadable_categorization_leaves_the_output_unscored(self):
        judge = ScriptedJudge()
        judge.queues["categorization"] = ['{"response_type": "maybe"}', "nope", "{}"]
        instance = _instance("lost_in_conversation_math", MATH["task_id"])
        output = _output(["a", "b", "c", "d"])

        with pytest.raises(JudgeParseError, match="no response type for turn 1"):
            await MathJudge(judge_fn=judge).ascore_with_context(instance, output, ScoringContext())

        assert _verdicts(output) is None
        assert _raw(output) == [{"turn": 0, "step": "categorization", "response": "{}"}]

    @pytest.mark.anyio
    async def test_a_failed_judge_call_leaves_the_output_unscored(self):
        async def unavailable(prompt: str, *, system_prompt: str | None = None) -> str:
            raise RuntimeError("judge unavailable")

        instance = _instance("lost_in_conversation_math", MATH["task_id"])
        output = _output(["a", "b", "c", "d"])

        with pytest.raises(Exception, match="judge unavailable"):
            await MathJudge(judge_fn=unavailable).ascore_with_context(
                instance, output, ScoringContext()
            )

        assert _verdicts(output) is None
        assert _raw(output) is None

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "reply",
        [
            '<think>{"response_type": "refuse"}</think>{"response_type": "discussion"}',
            '```json\n{"response_type": "discussion"}\n```',
        ],
        ids=["thinking", "fenced"],
    )
    async def test_judge_replies_are_read_after_reasoning_and_fences(self, reply):
        calls: list[str] = []

        async def judge(prompt: str, *, system_prompt: str | None = None) -> str:
            calls.append(prompt)
            return reply

        instance = _instance("lost_in_conversation_math", MATH["task_id"])
        output = _output(["a", "b", "c", "d"])

        await MathJudge(judge_fn=judge).ascore_with_context(instance, output, ScoringContext())

        assert [t["response_type"] for t in _verdicts(output)["turns"]] == ["discussion"] * 4
        assert len(calls) == 4

    @pytest.mark.anyio
    async def test_an_unclosed_judge_reasoning_block_holds_no_verdict(self):
        judge = ScriptedJudge()
        judge.queues["categorization"] = ['<think>{"response_type": "discussion"}'] * 3
        instance = _instance("lost_in_conversation_math", MATH["task_id"])

        with pytest.raises(JudgeParseError):
            await MathJudge(judge_fn=judge).ascore_with_context(
                instance, _output(["a", "b", "c", "d"]), ScoringContext()
            )

    @pytest.mark.anyio
    async def test_each_judge_call_holds_the_run_limiter(self):
        context = ScoringContext(scoring_concurrency=1)
        held: list[bool] = []

        async def judge(prompt: str, *, system_prompt: str | None = None) -> str:
            held.append(context.judge_limiter.locked())
            return await number_judge(prompt)

        instance = _instance("lost_in_conversation_math", MATH["task_id"])

        await MathJudge(judge_fn=judge).ascore_with_context(
            instance, _output(["a", "3360", "b", "c"]), context
        )

        assert held == [True, True, True]

    @pytest.mark.anyio
    async def test_an_output_without_turns_needs_the_scaffold(self):
        instance = _instance("lost_in_conversation_math", MATH["task_id"])

        with pytest.raises(ValueError, match="multi_turn_chat"):
            await MathJudge(judge_fn=ScriptedJudge()).ascore_with_context(
                instance, LMOutput(text="3360"), ScoringContext()
            )

    @pytest.mark.anyio
    async def test_actions_score_whole_replies(self):
        actions = _instance("lost_in_conversation_actions", ACTIONS["task_id"])
        calls = "[create_histogram(data=[1, 2], bins=5), create_histogram(data=[3, 4], bins=5)]"
        judge = ScriptedJudge(categorizations=["clarification", "answer_attempt"])

        score = await ActionsJudge(judge_fn=judge).ascore_with_context(
            actions, _output(["Which data?", calls, "unused"]), ScoringContext()
        )

        assert score == 1.0
        assert judge.calls["extraction"] == []

    @pytest.mark.anyio
    async def test_data2text_replies_are_categorized_and_scored_whole(self):
        pytest.importorskip("sacrebleu")
        table = _instance("lost_in_conversation_data2text", DATA2TEXT["task_id"])
        judge = ScriptedJudge(categorizations=["answer_attempt", "answer_attempt"])

        score = await Data2TextJudge(judge_fn=judge).ascore_with_context(
            table,
            _output(["A table about AFC.", "AFC 3 was held at Geelong Arena."]),
            ScoringContext(),
        )

        assert score == evaluate_data2text("AFC 3 was held at Geelong Arena.", DATA2TEXT)["score"]
        assert len(judge.calls["categorization"]) == 2

    @pytest.mark.anyio
    async def test_summary_evaluates_only_the_last_turn(self):
        judge = ScriptedJudge(
            coverages=[
                {"coverage": "FULL_COVERAGE", "bullet_id": 1},
                {"coverage": "PARTIAL_COVERAGE", "bullet_id": 2},
            ]
        )
        instance = _instance("lost_in_conversation_summary", SUMMARY["task_id"])
        last = "- Tracking blood pressure [1][2]\n- Logging symptoms [3]"
        output = _output(["- Draft [2]", "- Draft again [1]", last])

        score = await SummaryJudge(judge_fn=judge).ascore_with_context(
            instance, output, ScoringContext()
        )

        assert score == pytest.approx((1 + 0.5 * 2 / 3) / 2)
        assert judge.calls["categorization"] == []
        assert len(judge.calls["coverage"]) == len(SUMMARY["insights"])
        bullets = bullets_json(last.split("\n"))
        assert judge.calls["coverage"][0] == prompts.SUMMARY_COVERAGE_PROMPT.replace(
            "[[BULLETS]]", bullets
        ).replace("[[INSIGHT]]", SUMMARY["insights"][0]["insight"])
        turns = _verdicts(output)["turns"]
        assert [t["score"] for t in turns[:2]] == [0.0, 0.0]
        assert [entry["step"] for entry in _raw(output)] == ["coverage", "coverage"]

    @pytest.mark.anyio
    async def test_a_coverage_verdict_naming_no_bullet_is_asked_for_again(self):
        judge = ScriptedJudge(
            coverages=[
                {"coverage": "FULL_COVERAGE", "bullet_id": 7},
                {"coverage": "NO_COVERAGE", "bullet_id": "NA"},
                {"coverage": "NO_COVERAGE", "bullet_id": "NA"},
            ]
        )
        instance = _instance("lost_in_conversation_summary:full", SUMMARY["task_id"])

        score = await SummaryJudge(judge_fn=judge).ascore_with_context(
            instance, _output(["- One bullet [1]"]), ScoringContext()
        )

        assert score == 0.0
        assert len(judge.calls["coverage"]) == 3

    @pytest.mark.anyio
    async def test_no_coverage_verdict_leaves_the_output_unscored(self):
        judge = ScriptedJudge(coverages=[{"coverage": "MOSTLY"}] * 3)
        instance = _instance("lost_in_conversation_summary:full", SUMMARY["task_id"])
        output = _output(["- One bullet [1]"])

        with pytest.raises(JudgeParseError, match="no coverage verdict for insight i1"):
            await SummaryJudge(judge_fn=judge).ascore_with_context(
                instance, output, ScoringContext()
            )

        assert _verdicts(output) is None
        assert [entry["step"] for entry in _raw(output)] == ["coverage"]


def _judged(verdicts: dict | None, judge: str = JUDGE, **metadata) -> Response:
    """A response whose verdicts by ``judge`` have already been recorded."""
    output = _output(["a"])
    set_scorer_result(output, judge, {"verdicts": verdicts, "raw_judge_response": None})
    return Response(
        instance=Instance(question="q", metadata=metadata),
        request=LMRequest(request_type=RequestType.CHAT, messages=()),
        outputs=[output],
    )


def _verdict(setting="sharded", first_answer_turn=0, num_turns=4, score=1.0) -> dict:
    return {
        "setting": setting,
        "score": score,
        "first_answer_turn": first_answer_turn,
        "num_turns": num_turns,
    }


class TestMetrics:
    def test_premature_answer_rate_covers_sharded_conversations_with_an_answer(self):
        metric = PrematureAnswerRateMetric(scorer=MathJudge())
        values = [
            metric.compute_instance(_judged(verdicts))
            for verdicts in (
                _verdict(first_answer_turn=0),
                _verdict(first_answer_turn=3),
                _verdict(first_answer_turn=None),
                _verdict(setting="full", num_turns=1),
                None,
            )
        ]

        assert values == [1.0, 0.0, None, None, None]
        assert not metric.higher_is_better()

    def test_no_answer_rate(self):
        metric = NoAnswerRateMetric(scorer=MathJudge())
        responses = [_judged(_verdict()), _judged(_verdict(first_answer_turn=None))]

        assert metric.compute(responses) == 0.5

    def test_subset_scores_read_their_metadata(self):
        metric = ConversationScoreMetric(name="domain__news__score", scorer=SummaryJudge())

        assert metric.compute_instance(_judged(_verdict(score=1.0), domain="news")) == 1.0
        assert metric.compute_instance(_judged(_verdict(score=1.0), domain="conv")) is None

    def test_metrics_read_their_own_scorers_verdicts(self):
        metric = ConversationScoreMetric(scorer=MathJudge(name="other_judge"))
        response = _judged(_verdict())

        assert metric.compute_instance(response) is None

    def test_nothing_judged_scores_zero_with_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            value = ConversationScoreMetric(scorer=MathJudge()).compute([_judged(None)])

        assert value == 0.0
        assert "no responses judged by lic_judge" in caplog.text

    @pytest.mark.parametrize("name", ["score", "any__score", "any____score"])
    def test_malformed_names_are_rejected_at_construction(self, name):
        with pytest.raises(ValueError, match="<subset>__<category>__<metric>"):
            ConversationScoreMetric(name=name, scorer=MathJudge())


@pytest.mark.usefixtures("judge_test_env")
class TestRuns:
    @pytest.mark.anyio
    async def test_metrics_over_a_run(self, monkeypatch):
        monkeypatch.setitem(lic._MATH_JUDGE.__dict__, "judge_fn", number_judge)
        task = get_task("lost_in_conversation_math")
        early, late = (task.process_doc(MATH, index) for index in range(2))
        responses = [
            _response(task, early, ["3360", "a", "b", "c"]),
            _response(task, late, ["a", "b", "c", "3000"]),
        ]

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert metrics["any__any__score"][JUDGE] == 0.5
        assert metrics["any__any__premature_answer_rate"][JUDGE] == 0.5
        assert metrics["any__any__no_answer_rate"][JUDGE] == 0.0
        assert [response.scores for response in responses] == [{JUDGE: 1.0}, {JUDGE: 0.0}]

    @pytest.mark.anyio
    async def test_a_failed_judge_is_counted_and_excluded(self, monkeypatch, caplog):
        async def judge(prompt: str, *, system_prompt: str | None = None) -> str:
            if "[assistant] broken" in prompt:
                raise RuntimeError("judge unavailable")
            return await number_judge(prompt)

        monkeypatch.setitem(lic._MATH_JUDGE.__dict__, "judge_fn", judge)
        task = get_task("lost_in_conversation_math")
        good, bad = (task.process_doc(MATH, index) for index in range(2))
        responses = [
            _response(task, good, ["3360", "a", "b", "c"]),
            _response(task, bad, ["broken", "a", "b", "c"]),
        ]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[1].scores == {}
        assert set(responses[1].outputs[0].metadata["scoring_errors"]) == {JUDGE}
        assert _verdicts(responses[1].outputs[0]) is None
        assert metrics["any__any__score"][JUDGE] == 1.0

    @pytest.mark.anyio
    async def test_judge_output_is_saved_with_the_predictions(self, monkeypatch):
        monkeypatch.setitem(lic._MATH_JUDGE.__dict__, "judge_fn", number_judge)
        task = get_task("lost_in_conversation_math")
        instance = task.process_doc(MATH, 0)
        responses = [_response(task, instance, ["a", "3360", "b", "c"])]

        await task.score_responses(responses, ScoringContext())
        [prediction] = build_predictions(responses, metrics=task.config.metrics)

        recorded = prediction["model_output"][0]["scorer_results"][JUDGE]
        assert recorded["verdicts"]["first_answer_turn"] == 1
        assert [entry["step"] for entry in recorded["raw_judge_response"]] == [
            "categorization",
            "categorization",
            "extraction",
        ]
        assert prediction["instance_metrics"]["any__any__score"] == {JUDGE: 1.0}
        assert prediction["instance_metrics"]["any__any__premature_answer_rate"] == {JUDGE: 1.0}
