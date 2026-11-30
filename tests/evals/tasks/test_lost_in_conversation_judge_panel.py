"""Tests for the Lost in Conversation judge panel tasks."""

import json
import logging
from types import SimpleNamespace

import pytest

from olmo_eval.common.execution import ScoringContext
from olmo_eval.evals.suites import get_suite
from olmo_eval.evals.tasks import lost_in_conversation as lic
from olmo_eval.evals.tasks import lost_in_conversation_judge_panel
from olmo_eval.evals.tasks.common import get_task, task_exists
from olmo_eval.evals.tasks.lost_in_conversation import LIC_JUDGE, TASK_NAMES
from olmo_eval.evals.tasks.lost_in_conversation_judge_panel import (
    CLAUDE_JUDGE,
    GEMINI_JUDGE,
    CompatJudge,
    build_compat_judge_fn,
)
from olmo_eval.runners.io.builders import build_predictions
from olmo_eval.runners.processing.utils import compute_task_hash
from tests.evals.tasks.test_lost_in_conversation import (
    MATH,
    SAMPLES,
    ScriptedJudge,
    _response,
    _verdicts,
    number_judge,
)

PANEL_SPECS = tuple(f"{name}_judge_panel" for name in TASK_NAMES)
GPT = "gpt-5-mini-2025-08-07"
GEMINI = "gemini-3.6-flash"
CLAUDE = "claude-sonnet-5-5"
JUDGES = tuple(f"lic_judge[{model}]" for model in (GPT, GEMINI, CLAUDE))
JSON_MODE = {"type": "json_object"}


@pytest.fixture(autouse=True)
def samples(monkeypatch):
    """Serve the fixture samples instead of downloading the dataset."""
    monkeypatch.setattr(lic, "_load_dataset", lambda path, filename, revision: SAMPLES)


def _scorers(task) -> dict:
    """The panel's judges by name, shared with the registered task's metrics."""
    return {
        metric.scorer().name: metric.scorer()
        for metric in task.config.metrics
        if isinstance(metric.scorer(), lic.LostInConversationJudge)
    }


@pytest.fixture
def patch_judges(monkeypatch):
    """Swap each named panel judge's callable on the scorers the task's metrics share."""

    def apply(task, judges: dict) -> None:
        for name, scorer in _scorers(task).items():
            monkeypatch.setitem(scorer.__dict__, "judge_fn", judges[name])

    return apply


class FakeClient:
    """An OpenAI client stand-in that records each request and replies in turn."""

    def __init__(self, replies):
        self.requests: list[dict] = []
        self._replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


@pytest.fixture
def fake_client(monkeypatch):
    """Route the panel's endpoint clients to a FakeClient, recording the credentials used."""
    made: list = []

    def install(*replies):
        client = FakeClient(replies)

        def create(credentials):
            made.append(credentials)
            return client

        monkeypatch.setattr(lost_in_conversation_judge_panel, "create_async_openai_client", create)
        return client, made

    return install


async def discussion_judge(prompt: str, *, system_prompt: str | None = None) -> str:
    """A judge that calls every reply a discussion."""
    return json.dumps({"response_type": "discussion"})


async def eager_judge(prompt: str, *, system_prompt: str | None = None) -> str:
    """A judge that calls every reply an answer attempt and extracts its digits."""
    if ScriptedJudge.kind(prompt) == "categorization":
        return json.dumps({"response_type": "answer_attempt"})
    reply = prompt.rpartition("[assistant] ")[2]
    return json.dumps({"answer": "".join(ch for ch in reply if ch.isdigit())})


class TestRegistration:
    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_panel_tasks_and_their_full_variants_are_registered(self, spec):
        assert task_exists(spec)
        assert task_exists(f"{spec}:full")
        assert get_task(spec).required_scaffold == "multi_turn_chat"
        assert get_task(f"{spec}:full").config.to_dict()["formatter"]["setting"] == "full"

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, TASK_NAMES, strict=True))
    def test_the_panel_asks_as_its_task_does(self, spec, base):
        panel, task = get_task(spec), get_task(base)

        assert panel.config.get_data_source() == task.config.get_data_source()
        assert panel.config.sampling_params == task.config.sampling_params
        assert panel.config.dependencies == task.config.dependencies
        assert [panel.format_request(i) for i in panel.instances] == [
            task.format_request(i) for i in task.instances
        ]

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, TASK_NAMES, strict=True))
    def test_every_judge_reports_every_metric(self, spec, base):
        panel, task = get_task(spec).config, get_task(base).config
        names = [m.name for m in task.metrics]

        assert [(m.scorer().name, m.name) for m in panel.metrics] == [
            (judge, name) for judge in JUDGES for name in names
        ]
        assert panel.get_primary_metric().name == task.get_primary_metric().name
        assert panel.get_primary_metric().scorer().name == JUDGES[0]

    def test_judge_settings(self):
        configs = {
            name: scorer.judge_fn.__dict__["judge_config"]
            for name, scorer in _scorers(get_task("lost_in_conversation_math_judge_panel")).items()
        }

        assert configs[JUDGES[0]] == {
            "model": GPT,
            "max_tokens": LIC_JUDGE.max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "response_format": JSON_MODE,
        }
        assert configs[JUDGES[1]] == {
            "model": GEMINI,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "max_tokens": LIC_JUDGE.max_tokens,
            "reasoning_effort": "low",
            "response_format": JSON_MODE,
        }
        assert configs[JUDGES[2]] == {
            "model": CLAUDE,
            "base_url": "https://api.anthropic.com/v1/",
            "max_tokens": LIC_JUDGE.max_tokens,
            "reasoning_effort": None,
        }

    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_declares_every_judges_api_key(self, spec):
        task = get_task(spec)

        assert not task.judged
        assert task.config.required_secrets == (
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "ANTHROPIC_API_KEY",
        )

    def test_the_panel_has_its_own_task_hash(self):
        panel = get_task("lost_in_conversation_math_judge_panel").config.to_dict()
        task = get_task("lost_in_conversation_math").config.to_dict()

        assert compute_task_hash(panel) != compute_task_hash(task)
        assert {m["scorer"]["judge_fn"]["model"] for m in panel["metrics"]} == {GPT, GEMINI, CLAUDE}

    def test_task_hash_tracks_a_panel_judges_settings(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("lost_in_conversation_actions_judge_panel").config.to_dict()
            )

        default = task_hash()
        gemini = _scorers(get_task("lost_in_conversation_actions_judge_panel"))[JUDGES[1]]
        without_json = CompatJudge(
            model=GEMINI,
            base_url=GEMINI_JUDGE.base_url,
            key_env=GEMINI_JUDGE.key_env,
            reasoning_effort="low",
        )
        monkeypatch.setitem(gemini.__dict__, "judge_fn", build_compat_judge_fn(without_json, "x"))

        assert task_hash() != default

    @pytest.mark.parametrize(
        "override",
        [
            {"judge_model": "gpt-5.5"},
            {"judge_reasoning_effort": "high"},
            {"judge_max_tokens": 64},
            {"judge_temperature": 0.5},
        ],
        ids=["model", "effort", "max-tokens", "temperature"],
    )
    def test_judge_overrides_are_rejected(self, override):
        with pytest.raises(ValueError, match="judges are fixed"):
            get_task("lost_in_conversation_math_judge_panel", override)

    def test_the_judge_environment_override_does_not_apply(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        task = get_task("lost_in_conversation_summary_judge_panel")

        assert task.config.judge_model is None
        models = {s.judge_fn.__dict__["judge_config"]["model"] for s in _scorers(task).values()}
        assert models == {GPT, GEMINI, CLAUDE}

    def test_the_panel_tasks_are_not_in_the_suites(self):
        for suite in ("lost_in_conversation", "lost_in_conversation:full"):
            assert not any("judge_panel" in task for task in get_suite(suite).tasks)


class TestCompatJudge:
    @pytest.mark.anyio
    async def test_gemini_is_called_with_its_key_settings_and_json_mode(
        self, fake_client, monkeypatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
        client, made = fake_client("first", None)
        judge = build_compat_judge_fn(GEMINI_JUDGE, "MathJudge")

        first = await judge("Classify this.")
        second = await judge("Classify that.", system_prompt="Be brief.")

        assert (first, second) == ("first", "")
        assert [(c.api_key, c.base_url) for c in made] == [("gemini-key", GEMINI_JUDGE.base_url)]
        assert client.requests == [
            {
                "model": GEMINI,
                "messages": [{"role": "user", "content": "Classify this."}],
                "max_tokens": LIC_JUDGE.max_tokens,
                "reasoning_effort": "low",
                "response_format": JSON_MODE,
            },
            {
                "model": GEMINI,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Classify that."},
                ],
                "max_tokens": LIC_JUDGE.max_tokens,
                "reasoning_effort": "low",
                "response_format": JSON_MODE,
            },
        ]

    @pytest.mark.anyio
    async def test_claude_gets_no_effort_temperature_or_response_format(
        self, fake_client, monkeypatch
    ):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
        client, made = fake_client('{"response_type": "discussion"}')

        await build_compat_judge_fn(CLAUDE_JUDGE, "MathJudge")("q")

        assert made[0].base_url == "https://api.anthropic.com/v1/"
        assert set(client.requests[0]) == {"model", "messages", "max_tokens"}

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("error", "kept"),
        [
            ("Unknown parameter: reasoning_effort", "response_format"),
            ("Invalid value for response_format", "reasoning_effort"),
        ],
        ids=["reasoning-effort", "response-format"],
    )
    async def test_a_rejected_setting_is_dropped(self, fake_client, monkeypatch, error, kept):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        client, _ = fake_client(ValueError(error), "a", "b")
        judge = build_compat_judge_fn(GEMINI_JUDGE, "x")
        dropped = ({"reasoning_effort", "response_format"} - {kept}).pop()

        assert await judge("q") == "a"
        assert await judge("q") == "b"
        assert [dropped in request for request in client.requests] == [True, False, False]
        assert all(kept in request for request in client.requests)

    @pytest.mark.anyio
    async def test_both_settings_can_be_dropped(self, fake_client, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        client, _ = fake_client(
            ValueError("unknown field reasoning_effort"),
            ValueError("unknown field response_format"),
            "a",
        )

        assert await build_compat_judge_fn(GEMINI_JUDGE, "x")("q") == "a"
        assert set(client.requests[-1]) == {"model", "messages", "max_tokens"}

    @pytest.mark.anyio
    async def test_other_errors_are_raised(self, fake_client, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        client, _ = fake_client(RuntimeError("overloaded"))

        with pytest.raises(RuntimeError, match="overloaded"):
            await build_compat_judge_fn(GEMINI_JUDGE, "x")("q")
        assert len(client.requests) == 1

    @pytest.mark.anyio
    async def test_a_missing_key_is_named(self, fake_client, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        _, made = fake_client()

        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is required for x with claude"):
            await build_compat_judge_fn(CLAUDE_JUDGE, "x")("q")
        assert made == []


@pytest.mark.usefixtures("judge_test_env")
class TestEndToEnd:
    @pytest.mark.anyio
    async def test_every_judge_judges_the_same_conversations(self, patch_judges):
        task = get_task("lost_in_conversation_math_judge_panel")
        gpt, gemini, claude = JUDGES
        patch_judges(task, {gpt: number_judge, gemini: discussion_judge, claude: eager_judge})
        responses = [_response(task, task.process_doc(MATH, 0), ["a", "3360", "b", "c"])]

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {gpt: 1.0, gemini: 0.0, claude: 1.0}
        assert metrics["any__any__score"] == {gpt: 1.0, gemini: 0.0, claude: 1.0}
        assert metrics["any__any__no_answer_rate"] == {gpt: 0.0, gemini: 1.0, claude: 0.0}
        output = responses[0].outputs[0]
        assert [_verdicts(output, judge)["first_answer_turn"] for judge in JUDGES] == [1, None, 0]
        assert _verdicts(output, claude)["turns"][0]["answer"] == ""
        prediction = build_predictions(responses, metrics=task.config.metrics)[0]
        assert set(prediction["model_output"][0]["scorer_results"]) == set(JUDGES)
        assert prediction["instance_metrics"]["any__any__premature_answer_rate"] == {
            gpt: 1.0,
            claude: 1.0,
        }

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        async def unavailable(prompt: str, *, system_prompt: str | None = None) -> str:
            raise RuntimeError("judge unavailable")

        task = get_task("lost_in_conversation_math_judge_panel:full")
        gpt, gemini, claude = JUDGES
        patch_judges(task, {gpt: number_judge, gemini: eager_judge, claude: unavailable})
        responses = [_response(task, task.process_doc(MATH, 0), ["It is 3360."])]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {gpt: 1.0, gemini: 1.0}
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {claude}
        assert _verdicts(output, claude) is None
        assert metrics["any__any__score"][gpt] == 1.0
        assert metrics["any__any__score"][claude] == 0.0
