"""Tests for the EQ-Bench 3 judge panel task."""

import logging
from types import SimpleNamespace

import pytest

from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.types import Response
from olmo_eval.evals.tasks import eq_bench_3_judge_panel
from olmo_eval.evals.tasks.common import get_task, task_exists
from olmo_eval.evals.tasks.eq_bench_3 import EQ_BENCH_3_JUDGE
from olmo_eval.evals.tasks.eq_bench_3_judge_panel import (
    CLAUDE_JUDGE,
    GEMINI_JUDGE,
    CompatJudge,
    build_compat_judge_fn,
)
from olmo_eval.runners.io.builders import build_predictions
from olmo_eval.runners.processing.utils import compute_task_hash
from tests.evals.tasks.test_eq_bench_3 import (
    ANALYSIS_REPLY,
    ROLEPLAY_REPLY,
    STANDARD_SCORES,
    _instance,
    _judge_reply,
    _output,
    _replies_judge,
    _verdicts,
)

SPEC = "eq_bench_3_judge_panel"
GPT = "gpt-5-mini-2025-08-07"
GEMINI = "gemini-3.6-flash"
CLAUDE = "claude-sonnet-5-5"
JUDGES = tuple(f"eq_bench_3_judge[{model}]" for model in (GPT, GEMINI, CLAUDE))


def _judge_by_kind(roleplay: str, analysis: str):
    """A judge that replies by scenario type, whatever order the calls come in."""
    calls: list[str] = []

    async def judge(prompt: str, *, system_prompt: str | None = None) -> str:
        calls.append(prompt)
        return analysis if prompt.startswith("[RESPONDENT ANALYSIS TRANSCRIPT]") else roleplay

    return judge, calls


def _scorers(task) -> dict:
    """The panel's scorers by name, shared with the registered task's metrics."""
    return {metric.scorer().name: metric.scorer() for metric in task.config.metrics}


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

        monkeypatch.setattr(eq_bench_3_judge_panel, "create_async_openai_client", create)
        return client, made

    return install


class TestRegistration:
    def test_the_panel_task_is_registered_under_the_scaffold(self):
        task = get_task(SPEC)

        assert task_exists(SPEC)
        assert task.required_scaffold == "multi_turn_chat"

    def test_the_panel_generates_as_eq_bench_3_does(self):
        panel, task = get_task(SPEC), get_task("eq_bench_3")

        assert panel.config.sampling_params == task.config.sampling_params
        instance = _instance("1")
        assert panel.format_request(instance) == task.format_request(instance)

    def test_every_judge_reports_every_rubric_score(self):
        panel, task = get_task(SPEC).config, get_task("eq_bench_3").config

        assert len(panel.metrics) == len(task.metrics) * len(JUDGES)
        for judge in JUDGES:
            metrics = [m for m in panel.metrics if m.scorer().name == judge]
            assert [m.name for m in metrics] == [m.name for m in task.metrics]
            assert {m.score_key for m in metrics} == {judge}
        assert panel.get_primary_metric().name == "any__any__rubric_score"
        assert panel.get_primary_metric().scorer().name == JUDGES[0]

    def test_judge_settings(self):
        configs = {
            name: scorer.judge_fn.__dict__["judge_config"]
            for name, scorer in _scorers(get_task(SPEC)).items()
        }

        assert configs[JUDGES[0]] == {
            "model": GPT,
            "max_tokens": 8000,
            "temperature": 0.0,
            "reasoning_effort": "low",
        }
        assert configs[JUDGES[1]] == {
            "model": GEMINI,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "max_tokens": EQ_BENCH_3_JUDGE.max_tokens,
            "reasoning_effort": "low",
        }
        assert configs[JUDGES[2]] == {
            "model": CLAUDE,
            "base_url": "https://api.anthropic.com/v1/",
            "max_tokens": EQ_BENCH_3_JUDGE.max_tokens,
            "reasoning_effort": None,
        }

    def test_declares_every_judges_api_key(self):
        assert get_task(SPEC).config.required_secrets == (
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "ANTHROPIC_API_KEY",
        )

    def test_the_panel_has_its_own_task_hash(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(get_task(SPEC).config.to_dict())

        default = task_hash()
        assert default != compute_task_hash(get_task("eq_bench_3").config.to_dict())

        gemini = _scorers(get_task(SPEC))[JUDGES[1]]
        higher_effort = CompatJudge(
            model=GEMINI,
            base_url=GEMINI_JUDGE.base_url,
            key_env=GEMINI_JUDGE.key_env,
            reasoning_effort="high",
        )
        monkeypatch.setitem(gemini.__dict__, "judge_fn", build_compat_judge_fn(higher_effort, "x"))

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
            get_task(SPEC, override)

    def test_the_judge_environment_override_does_not_apply(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        task = get_task(SPEC)

        assert task.config.judge_model is None
        assert {s.judge_fn.__dict__["judge_config"]["model"] for s in _scorers(task).values()} == {
            GPT,
            GEMINI,
            CLAUDE,
        }


class TestCompatJudge:
    @pytest.mark.anyio
    async def test_calls_the_endpoint_with_its_key_and_settings(self, fake_client, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
        client, made = fake_client("first", None)
        judge = build_compat_judge_fn(GEMINI_JUDGE, "EQBench3RubricScorer")

        first = await judge("Score this.")
        second = await judge("Again.", system_prompt="Be brief.")

        assert (first, second) == ("first", "")
        assert [(c.api_key, c.base_url) for c in made] == [("gemini-key", GEMINI_JUDGE.base_url)]
        assert client.requests[0] == {
            "model": GEMINI,
            "messages": [{"role": "user", "content": "Score this."}],
            "max_tokens": EQ_BENCH_3_JUDGE.max_tokens,
            "reasoning_effort": "low",
        }
        assert client.requests[1]["messages"] == [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Again."},
        ]

    @pytest.mark.anyio
    async def test_claude_gets_no_reasoning_effort_or_temperature(self, fake_client, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
        client, made = fake_client("{}")

        await build_compat_judge_fn(CLAUDE_JUDGE, "EQBench3RubricScorer")("q")

        assert made[0].base_url == "https://api.anthropic.com/v1/"
        assert set(client.requests[0]) == {"model", "messages", "max_tokens"}

    @pytest.mark.anyio
    async def test_a_rejected_reasoning_effort_is_dropped(self, fake_client, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        client, _ = fake_client(ValueError("Unknown parameter: reasoning_effort"), "a", "b")
        judge = build_compat_judge_fn(GEMINI_JUDGE, "x")

        assert await judge("q") == "a"
        assert await judge("q") == "b"
        assert ["reasoning_effort" in request for request in client.requests] == [
            True,
            False,
            False,
        ]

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
    def _responses(self, task) -> list[Response]:
        roleplay, analysis = _instance("1"), _instance("401")
        return [
            Response(
                instance=roleplay,
                request=task.format_request(roleplay),
                outputs=[_output([ROLEPLAY_REPLY] * 3 + ["Debrief."])],
            ),
            Response(
                instance=analysis,
                request=task.format_request(analysis),
                outputs=[_output([ANALYSIS_REPLY])],
            ),
        ]

    @pytest.mark.anyio
    async def test_every_judge_scores_the_same_conversations(self, patch_judges):
        task = get_task(SPEC)
        judges, calls = {}, {}
        for name, analysis_score in zip(JUDGES, (18, 10, 14), strict=True):
            judges[name], calls[name] = _judge_by_kind(
                _judge_reply(STANDARD_SCORES), _judge_reply({"theory_of_mind": analysis_score})
            )
        patch_judges(task, judges)
        responses = self._responses(task)

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert {name: len(prompts) for name, prompts in calls.items()} == dict.fromkeys(JUDGES, 2)
        assert metrics["task_type__analysis__rubric_score"] == dict(
            zip(JUDGES, (90.0, 50.0, 70.0), strict=True)
        )
        assert metrics["task_type__roleplay__rubric_score"] == dict.fromkeys(JUDGES, 65.0)
        assert responses[1].scores == dict(zip(JUDGES, (90.0, 50.0, 70.0), strict=True))
        assert _verdicts(responses[1].outputs[0], JUDGES[1])["conversation_score"] == 10.0
        prediction = build_predictions(responses, metrics=task.config.metrics)[1]
        assert set(prediction["model_output"][0]["scorer_results"]) == set(JUDGES)

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        task = get_task(SPEC)
        gpt, gemini, claude = JUDGES
        good, _ = _replies_judge(_judge_reply({"theory_of_mind": 12}))
        also_good, _ = _replies_judge(_judge_reply({"theory_of_mind": 16}))
        no_scores, _ = _replies_judge('{"warmth": 3}')
        patch_judges(task, {gpt: good, gemini: also_good, claude: no_scores})
        analysis = _instance("401")
        responses = [
            Response(
                instance=analysis,
                request=task.format_request(analysis),
                outputs=[_output([ANALYSIS_REPLY])],
            )
        ]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {gpt: 60.0, gemini: 80.0}
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {claude}
        assert _verdicts(output, claude) is None
        assert metrics["any__any__rubric_score"] == {gpt: 60.0, gemini: 80.0, claude: 0.0}
