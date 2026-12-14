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
    GEMINI_JUDGE,
    QWEN_JUDGE,
    QWEN_JUDGE_MAX_TOKENS,
    QWEN_JUDGE_THINKING,
    CompatJudge,
    EndpointReplyError,
    build_compat_judge_fn,
)
from olmo_eval.inference.retry import is_retryable_error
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
TERRA = "gpt-6.1-terra"
LUNA = "gpt-6-luna"
GEMINI = "gemini-3.8-flash"
QWEN = "Qwen/Qwen3.8-27B"
PANEL_MODELS = {TERRA, LUNA, GEMINI, QWEN}
JUDGES = tuple(f"eq_bench_3_judge[{model}]" for model in (TERRA, LUNA, GEMINI, QWEN))
QWEN_ENV = {"MODEL_GATEWAY_API_KEY": "qwen-key", "MODEL_GATEWAY_BASE_URL": "http://gateway.test/v1"}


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
        if isinstance(reply, SimpleNamespace):
            return reply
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

        for name, model in zip(JUDGES[:2], (TERRA, LUNA), strict=True):
            assert configs[name] == {
                "model": model,
                "max_tokens": 8000,
                "temperature": 0.0,
                "reasoning_effort": "low",
            }
        assert configs[JUDGES[2]] == {
            "model": GEMINI,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "max_tokens": EQ_BENCH_3_JUDGE.max_tokens,
            "reasoning_effort": "low",
        }
        assert configs[JUDGES[3]] == {
            "model": QWEN,
            "base_url_env": "MODEL_GATEWAY_BASE_URL",
            "max_tokens": QWEN_JUDGE_MAX_TOKENS,
            "reasoning_effort": None,
            "chat_template_kwargs": QWEN_JUDGE_THINKING,
        }

    def test_declares_every_judges_api_key(self):
        assert get_task(SPEC).config.required_secrets == (
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "MODEL_GATEWAY_API_KEY",
            "MODEL_GATEWAY_BASE_URL",
        )

    def test_the_panel_has_its_own_task_hash(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(get_task(SPEC).config.to_dict())

        default = task_hash()
        assert default != compute_task_hash(get_task("eq_bench_3").config.to_dict())

        gemini = _scorers(get_task(SPEC))[JUDGES[2]]
        higher_effort = CompatJudge(
            model=GEMINI,
            key_env=GEMINI_JUDGE.key_env,
            base_url=GEMINI_JUDGE.base_url,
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
        models = {s.judge_fn.__dict__["judge_config"]["model"] for s in _scorers(task).values()}
        assert models == PANEL_MODELS

    def test_the_qwen_endpoint_does_not_reach_the_task_hash(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(get_task(SPEC).config.to_dict())

        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://one.test/v1")
        first = task_hash()
        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://two.test/v1")

        assert task_hash() == first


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
    async def test_qwen_reads_its_endpoint_from_the_environment(self, fake_client, monkeypatch):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        client, made = fake_client("{}")

        await build_compat_judge_fn(QWEN_JUDGE, "EQBench3RubricScorer")("q")

        assert [(c.api_key, c.base_url) for c in made] == [("qwen-key", "http://gateway.test/v1")]
        assert client.requests == [
            {
                "model": QWEN,
                "messages": [{"role": "user", "content": "q"}],
                "max_tokens": QWEN_JUDGE_MAX_TOKENS,
                "extra_body": {"chat_template_kwargs": QWEN_JUDGE_THINKING},
            }
        ]

    @pytest.mark.anyio
    @pytest.mark.parametrize("unset", sorted(QWEN_ENV))
    async def test_a_missing_qwen_setting_is_named(self, fake_client, monkeypatch, unset):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv(unset)
        _, made = fake_client()

        with pytest.raises(ValueError, match=f"{unset} is required for x with {QWEN}"):
            await build_compat_judge_fn(QWEN_JUDGE, "x")("q")
        assert made == []

    @pytest.mark.parametrize(
        "endpoint",
        [{}, {"base_url": "http://a.test", "base_url_env": "B"}],
        ids=["neither", "both"],
    )
    def test_a_judge_needs_exactly_one_endpoint(self, endpoint):
        with pytest.raises(ValueError, match="exactly one of base_url and base_url_env"):
            CompatJudge(model="m", key_env="K", **endpoint)

    @pytest.mark.anyio
    async def test_an_error_in_a_successful_reply_is_raised(self, fake_client, monkeypatch):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        error = {"code": 502, "type": "provider_error", "message": "upstream failed"}
        fake_client(SimpleNamespace(error=error))

        with pytest.raises(EndpointReplyError, match="provider_error: upstream failed") as raised:
            await build_compat_judge_fn(QWEN_JUDGE, "x")("q")
        assert raised.value.status_code == 502
        assert is_retryable_error(raised.value)

    @pytest.mark.anyio
    async def test_a_reply_without_a_completion_is_raised(self, fake_client, monkeypatch):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        fake_client(SimpleNamespace(choices=[]))

        with pytest.raises(EndpointReplyError, match="no completion in the reply"):
            await build_compat_judge_fn(QWEN_JUDGE, "x")("q")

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
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        _, made = fake_client()

        with pytest.raises(ValueError, match="GEMINI_API_KEY is required for x with gemini"):
            await build_compat_judge_fn(GEMINI_JUDGE, "x")("q")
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
        # Qwen thinks inline, drafting a score it then revises
        thinking = '<think>Draft: {"theory_of_mind": 2}. Too low.</think>\n'
        for name, analysis_score in zip(JUDGES, (18, 10, 14, 16), strict=True):
            prefix = thinking if name == JUDGES[3] else ""
            judges[name], calls[name] = _judge_by_kind(
                prefix + _judge_reply(STANDARD_SCORES),
                prefix + _judge_reply({"theory_of_mind": analysis_score}),
            )
        patch_judges(task, judges)
        responses = self._responses(task)

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert {name: len(prompts) for name, prompts in calls.items()} == dict.fromkeys(JUDGES, 2)
        analysis_scores = dict(zip(JUDGES, (90.0, 50.0, 70.0, 80.0), strict=True))
        assert metrics["task_type__analysis__rubric_score"] == analysis_scores
        assert metrics["task_type__roleplay__rubric_score"] == dict.fromkeys(JUDGES, 65.0)
        assert responses[1].scores == analysis_scores
        assert _verdicts(responses[1].outputs[0], JUDGES[1])["conversation_score"] == 10.0
        prediction = build_predictions(responses, metrics=task.config.metrics)[1]
        assert set(prediction["model_output"][0]["scorer_results"]) == set(JUDGES)

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        task = get_task(SPEC)
        terra, luna, gemini, qwen = JUDGES
        good, _ = _replies_judge(_judge_reply({"theory_of_mind": 12}))
        also_good, _ = _replies_judge(_judge_reply({"theory_of_mind": 16}))
        no_scores, _ = _replies_judge('{"warmth": 3}')
        patch_judges(task, {terra: good, luna: good, gemini: also_good, qwen: no_scores})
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

        assert responses[0].scores == {terra: 60.0, luna: 60.0, gemini: 80.0}
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {qwen}
        assert _verdicts(output, qwen) is None
        assert metrics["any__any__rubric_score"] == {
            terra: 60.0,
            luna: 60.0,
            gemini: 80.0,
            qwen: 0.0,
        }
