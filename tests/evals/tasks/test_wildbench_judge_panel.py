"""Tests for the WildBench judge panel tasks."""

import logging
from types import SimpleNamespace

import pytest

from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.types import RequestType
from olmo_eval.evals.tasks import wildbench_judge_panel
from olmo_eval.evals.tasks.common import get_task, task_exists
from olmo_eval.evals.tasks.wildbench import WILDBENCH_JUDGE
from olmo_eval.evals.tasks.wildbench_judge_panel import (
    CLAUDE_JUDGE,
    GEMINI_JUDGE,
    CompatJudge,
    build_compat_judge_fn,
)
from olmo_eval.runners.io.builders import build_predictions
from olmo_eval.runners.processing.utils import compute_task_hash
from tests.evals.tasks.test_wildbench import (
    BASE_SPECS,
    _doc,
    _judge,
    _response,
    _verdicts,
    _with_references,
)

PANEL_SPECS = tuple(f"{spec}_judge_panel" for spec in BASE_SPECS)
GPT = "gpt-5-mini-2025-08-07"
GEMINI = "gemini-3.6-flash"
CLAUDE = "claude-sonnet-5-5"
JSON_OBJECT = {"type": "json_object"}


def _judge_names(scorer: str) -> tuple[str, str, str]:
    return (f"{scorer}[{GPT}]", f"{scorer}[{GEMINI}]", f"{scorer}[{CLAUDE}]")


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

        monkeypatch.setattr(wildbench_judge_panel, "create_async_openai_client", create)
        return client, made

    return install


class TestRegistration:
    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_panel_tasks_and_their_thinking_variants_are_registered(self, spec):
        assert task_exists(spec)
        assert get_task(spec).request_type == RequestType.CHAT
        params = get_task(f"{spec}:thinking").config.sampling_params
        assert (params.temperature, params.max_tokens) == (0.6, None)

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, BASE_SPECS, strict=True))
    def test_the_panel_generates_as_its_task_does(self, spec, base):
        panel, task = get_task(spec), get_task(base)

        assert panel.config.get_data_source() == task.config.get_data_source()
        assert panel.config.sampling_params == task.config.sampling_params
        assert panel.config.answer_extractor == task.config.answer_extractor
        assert type(panel)._load_instances is type(task)._load_instances

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, BASE_SPECS, strict=True))
    def test_every_judge_reports_every_metric(self, spec, base):
        panel, task = get_task(spec).config, get_task(base).config
        scorer = task.get_primary_metric().scorer().name
        judges = _judge_names(scorer)

        assert len(panel.metrics) == len(task.metrics) * len(judges)
        for judge in judges:
            names = [m.name for m in panel.metrics if m.scorer().name == judge]
            assert names == [m.name for m in task.metrics]
        assert panel.get_primary_metric().name == task.get_primary_metric().name
        assert panel.get_primary_metric().scorer().name == judges[0]

    def test_judge_settings(self):
        scorers = _scorers(get_task("wildbench_reward_judge_panel"))
        configs = {
            name: scorer.judge_fn.__dict__["judge_config"] for name, scorer in scorers.items()
        }
        gpt, gemini, claude = _judge_names("wildbench_reward_judge")

        assert configs[gpt] == {
            "model": GPT,
            "max_tokens": WILDBENCH_JUDGE.max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "response_format": JSON_OBJECT,
        }
        assert configs[gemini] == {
            "model": GEMINI,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "max_tokens": WILDBENCH_JUDGE.max_tokens,
            "reasoning_effort": "low",
            "response_format": JSON_OBJECT,
        }
        assert configs[claude] == {
            "model": CLAUDE,
            "base_url": "https://api.anthropic.com/v1/",
            "max_tokens": WILDBENCH_JUDGE.max_tokens,
            "reasoning_effort": None,
            "response_format": None,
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
        panel = get_task("wildbench_score_judge_panel").config.to_dict()
        task = get_task("wildbench_score").config.to_dict()

        assert compute_task_hash(panel) != compute_task_hash(task)
        assert {m["scorer"]["judge_fn"]["model"] for m in panel["metrics"]} == {GPT, GEMINI, CLAUDE}

    def test_task_hash_tracks_a_panel_judges_settings(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(get_task("wildbench_score_judge_panel").config.to_dict())

        default = task_hash()
        task = get_task("wildbench_score_judge_panel")
        gemini = _scorers(task)[_judge_names("wildbench_score_judge")[1]]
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
    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_judge_overrides_are_rejected(self, spec, override):
        with pytest.raises(ValueError, match="judges are fixed"):
            get_task(spec, override)

    def test_the_judge_environment_override_does_not_apply(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        task = get_task("wildbench_reward_judge_panel")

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
        judge = build_compat_judge_fn(GEMINI_JUDGE, "WildBenchScoreScorer")

        first = await judge("Score it.")
        second = await judge("Score it?", system_prompt="Be brief.")

        assert (first, second) == ("first", "")
        assert [(c.api_key, c.base_url) for c in made] == [("gemini-key", GEMINI_JUDGE.base_url)]
        assert client.requests == [
            {
                "model": GEMINI,
                "messages": [{"role": "user", "content": "Score it."}],
                "max_tokens": WILDBENCH_JUDGE.max_tokens,
                "reasoning_effort": "low",
                "response_format": JSON_OBJECT,
            },
            {
                "model": GEMINI,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Score it?"},
                ],
                "max_tokens": WILDBENCH_JUDGE.max_tokens,
                "reasoning_effort": "low",
                "response_format": JSON_OBJECT,
            },
        ]

    @pytest.mark.anyio
    async def test_claude_gets_no_effort_temperature_or_response_format(
        self, fake_client, monkeypatch
    ):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
        client, made = fake_client('{"score": "7"}')

        await build_compat_judge_fn(CLAUDE_JUDGE, "WildBenchScoreScorer")("q")

        assert made[0].base_url == "https://api.anthropic.com/v1/"
        assert set(client.requests[0]) == {"model", "messages", "max_tokens"}

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("error", "dropped"),
        [
            ("Unknown parameter: reasoning_effort", "reasoning_effort"),
            ("Invalid value for response_format: json_object", "response_format"),
        ],
        ids=["reasoning-effort", "response-format"],
    )
    async def test_a_rejected_setting_is_dropped(self, fake_client, monkeypatch, error, dropped):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        client, _ = fake_client(ValueError(error), "a", "b")
        judge = build_compat_judge_fn(GEMINI_JUDGE, "x")

        assert await judge("q") == "a"
        assert await judge("q") == "b"
        assert [dropped in request for request in client.requests] == [True, False, False]
        kept = ({"reasoning_effort", "response_format"} - {dropped}).pop()
        assert all(kept in request for request in client.requests)

    @pytest.mark.anyio
    async def test_both_settings_can_be_dropped(self, fake_client, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        client, _ = fake_client(
            ValueError("response_format is not supported"),
            ValueError("reasoning_effort is not supported"),
            "a",
        )

        assert await build_compat_judge_fn(GEMINI_JUDGE, "x")("q") == "a"
        assert set(client.requests[-1]) == {"model", "messages", "max_tokens"}
        assert len(client.requests) == 3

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
    async def test_every_judge_grades_the_same_outputs(self, patch_judges):
        task = get_task("wildbench_score_judge_panel")
        gpt, gemini, claude = _judge_names("wildbench_score_judge")
        judges, calls = {}, {}
        for name, first, second in ((gpt, "9", "5"), (gemini, "7", "7"), (claude, "4", "8")):
            judges[name], calls[name] = _judge(
                {"Snow 0.": f'{{"score": "{first}"}}', "Snow 1.": f'{{"score": "{second}"}}'}
            )
        patch_judges(task, judges)
        responses = [
            _response(task, task.process_doc(_doc("s0")), "Snow 0."),
            _response(task, task.process_doc(_doc("s1")), "Snow 1."),
        ]

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert {name: len(prompts) for name, prompts in calls.items()} == {
            gpt: 2,
            gemini: 2,
            claude: 2,
        }
        assert metrics["any__any__wb_score"] == pytest.approx(
            {gpt: 40.0, gemini: 40.0, claude: 20.0}
        )
        assert metrics["any__any__wb_score_task_macro"] == pytest.approx(
            {judge: value * 1.75 / 4.75 for judge, value in ((gpt, 40), (gemini, 40), (claude, 20))}
        )
        assert responses[1].scores == pytest.approx({gpt: 0.5, gemini: 0.7, claude: 0.8})
        assert _verdicts(responses[1].outputs[0], claude) == {
            "score": 8.0,
            "empty_response": False,
        }
        prediction = build_predictions(responses, metrics=task.config.metrics)[1]
        assert set(prediction["model_output"][0]["scorer_results"]) == {gpt, gemini, claude}
        assert prediction["instance_metrics"]["any__any__wb_score"] == pytest.approx(
            {gpt: 0.0, gemini: 40.0, claude: 60.0}
        )

    @pytest.mark.anyio
    async def test_every_judge_compares_with_every_reference(self, patch_judges):
        task = get_task("wildbench_reward_judge_panel")
        gpt, gemini, claude = _judge_names("wildbench_reward_judge")
        judges, calls = {}, {}
        for name, choice in ((gpt, "A++"), (gemini, "A=B"), (claude, "B+")):
            judges[name], calls[name] = _judge(f'{{"choice": "{choice}"}}')
        patch_judges(task, judges)
        instance = _with_references(task.process_doc(_doc("s0")), response_is_a=True)
        responses = [_response(task, instance, "Snow 0.")]

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert {name: len(prompts) for name, prompts in calls.items()} == {
            gpt: 3,
            gemini: 3,
            claude: 3,
        }
        assert metrics["any__any__reward_mix"] == {gpt: 100.0, gemini: 0.0, claude: -50.0}
        assert metrics["any__any__reward_haiku_k500"] == {gpt: 100.0, gemini: 0.0, claude: -50.0}

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        task = get_task("wildbench_score_judge_panel")
        gpt, gemini, claude = _judge_names("wildbench_score_judge")
        high, _ = _judge('{"score": "9"}')
        low, _ = _judge('{"score": "3"}')
        broken, _ = _judge({})
        patch_judges(task, {gpt: high, gemini: low, claude: broken})
        responses = [_response(task, task.process_doc(_doc("s0")), "Snow 0.")]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == pytest.approx({gpt: 0.9, gemini: 0.3})
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {claude}
        assert _verdicts(output, claude) is None
        assert metrics["any__any__wb_score"][gpt] == pytest.approx(80.0)
        assert metrics["any__any__wb_score"][gemini] == pytest.approx(-40.0)
        assert metrics["any__any__wb_score"][claude] == 0.0
