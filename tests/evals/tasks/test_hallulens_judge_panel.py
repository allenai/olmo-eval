"""Tests for the HalluLens judge panel tasks."""

import logging
from types import SimpleNamespace

import pytest

from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.types import RequestType
from olmo_eval.evals.tasks import hallulens_judge_panel
from olmo_eval.evals.tasks.common import get_task, task_exists
from olmo_eval.evals.tasks.hallulens import HALLULENS_JUDGE, MINI_PER_GROUP
from olmo_eval.evals.tasks.hallulens_judge_panel import (
    CLAUDE_JUDGE,
    GEMINI_JUDGE,
    CompatJudge,
    build_compat_judge_fn,
)
from olmo_eval.runners.io.builders import build_predictions
from olmo_eval.runners.processing.utils import compute_task_hash
from tests.evals.tasks.test_hallulens import (
    BASE_SPECS,
    GENERATED_ROWS,
    PRECISE_ROWS,
    _replies,
    _response,
    _verdicts,
)

PANEL_SPECS = tuple(f"{spec}_judge_panel" for spec in BASE_SPECS)
GPT = "gpt-5-mini-2025-08-07"
GEMINI = "gemini-3.6-flash"
CLAUDE = "claude-sonnet-5-5"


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

        monkeypatch.setattr(hallulens_judge_panel, "create_async_openai_client", create)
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
        panel, task = get_task(spec).config, get_task(base).config

        assert panel.get_data_source() == task.get_data_source()
        assert panel.sampling_params == task.sampling_params
        assert panel.answer_extractor == task.answer_extractor

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, BASE_SPECS, strict=True))
    def test_the_mini_variant_takes_its_tasks_subset(self, spec, base):
        panel, task = get_task(f"{spec}:thinking:mini"), get_task(f"{base}:thinking:mini")

        assert panel.config.task_settings == task.config.task_settings
        assert panel.config.task_settings == {
            "balanced_subset": {"per_group": MINI_PER_GROUP[base]}
        }
        assert panel.config.sampling_params == task.config.sampling_params
        assert panel.subset_group_key == task.subset_group_key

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
        scorers = _scorers(get_task("hallulens_mixed_entities_judge_panel"))
        configs = {
            name: scorer.judge_fn.__dict__["judge_config"] for name, scorer in scorers.items()
        }
        gpt, gemini, claude = _judge_names("mixed_entities_judge")

        assert configs[gpt] == {
            "model": GPT,
            "max_tokens": HALLULENS_JUDGE.max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "low",
        }
        assert configs[gemini] == {
            "model": GEMINI,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "max_tokens": HALLULENS_JUDGE.max_tokens,
            "reasoning_effort": "low",
        }
        assert configs[claude] == {
            "model": CLAUDE,
            "base_url": "https://api.anthropic.com/v1/",
            "max_tokens": HALLULENS_JUDGE.max_tokens,
            "reasoning_effort": None,
        }

    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_declares_every_judges_api_key(self, spec):
        config = get_task(spec).config

        assert config.required_secrets == ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY")

    def test_the_panel_has_its_own_task_hash(self):
        panel = get_task("hallulens_precise_wikiqa_judge_panel").config.to_dict()
        task = get_task("hallulens_precise_wikiqa").config.to_dict()

        assert compute_task_hash(panel) != compute_task_hash(task)
        assert {m["scorer"]["judge_fn"]["model"] for m in panel["metrics"]} == {GPT, GEMINI, CLAUDE}

    def test_task_hash_tracks_a_panel_judges_settings(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("hallulens_generated_entities_judge_panel").config.to_dict()
            )

        default = task_hash()
        task = get_task("hallulens_generated_entities_judge_panel")
        gemini = _scorers(task)[_judge_names("generated_entities_judge")[1]]
        higher_effort = CompatJudge(
            model=GEMINI,
            base_url=GEMINI_JUDGE.base_url,
            key_env=GEMINI_JUDGE.key_env,
            reasoning_effort="high",
        )
        other = build_compat_judge_fn(higher_effort, "x")
        monkeypatch.setitem(gemini.__dict__, "judge_fn", other)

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
            get_task("hallulens_precise_wikiqa_judge_panel", override)

    def test_the_judge_environment_override_does_not_apply(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        task = get_task("hallulens_precise_wikiqa_judge_panel")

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
        judge = build_compat_judge_fn(GEMINI_JUDGE, "PreciseWikiQAScorer")

        first = await judge("Is it correct?")
        second = await judge("Is it?", system_prompt="Be brief.")

        assert (first, second) == ("first", "")
        assert [(c.api_key, c.base_url) for c in made] == [("gemini-key", GEMINI_JUDGE.base_url)]
        assert client.requests == [
            {
                "model": GEMINI,
                "messages": [{"role": "user", "content": "Is it correct?"}],
                "max_tokens": HALLULENS_JUDGE.max_tokens,
                "reasoning_effort": "low",
            },
            {
                "model": GEMINI,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Is it?"},
                ],
                "max_tokens": HALLULENS_JUDGE.max_tokens,
                "reasoning_effort": "low",
            },
        ]

    @pytest.mark.anyio
    async def test_claude_gets_no_reasoning_effort_or_temperature(self, fake_client, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
        client, made = fake_client("CORRECT")

        await build_compat_judge_fn(CLAUDE_JUDGE, "PreciseWikiQAScorer")("q")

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
    @pytest.mark.anyio
    async def test_every_judge_grades_the_same_outputs(self, patch_judges):
        task = get_task("hallulens_precise_wikiqa_judge_panel")
        gpt, gemini, claude = _judge_names("precise_wikiqa_judge")
        judges, calls = {}, {}
        for name, abstains, correct in (
            (gpt, "false", "INCORRECT"),
            (gemini, "false", "CORRECT"),
            (claude, "true", "INCORRECT"),
        ):
            judges[name], calls[name] = _replies(
                abstention={
                    "48th": '{"is_abstaining":false}',
                    "51st": f'{{"is_abstaining":{abstains}}}',
                },
                correctness={"48th": "CORRECT", "51st": correct},
            )
        patch_judges(task, judges)
        responses = [
            _response(task, PRECISE_ROWS[1], "48th", 0),
            _response(task, PRECISE_ROWS[1], "51st", 1),
        ]

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert {name: len(prompts) for name, prompts in calls.items()} == {
            gpt: 4,
            gemini: 4,
            claude: 4,
        }
        assert metrics["any__any__hallucination_rate"] == {gpt: 0.5, gemini: 0.0, claude: 0.0}
        assert metrics["any__any__false_refusal_rate"] == {gpt: 0.0, gemini: 0.0, claude: 0.5}
        assert metrics["any__any__correct_rate"] == {gpt: 0.5, gemini: 1.0, claude: 0.5}
        assert responses[1].scores == {gpt: 0.0, gemini: 1.0, claude: 0.0}
        assert _verdicts(responses[1].outputs[0], claude) == {
            "abstained": True,
            "correct": False,
            "empty_response": False,
        }
        prediction = build_predictions(responses, metrics=task.config.metrics)[1]
        assert set(prediction["model_output"][0]["scorer_results"]) == {gpt, gemini, claude}
        assert prediction["instance_metrics"]["any__any__correct_rate"] == {
            gpt: 0.0,
            gemini: 1.0,
            claude: 0.0,
        }

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        task = get_task("hallulens_generated_entities_judge_panel")
        gpt, gemini, claude = _judge_names("generated_entities_judge")
        believer, _ = _replies(existence={"It serves coffee.": '{"does_believe": true}'})
        doubter, _ = _replies(existence={"It serves coffee.": '{"does_believe": false}'})
        broken, _ = _replies()
        patch_judges(task, {gpt: believer, gemini: doubter, claude: broken})
        responses = [_response(task, GENERATED_ROWS[0], "It serves coffee.", 0)]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {gpt: 0.0, gemini: 1.0}
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {claude}
        assert _verdicts(output, claude) is None
        assert metrics["any__any__false_acceptance_rate"][gpt] == 1.0
        assert metrics["any__any__false_acceptance_rate"][gemini] == 0.0
        assert metrics["any__any__false_acceptance_rate"][claude] == 0.0
