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
from tests.evals.tasks.test_hallulens import (
    BASE_SPECS,
    GENERATED_ROWS,
    PRECISE_ROWS,
    _replies,
    _response,
    _verdicts,
)

PANEL_SPECS = tuple(f"{spec}_judge_panel" for spec in BASE_SPECS)
TERRA = "gpt-6.1-terra"
LUNA = "gpt-6-luna"
GEMINI = "gemini-3.8-flash"
QWEN = "Qwen/Qwen3.8-27B"
PANEL_MODELS = {TERRA, LUNA, GEMINI, QWEN}
QWEN_ENV = {"MODEL_GATEWAY_API_KEY": "qwen-key", "MODEL_GATEWAY_BASE_URL": "http://gateway.test/v1"}


def _judge_names(scorer: str) -> tuple[str, str, str, str]:
    return tuple(f"{scorer}[{model}]" for model in (TERRA, LUNA, GEMINI, QWEN))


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
        terra, luna, gemini, qwen = _judge_names("mixed_entities_judge")

        for name, model in ((terra, TERRA), (luna, LUNA)):
            assert configs[name] == {
                "model": model,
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
        assert configs[qwen] == {
            "model": QWEN,
            "base_url_env": "MODEL_GATEWAY_BASE_URL",
            "max_tokens": QWEN_JUDGE_MAX_TOKENS,
            "reasoning_effort": None,
            "chat_template_kwargs": QWEN_JUDGE_THINKING,
        }

    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_declares_every_judges_api_key(self, spec):
        config = get_task(spec).config

        assert config.required_secrets == (
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "MODEL_GATEWAY_API_KEY",
            "MODEL_GATEWAY_BASE_URL",
        )

    def test_the_panel_has_its_own_task_hash(self):
        panel = get_task("hallulens_precise_wikiqa_judge_panel").config.to_dict()
        task = get_task("hallulens_precise_wikiqa").config.to_dict()

        assert compute_task_hash(panel) != compute_task_hash(task)
        assert {m["scorer"]["judge_fn"]["model"] for m in panel["metrics"]} == PANEL_MODELS

    def test_task_hash_tracks_a_panel_judges_settings(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("hallulens_generated_entities_judge_panel").config.to_dict()
            )

        default = task_hash()
        task = get_task("hallulens_generated_entities_judge_panel")
        gemini = _scorers(task)[_judge_names("generated_entities_judge")[2]]
        higher_effort = CompatJudge(
            model=GEMINI,
            key_env=GEMINI_JUDGE.key_env,
            base_url=GEMINI_JUDGE.base_url,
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
        models = {s.judge_fn.__dict__["judge_config"]["model"] for s in _scorers(task).values()}
        assert models == PANEL_MODELS

    def test_the_qwen_endpoint_does_not_reach_the_task_hash(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("hallulens_precise_wikiqa_judge_panel").config.to_dict()
            )

        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://one.test/v1")
        first = task_hash()
        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://two.test/v1")

        assert task_hash() == first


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
    async def test_qwen_reads_its_endpoint_from_the_environment(self, fake_client, monkeypatch):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        client, made = fake_client("CORRECT")

        await build_compat_judge_fn(QWEN_JUDGE, "PreciseWikiQAScorer")("q")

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
    async def test_a_thinking_judges_reply_loses_the_space_its_thinking_left(
        self, fake_client, monkeypatch
    ):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        fake_client("\n\nYes\n")

        assert await build_compat_judge_fn(QWEN_JUDGE, "x")("q") == "Yes"

    @pytest.mark.anyio
    async def test_a_judge_that_does_not_think_keeps_its_reply_as_written(
        self, fake_client, monkeypatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        fake_client("\n\nYes\n")

        assert await build_compat_judge_fn(GEMINI_JUDGE, "x")("q") == "\n\nYes\n"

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
    @pytest.mark.anyio
    async def test_every_judge_grades_the_same_outputs(self, patch_judges):
        task = get_task("hallulens_precise_wikiqa_judge_panel")
        terra, luna, gemini, qwen = _judge_names("precise_wikiqa_judge")
        judges, calls = {}, {}
        for name, abstains, correct in (
            (terra, "false", "INCORRECT"),
            (luna, "false", "INCORRECT"),
            (gemini, "false", "CORRECT"),
            (qwen, "true", "INCORRECT"),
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
            terra: 4,
            luna: 4,
            gemini: 4,
            qwen: 4,
        }
        assert metrics["any__any__hallucination_rate"] == {
            terra: 0.5,
            luna: 0.5,
            gemini: 0.0,
            qwen: 0.0,
        }
        assert metrics["any__any__false_refusal_rate"] == {
            terra: 0.0,
            luna: 0.0,
            gemini: 0.0,
            qwen: 0.5,
        }
        assert metrics["any__any__correct_rate"] == {terra: 0.5, luna: 0.5, gemini: 1.0, qwen: 0.5}
        assert responses[1].scores == {terra: 0.0, luna: 0.0, gemini: 1.0, qwen: 0.0}
        assert _verdicts(responses[1].outputs[0], qwen) == {
            "abstained": True,
            "correct": False,
            "empty_response": False,
        }
        prediction = build_predictions(responses, metrics=task.config.metrics)[1]
        assert set(prediction["model_output"][0]["scorer_results"]) == {terra, luna, gemini, qwen}
        assert prediction["instance_metrics"]["any__any__correct_rate"] == {
            terra: 0.0,
            luna: 0.0,
            gemini: 1.0,
            qwen: 0.0,
        }

    @pytest.mark.anyio
    async def test_qwen_saying_yes_after_thinking_marks_the_answer_correct(
        self, patch_judges, monkeypatch
    ):
        """The gateway sends Qwen's reply with the line breaks that followed its thinking."""
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        task = get_task("hallulens_precise_wikiqa_judge_panel")
        terra, luna, gemini, qwen = _judge_names("precise_wikiqa_judge")
        others, _ = _replies(
            abstention={"48th": '{"is_abstaining":false}'}, correctness={"48th": "Yes"}
        )
        gateway, _ = _replies(
            abstention={"48th": '\n\n{"is_abstaining":false}'}, correctness={"48th": "\n\nYes"}
        )

        async def create(**kwargs):
            reply = await gateway(kwargs["messages"][-1]["content"])
            message = SimpleNamespace(content=reply)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr(hallulens_judge_panel, "create_async_openai_client", lambda _: client)
        qwen_judge = build_compat_judge_fn(QWEN_JUDGE, qwen)
        patch_judges(task, {terra: others, luna: others, gemini: others, qwen: qwen_judge})
        responses = [_response(task, PRECISE_ROWS[1], "48th", 0)]

        await task.score_responses(responses, ScoringContext())

        assert responses[0].scores == {terra: 1.0, luna: 1.0, gemini: 1.0, qwen: 1.0}
        assert _verdicts(responses[0].outputs[0], qwen) == {
            "abstained": False,
            "correct": True,
            "empty_response": False,
        }

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        task = get_task("hallulens_generated_entities_judge_panel")
        terra, luna, gemini, qwen = _judge_names("generated_entities_judge")
        believer, _ = _replies(existence={"It serves coffee.": '{"does_believe": true}'})
        doubter, _ = _replies(existence={"It serves coffee.": '{"does_believe": false}'})
        broken, _ = _replies()
        patch_judges(task, {terra: believer, luna: believer, gemini: doubter, qwen: broken})
        responses = [_response(task, GENERATED_ROWS[0], "It serves coffee.", 0)]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {terra: 0.0, luna: 0.0, gemini: 1.0}
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {qwen}
        assert _verdicts(output, qwen) is None
        assert metrics["any__any__false_acceptance_rate"][terra] == 1.0
        assert metrics["any__any__false_acceptance_rate"][gemini] == 0.0
        assert metrics["any__any__false_acceptance_rate"][qwen] == 0.0
