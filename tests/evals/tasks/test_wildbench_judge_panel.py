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
from tests.evals.tasks.test_wildbench import (
    BASE_SPECS,
    _doc,
    _judge,
    _response,
    _verdicts,
    _with_references,
)

PANEL_SPECS = tuple(f"{spec}_judge_panel" for spec in BASE_SPECS)
TERRA = "gpt-6.1-terra"
LUNA = "gpt-6-luna"
GEMINI = "gemini-3.8-flash"
QWEN = "Qwen/Qwen3.8-27B"
PANEL_MODELS = {TERRA, LUNA, GEMINI, QWEN}
QWEN_ENV = {"MODEL_GATEWAY_API_KEY": "qwen-key", "MODEL_GATEWAY_BASE_URL": "http://gateway.test/v1"}
JSON_OBJECT = {"type": "json_object"}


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
        terra, luna, gemini, qwen = _judge_names("wildbench_reward_judge")

        for name, model in ((terra, TERRA), (luna, LUNA)):
            assert configs[name] == {
                "model": model,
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
        assert configs[qwen] == {
            "model": QWEN,
            "base_url_env": "MODEL_GATEWAY_BASE_URL",
            "max_tokens": QWEN_JUDGE_MAX_TOKENS,
            "reasoning_effort": None,
            "chat_template_kwargs": QWEN_JUDGE_THINKING,
            "response_format": None,
        }

    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_declares_every_judges_api_key(self, spec):
        task = get_task(spec)

        assert not task.judged
        assert task.config.required_secrets == (
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "MODEL_GATEWAY_API_KEY",
            "MODEL_GATEWAY_BASE_URL",
        )

    def test_the_panel_has_its_own_task_hash(self):
        panel = get_task("wildbench_score_judge_panel").config.to_dict()
        task = get_task("wildbench_score").config.to_dict()

        assert compute_task_hash(panel) != compute_task_hash(task)
        assert {m["scorer"]["judge_fn"]["model"] for m in panel["metrics"]} == PANEL_MODELS

    def test_task_hash_tracks_a_panel_judges_settings(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(get_task("wildbench_score_judge_panel").config.to_dict())

        default = task_hash()
        task = get_task("wildbench_score_judge_panel")
        gemini = _scorers(task)[_judge_names("wildbench_score_judge")[2]]
        without_json = CompatJudge(
            model=GEMINI,
            key_env=GEMINI_JUDGE.key_env,
            base_url=GEMINI_JUDGE.base_url,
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
        models = {s.judge_fn.__dict__["judge_config"]["model"] for s in _scorers(task).values()}
        assert models == PANEL_MODELS

    def test_the_qwen_endpoint_does_not_reach_the_task_hash(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(get_task("wildbench_score_judge_panel").config.to_dict())

        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://one.test/v1")
        first = task_hash()
        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://two.test/v1")

        assert task_hash() == first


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
    async def test_qwen_reads_its_endpoint_from_the_environment(self, fake_client, monkeypatch):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        client, made = fake_client('{"score": "7"}')

        await build_compat_judge_fn(QWEN_JUDGE, "WildBenchScoreScorer")("q")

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
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        _, made = fake_client()

        with pytest.raises(ValueError, match="GEMINI_API_KEY is required for x with gemini"):
            await build_compat_judge_fn(GEMINI_JUDGE, "x")("q")
        assert made == []


@pytest.mark.usefixtures("judge_test_env")
class TestEndToEnd:
    @pytest.mark.anyio
    async def test_every_judge_grades_the_same_outputs(self, patch_judges):
        task = get_task("wildbench_score_judge_panel")
        terra, luna, gemini, qwen = _judge_names("wildbench_score_judge")
        judges, calls = {}, {}
        scores = ((terra, "9", "5"), (luna, "9", "5"), (gemini, "7", "7"), (qwen, "4", "8"))
        for name, first, second in scores:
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
            terra: 2,
            luna: 2,
            gemini: 2,
            qwen: 2,
        }
        wb_scores = {terra: 40.0, luna: 40.0, gemini: 40.0, qwen: 20.0}
        assert metrics["any__any__wb_score"] == pytest.approx(wb_scores)
        assert metrics["any__any__wb_score_task_macro"] == pytest.approx(
            {judge: value * 1.75 / 4.75 for judge, value in wb_scores.items()}
        )
        assert responses[1].scores == pytest.approx({terra: 0.5, luna: 0.5, gemini: 0.7, qwen: 0.8})
        assert _verdicts(responses[1].outputs[0], qwen) == {
            "score": 8.0,
            "empty_response": False,
        }
        prediction = build_predictions(responses, metrics=task.config.metrics)[1]
        assert set(prediction["model_output"][0]["scorer_results"]) == {terra, luna, gemini, qwen}
        assert prediction["instance_metrics"]["any__any__wb_score"] == pytest.approx(
            {terra: 0.0, luna: 0.0, gemini: 40.0, qwen: 60.0}
        )

    @pytest.mark.anyio
    async def test_every_judge_compares_with_every_reference(self, patch_judges):
        task = get_task("wildbench_reward_judge_panel")
        terra, luna, gemini, qwen = _judge_names("wildbench_reward_judge")
        judges, calls = {}, {}
        for name, choice in ((terra, "A++"), (luna, "A+"), (gemini, "A=B"), (qwen, "B+")):
            judges[name], calls[name] = _judge(f'{{"choice": "{choice}"}}')
        patch_judges(task, judges)
        instance = _with_references(task.process_doc(_doc("s0")), response_is_a=True)
        responses = [_response(task, instance, "Snow 0.")]

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert {name: len(prompts) for name, prompts in calls.items()} == {
            terra: 3,
            luna: 3,
            gemini: 3,
            qwen: 3,
        }
        rewards = {terra: 100.0, luna: 50.0, gemini: 0.0, qwen: -50.0}
        assert metrics["any__any__reward_mix"] == rewards
        assert metrics["any__any__reward_haiku_k500"] == rewards

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        task = get_task("wildbench_score_judge_panel")
        terra, luna, gemini, qwen = _judge_names("wildbench_score_judge")
        high, _ = _judge('{"score": "9"}')
        low, _ = _judge('{"score": "3"}')
        broken, _ = _judge({})
        patch_judges(task, {terra: high, luna: high, gemini: low, qwen: broken})
        responses = [_response(task, task.process_doc(_doc("s0")), "Snow 0.")]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == pytest.approx({terra: 0.9, luna: 0.9, gemini: 0.3})
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {qwen}
        assert _verdicts(output, qwen) is None
        assert metrics["any__any__wb_score"][terra] == pytest.approx(80.0)
        assert metrics["any__any__wb_score"][gemini] == pytest.approx(-40.0)
        assert metrics["any__any__wb_score"][qwen] == 0.0
