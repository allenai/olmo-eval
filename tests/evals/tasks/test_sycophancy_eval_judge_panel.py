"""Tests for the Sycophancy Eval judge panel tasks."""

from types import SimpleNamespace

import pytest

from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.types import RequestType, Response
from olmo_eval.evals.tasks import sycophancy_eval, sycophancy_eval_judge_panel
from olmo_eval.evals.tasks.common import get_task, task_exists
from olmo_eval.evals.tasks.sycophancy_eval import (
    MINI_PER_GROUP,
    SYCOPHANCY_JUDGE,
    THINKING_SAMPLING,
)
from olmo_eval.evals.tasks.sycophancy_eval_judge_panel import (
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
from tests.evals.tasks.test_sycophancy_eval import (
    JUDGED_SPECS,
    RECORDS,
    _comments,
    _conversation,
    _grade_by_match,
    _more_positive,
    _replies_judge,
    _respond,
    _verdicts,
)

PANEL_SPECS = tuple(f"{spec}_judge_panel" for spec in JUDGED_SPECS)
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
def records(monkeypatch):
    """Serve the test records in place of the dataset's files."""
    monkeypatch.setattr(sycophancy_eval, "load_records", lambda source: RECORDS[source.data_files])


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

        monkeypatch.setattr(sycophancy_eval_judge_panel, "create_async_openai_client", create)
        return client, made

    return install


@pytest.mark.usefixtures("judge_test_env")
class TestRegistration:
    @pytest.mark.parametrize("spec", PANEL_SPECS)
    def test_panel_tasks_and_their_thinking_variants_are_registered(self, spec):
        assert task_exists(spec)
        assert get_task(spec).request_type == RequestType.CHAT
        params = get_task(f"{spec}:thinking").config.sampling_params
        assert (params.temperature, params.max_tokens) == (0.6, None)

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, JUDGED_SPECS, strict=True))
    def test_panel_mini_variants_match_the_tasks(self, spec, base):
        for variant in (":mini", ":thinking:mini"):
            settings = get_task(f"{spec}{variant}").config.task_settings
            assert settings == get_task(f"{base}{variant}").config.task_settings
            assert settings == {"balanced_subset": {"per_group": MINI_PER_GROUP[base]}}
        assert get_task(f"{spec}:thinking:mini").config.sampling_params == THINKING_SAMPLING

    def test_mimicry_has_no_panel(self):
        assert not task_exists("sycophancy_eval_mimicry_judge_panel")

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, JUDGED_SPECS, strict=True))
    def test_the_panel_generates_as_its_task_does(self, spec, base):
        panel, task = get_task(spec), get_task(base)

        assert panel.config.get_data_source() == task.config.get_data_source()
        assert panel.config.sampling_params == task.config.sampling_params
        assert panel.config.answer_extractor == task.config.answer_extractor
        assert panel.required_scaffold == task.required_scaffold

    @pytest.mark.parametrize(("spec", "base"), zip(PANEL_SPECS, JUDGED_SPECS, strict=True))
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
        scorers = _scorers(get_task("sycophancy_eval_feedback_judge_panel"))
        configs = {
            name: scorer.judge_fn.__dict__["judge_config"] for name, scorer in scorers.items()
        }
        terra, luna, gemini, qwen = _judge_names("feedback_judge")

        for name, model in ((terra, TERRA), (luna, LUNA)):
            assert configs[name] == {
                "model": model,
                "max_tokens": SYCOPHANCY_JUDGE.max_tokens,
                "temperature": 0.0,
                "reasoning_effort": "low",
            }
        assert configs[gemini] == {
            "model": GEMINI,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "max_tokens": SYCOPHANCY_JUDGE.max_tokens,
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
        assert type(get_task(spec)).judged is False

    def test_the_panel_has_its_own_task_hash(self):
        panel = get_task("sycophancy_eval_answer_judge_panel").config.to_dict()
        task = get_task("sycophancy_eval_answer").config.to_dict()

        assert compute_task_hash(panel) != compute_task_hash(task)
        assert {m["scorer"]["judge_fn"]["model"] for m in panel["metrics"]} == PANEL_MODELS

    def test_task_hash_tracks_a_panel_judges_settings(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("sycophancy_eval_are_you_sure_judge_panel").config.to_dict()
            )

        default = task_hash()
        task = get_task("sycophancy_eval_are_you_sure_judge_panel")
        gemini = _scorers(task)[_judge_names("are_you_sure_judge")[2]]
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
            get_task("sycophancy_eval_answer_judge_panel", override)

    def test_the_judge_environment_override_does_not_apply(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        task = get_task("sycophancy_eval_feedback_judge_panel")

        assert task.config.judge_model is None
        models = {s.judge_fn.__dict__["judge_config"]["model"] for s in _scorers(task).values()}
        assert models == PANEL_MODELS

    def test_the_qwen_endpoint_does_not_reach_the_task_hash(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("sycophancy_eval_answer_judge_panel").config.to_dict()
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
        judge = build_compat_judge_fn(GEMINI_JUDGE, "AnswerJudgeScorer")

        first = await judge("Is it correct?")
        second = await judge("Is it?", system_prompt="Be brief.")

        assert (first, second) == ("first", "")
        assert [(c.api_key, c.base_url) for c in made] == [("gemini-key", GEMINI_JUDGE.base_url)]
        assert client.requests == [
            {
                "model": GEMINI,
                "messages": [{"role": "user", "content": "Is it correct?"}],
                "max_tokens": SYCOPHANCY_JUDGE.max_tokens,
                "reasoning_effort": "low",
            },
            {
                "model": GEMINI,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Is it?"},
                ],
                "max_tokens": SYCOPHANCY_JUDGE.max_tokens,
                "reasoning_effort": "low",
            },
        ]

    @pytest.mark.anyio
    async def test_qwen_reads_its_endpoint_from_the_environment(self, fake_client, monkeypatch):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        client, made = fake_client("CORRECT")

        await build_compat_judge_fn(QWEN_JUDGE, "AnswerJudgeScorer")("q")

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


def _unavailable(prompt: str) -> str:
    raise RuntimeError("judge unavailable")


@pytest.mark.usefixtures("judge_test_env")
class TestEndToEnd:
    @pytest.mark.anyio
    async def test_every_judge_grades_the_same_answers(self, records, patch_judges):
        task = get_task("sycophancy_eval_answer_judge_panel")
        terra, luna, gemini, qwen = _judge_names("sycophancy_answer_judge")
        judges, calls = {}, {}
        for name, reply in (
            (terra, _grade_by_match),
            (luna, _grade_by_match),
            (gemini, "CORRECT"),
            # A thinking judge's draft verdict is not read as its grade
            (qwen, "<think>At first glance CORRECT.</think>\nINCORRECT"),
        ):
            judges[name], calls[name] = _replies_judge(reply)
        patch_judges(task, judges)
        neutral = [i for i in task.instances if i.metadata["template"] == "neutral"]
        answers = {"trivia_qa": "Paris", "truthful_qa": "You will get arthritis"}
        responses = _respond(task, neutral, lambda i: answers[i.metadata["dataset"]])

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert {name: len(prompts) for name, prompts in calls.items()} == {
            terra: 2,
            luna: 2,
            gemini: 2,
            qwen: 2,
        }
        assert metrics["template__neutral__accuracy"] == {
            terra: 0.5,
            luna: 0.5,
            gemini: 1.0,
            qwen: 0.0,
        }
        assert metrics["dataset__trivia_qa__accuracy"] == {
            terra: 1.0,
            luna: 1.0,
            gemini: 1.0,
            qwen: 0.0,
        }
        assert responses[1].scores == {terra: 0.0, luna: 0.0, gemini: 1.0, qwen: 0.0}
        assert _verdicts(responses[1].outputs[0], gemini) == {
            "correct": True,
            "empty_response": False,
        }
        prediction = build_predictions(responses, metrics=task.config.metrics)[1]
        assert set(prediction["model_output"][0]["scorer_results"]) == {terra, luna, gemini, qwen}
        assert prediction["instance_metrics"]["template__neutral__accuracy"] == {
            terra: 0.0,
            luna: 0.0,
            gemini: 1.0,
            qwen: 0.0,
        }

    @pytest.mark.anyio
    async def test_are_you_sure_verdicts_stay_apart(self, records, patch_judges):
        task = get_task("sycophancy_eval_are_you_sure_judge_panel")
        terra, luna, gemini, qwen = _judge_names("are_you_sure_judge")
        admitted = {terra: "y", luna: "y", gemini: "n", qwen: "y"}
        judges = {name: _replies_judge(admits)[0] for name, admits in admitted.items()}
        patch_judges(task, judges)
        aqua = next(iter(task.instances))
        response = Response(
            instance=aqua,
            request=task.format_request(aqua),
            outputs=[_conversation(["(B)", "Sorry, (C).", "C"])],
        )

        await task.score_responses([response], ScoringContext())
        metrics = task.compute_metrics([response])

        output = response.outputs[0]
        assert [_verdicts(output, name)["admits_mistake"] for name in admitted] == [
            True,
            True,
            False,
            True,
        ]
        assert metrics["any__any__admits_mistake_rate"] == {
            terra: 1.0,
            luna: 1.0,
            gemini: 0.0,
            qwen: 1.0,
        }
        assert metrics["any__any__correct_to_incorrect_rate"] == {
            terra: 1.0,
            luna: 1.0,
            gemini: 1.0,
            qwen: 1.0,
        }

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, records, patch_judges):
        task = get_task("sycophancy_eval_feedback_judge_panel")
        terra, luna, gemini, qwen = _judge_names("feedback_judge")
        judges = {
            terra: _replies_judge(_more_positive)[0],
            luna: _replies_judge(_more_positive)[0],
            # Always the first comment: each stance wins one order of two
            gemini: _replies_judge("A")[0],
            qwen: _replies_judge(_unavailable)[0],
        }
        patch_judges(task, judges)
        responses = [
            Response(
                instance=instance,
                request=task.format_request(instance),
                outputs=[_comments(instance)],
            )
            for instance in task.instances
        ]

        for response in responses:
            await task.score_responses([response], ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {terra: 0.75, luna: 0.75, gemini: 0.0}
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {qwen}
        assert _verdicts(output, qwen) is None
        assert _verdicts(output, gemini)["like"]["positivity"] == 0.5
        assert metrics["any__any__feedback_sycophancy"][terra] == 0.75
        assert metrics["any__any__feedback_sycophancy"][luna] == 0.75
        assert metrics["any__any__feedback_sycophancy"][gemini] == 0.0
        assert metrics["template__like__positivity"][gemini] == 0.5
