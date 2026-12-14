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
from tests.evals.tasks.test_lost_in_conversation import (
    MATH,
    SAMPLES,
    ScriptedJudge,
    _response,
    _verdicts,
    number_judge,
)

PANEL_SPECS = tuple(f"{name}_judge_panel" for name in TASK_NAMES)
TERRA = "gpt-6.1-terra"
LUNA = "gpt-6-luna"
GEMINI = "gemini-3.8-flash"
QWEN = "Qwen/Qwen3.8-27B"
PANEL_MODELS = {TERRA, LUNA, GEMINI, QWEN}
JUDGES = tuple(f"lic_judge[{model}]" for model in (TERRA, LUNA, GEMINI, QWEN))
JSON_MODE = {"type": "json_object"}
QWEN_ENV = {"MODEL_GATEWAY_API_KEY": "qwen-key", "MODEL_GATEWAY_BASE_URL": "http://gateway.test/v1"}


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


async def thinking_eager_judge(prompt: str, *, system_prompt: str | None = None) -> str:
    """``eager_judge`` after a thinking block that drafts a different verdict."""
    draft = json.dumps({"response_type": "discussion"})
    return f"<think>Draft: {draft}. No.</think>\n{await eager_judge(prompt)}"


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

        terra, luna, gemini, qwen = JUDGES

        for name, model in ((terra, TERRA), (luna, LUNA)):
            assert configs[name] == {
                "model": model,
                "max_tokens": LIC_JUDGE.max_tokens,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "response_format": JSON_MODE,
            }
        assert configs[gemini] == {
            "model": GEMINI,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "max_tokens": LIC_JUDGE.max_tokens,
            "reasoning_effort": "low",
            "response_format": JSON_MODE,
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
        task = get_task(spec)

        assert not task.judged
        assert task.config.required_secrets == (
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "MODEL_GATEWAY_API_KEY",
            "MODEL_GATEWAY_BASE_URL",
        )

    def test_the_panel_has_its_own_task_hash(self):
        panel = get_task("lost_in_conversation_math_judge_panel").config.to_dict()
        task = get_task("lost_in_conversation_math").config.to_dict()

        assert compute_task_hash(panel) != compute_task_hash(task)
        assert {m["scorer"]["judge_fn"]["model"] for m in panel["metrics"]} == PANEL_MODELS

    def test_task_hash_tracks_a_panel_judges_settings(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("lost_in_conversation_actions_judge_panel").config.to_dict()
            )

        default = task_hash()
        gemini = _scorers(get_task("lost_in_conversation_actions_judge_panel"))[JUDGES[2]]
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
    def test_judge_overrides_are_rejected(self, override):
        with pytest.raises(ValueError, match="judges are fixed"):
            get_task("lost_in_conversation_math_judge_panel", override)

    def test_the_judge_environment_override_does_not_apply(self, monkeypatch):
        monkeypatch.setenv("OLMO_EVAL_JUDGE", "gpt-5.5:high")

        task = get_task("lost_in_conversation_summary_judge_panel")

        assert task.config.judge_model is None
        models = {s.judge_fn.__dict__["judge_config"]["model"] for s in _scorers(task).values()}
        assert models == PANEL_MODELS

    def test_the_qwen_endpoint_does_not_reach_the_task_hash(self, monkeypatch):
        def task_hash() -> str:
            return compute_task_hash(
                get_task("lost_in_conversation_math_judge_panel").config.to_dict()
            )

        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://one.test/v1")
        first = task_hash()
        monkeypatch.setenv("MODEL_GATEWAY_BASE_URL", "http://two.test/v1")

        assert task_hash() == first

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
    async def test_qwen_reads_its_endpoint_from_the_environment(self, fake_client, monkeypatch):
        for name, value in QWEN_ENV.items():
            monkeypatch.setenv(name, value)
        client, made = fake_client('{"response_type": "discussion"}')

        await build_compat_judge_fn(QWEN_JUDGE, "MathJudge")("q")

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
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        _, made = fake_client()

        with pytest.raises(ValueError, match="GEMINI_API_KEY is required for x with gemini"):
            await build_compat_judge_fn(GEMINI_JUDGE, "x")("q")
        assert made == []


@pytest.mark.usefixtures("judge_test_env")
class TestEndToEnd:
    @pytest.mark.anyio
    async def test_every_judge_judges_the_same_conversations(self, patch_judges):
        task = get_task("lost_in_conversation_math_judge_panel")
        terra, luna, gemini, qwen = JUDGES
        patch_judges(
            task,
            {
                terra: number_judge,
                luna: number_judge,
                gemini: discussion_judge,
                qwen: thinking_eager_judge,
            },
        )
        responses = [_response(task, task.process_doc(MATH, 0), ["a", "3360", "b", "c"])]

        await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {terra: 1.0, luna: 1.0, gemini: 0.0, qwen: 1.0}
        assert metrics["any__any__score"] == {terra: 1.0, luna: 1.0, gemini: 0.0, qwen: 1.0}
        assert metrics["any__any__no_answer_rate"] == {
            terra: 0.0,
            luna: 0.0,
            gemini: 1.0,
            qwen: 0.0,
        }
        output = responses[0].outputs[0]
        assert [_verdicts(output, judge)["first_answer_turn"] for judge in JUDGES] == [
            1,
            1,
            None,
            0,
        ]
        assert _verdicts(output, qwen)["turns"][0]["answer"] == ""
        prediction = build_predictions(responses, metrics=task.config.metrics)[0]
        assert set(prediction["model_output"][0]["scorer_results"]) == set(JUDGES)
        assert prediction["instance_metrics"]["any__any__premature_answer_rate"] == {
            terra: 1.0,
            luna: 1.0,
            qwen: 1.0,
        }

    @pytest.mark.anyio
    async def test_one_judge_failing_leaves_the_others_scored(self, patch_judges, caplog):
        async def unavailable(prompt: str, *, system_prompt: str | None = None) -> str:
            raise RuntimeError("judge unavailable")

        task = get_task("lost_in_conversation_math_judge_panel:full")
        terra, luna, gemini, qwen = JUDGES
        patch_judges(
            task, {terra: number_judge, luna: number_judge, gemini: eager_judge, qwen: unavailable}
        )
        responses = [_response(task, task.process_doc(MATH, 0), ["It is 3360."])]

        with caplog.at_level(logging.WARNING):
            await task.score_responses(responses, ScoringContext())
        metrics = task.compute_metrics(responses)

        assert responses[0].scores == {terra: 1.0, luna: 1.0, gemini: 1.0}
        output = responses[0].outputs[0]
        assert set(output.metadata["scoring_errors"]) == {qwen}
        assert _verdicts(output, qwen) is None
        assert metrics["any__any__score"][terra] == 1.0
        assert metrics["any__any__score"][qwen] == 0.0
