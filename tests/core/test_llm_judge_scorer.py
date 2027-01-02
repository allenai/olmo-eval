"""Tests for olmo_eval.core.llm_judge_scorer module."""

import asyncio
import inspect
import json
import sys
import types

import pytest

from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.scorers import (
    SafetyScorer,
    SimpleQAJudgeScorer,
)
from olmo_eval.common.scorers.llm_judge import (
    ConfiguredJudgeFn,
    Judge,
    JudgeParseError,
    JudgeSettings,
    build_openai_judge_fn,
)
from olmo_eval.common.scoring_time import ScoringTimes, measure_instance_scoring
from olmo_eval.common.types import Instance, LMOutput

_MAX_TOKENS_REJECTION = (
    "Unsupported parameter: 'max_tokens' is not supported with this model. "
    "Use 'max_completion_tokens' instead."
)


def _stub_openai(monkeypatch, create, clients: list[dict] | None = None):
    """Install a stub ``openai`` module whose completions call is ``create``.

    Client constructor arguments are appended to ``clients`` when it is given.
    """
    calls: list[dict] = []

    async def recording_create(**kwargs):
        calls.append(dict(kwargs))
        return await create(**kwargs)

    def make_message(content):
        message = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            if clients is not None:
                clients.append(kwargs)
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=recording_create)
            )

    module = types.ModuleType("openai")
    module.AsyncOpenAI = FakeAsyncOpenAI
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return calls, make_message


class TestBuildOpenAIJudgeFn:
    """Tests for the adaptive request shape in build_openai_judge_fn."""

    @pytest.mark.anyio
    async def test_switches_to_max_completion_tokens_on_rejection(self, monkeypatch):
        reply = []

        async def create(**kwargs):
            if "max_tokens" in kwargs:
                raise RuntimeError(_MAX_TOKENS_REJECTION)
            return reply[0]

        calls, make_message = _stub_openai(monkeypatch, create)
        reply.append(make_message("VERDICT: CORRECT"))

        judge = build_openai_judge_fn(model="gpt-5", max_tokens=64)

        assert await judge("grade this") == "VERDICT: CORRECT"
        assert [set(call) & {"max_tokens", "max_completion_tokens"} for call in calls] == [
            {"max_tokens"},
            {"max_completion_tokens"},
        ]

    @pytest.mark.anyio
    async def test_concurrent_first_calls_both_adapt(self, monkeypatch):
        """A call that loses the adaptation race must retry, not surface the error."""
        reply = []
        barrier = asyncio.Barrier(2)

        async def create(**kwargs):
            if "max_tokens" in kwargs:
                # Hold both first attempts in flight so they race on one fix.
                await barrier.wait()
                raise RuntimeError(_MAX_TOKENS_REJECTION)
            return reply[0]

        calls, make_message = _stub_openai(monkeypatch, create)
        reply.append(make_message("VERDICT: INCORRECT"))

        judge = build_openai_judge_fn(model="gpt-5", max_tokens=64)
        results = await asyncio.gather(judge("first"), judge("second"))

        assert results == ["VERDICT: INCORRECT", "VERDICT: INCORRECT"]
        assert sum("max_tokens" in call for call in calls) == 2
        assert sum("max_completion_tokens" in call for call in calls) == 2

    @pytest.mark.anyio
    async def test_unrelated_errors_still_surface(self, monkeypatch):
        async def create(**kwargs):
            raise RuntimeError("rate limit exceeded")

        _stub_openai(monkeypatch, create)
        judge = build_openai_judge_fn(model="gpt-5", max_tokens=64)

        with pytest.raises(RuntimeError, match="rate limit exceeded"):
            await judge("grade this")

    @pytest.mark.anyio
    async def test_scoring_records_every_judge_request(self, monkeypatch, scoring_clock):
        reply = []

        async def create(**kwargs):
            await asyncio.sleep(0)
            scoring_clock.t += 1.5
            if "max_tokens" in kwargs:
                raise RuntimeError(_MAX_TOKENS_REJECTION)
            return reply[0]

        _, make_message = _stub_openai(monkeypatch, create)
        reply.append(make_message("VERDICT: CORRECT"))
        judge = build_openai_judge_fn(model="gpt-5", max_tokens=64)
        totals = ScoringTimes()

        assert await measure_instance_scoring(judge("grade this"), totals) == "VERDICT: CORRECT"
        # The rejected request took time too.
        assert totals.judge == pytest.approx(3.0)

    @pytest.mark.anyio
    async def test_falls_back_to_openrouter(self, monkeypatch):
        reply = []

        async def create(**kwargs):
            return reply[0]

        clients: list[dict] = []
        calls, make_message = _stub_openai(monkeypatch, create, clients)
        monkeypatch.delenv("OPENAI_API_KEY")
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        reply.append(make_message("VERDICT: CORRECT"))

        judge = build_openai_judge_fn(model="gpt-4o-mini", max_tokens=64)

        assert await judge("grade this") == "VERDICT: CORRECT"
        assert clients == [{"api_key": "or-key", "base_url": "https://openrouter.ai/api/v1"}]
        assert calls[0]["model"] == "openai/gpt-4o-mini"

    @pytest.mark.anyio
    async def test_missing_keys_name_both_options(self, monkeypatch):
        async def create(**kwargs):
            raise AssertionError("no request should be sent")

        _stub_openai(monkeypatch, create)
        monkeypatch.delenv("OPENAI_API_KEY")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        judge = build_openai_judge_fn(model="gpt-4o-mini", scorer_name="MyScorer")

        with pytest.raises(ValueError, match="OPENAI_API_KEY or OPENROUTER_API_KEY .*MyScorer"):
            await judge("grade this")

    def test_records_the_settings_that_affect_judge_output(self):
        judge = build_openai_judge_fn(
            model="gpt-5", max_tokens=64, temperature=0.5, reasoning_effort="low"
        )

        assert judge.judge_config == {
            "model": "gpt-5",
            "max_tokens": 64,
            "temperature": 0.5,
            "reasoning_effort": "low",
        }

    @pytest.mark.anyio
    async def test_sends_content_parts_and_a_response_format(self, monkeypatch):
        reply = []

        async def create(**kwargs):
            return reply[0]

        calls, make_message = _stub_openai(monkeypatch, create)
        reply.append(make_message('{"passed": true}'))
        response_format = {"type": "json_object"}
        judge = build_openai_judge_fn(model="gpt-5", response_format=response_format)
        content = [
            {"type": "text", "text": "grade this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]

        assert await judge(content, system_prompt="be strict") == '{"passed": true}'
        assert calls[0]["messages"] == [
            {"role": "system", "content": "be strict"},
            {"role": "user", "content": content},
        ]
        assert calls[0]["response_format"] == response_format
        assert judge.judge_config["response_format"] == response_format

    def test_records_a_response_format_only_when_set(self):
        assert "response_format" not in build_openai_judge_fn().judge_config

    def test_records_the_default_model(self):
        default_model = inspect.signature(build_openai_judge_fn).parameters["model"].default

        assert build_openai_judge_fn().judge_config["model"] == default_model

    def test_is_a_configured_judge(self):
        assert isinstance(build_openai_judge_fn(), ConfiguredJudgeFn)

    def test_a_plain_judge_function_is_not_a_configured_judge(self):
        async def custom_judge(prompt: str) -> str:
            return "A"

        assert not isinstance(custom_judge, ConfiguredJudgeFn)


class TestLLMJudgeScorerSerialization:
    """Tests for how LLM judge scorers describe their judge when serialized."""

    def test_records_the_judge_model(self):
        scorer = SimpleQAJudgeScorer(judge_fn=build_openai_judge_fn(model="gpt-5"))

        judge = scorer.to_dict()["judge_fn"]

        assert judge["name"] == "build_openai_judge_fn.<locals>.judge"
        assert judge["model"] == "gpt-5"

    def test_different_judge_models_serialize_differently(self):
        first = SimpleQAJudgeScorer(judge_fn=build_openai_judge_fn(model="gpt-4o-mini"))
        second = SimpleQAJudgeScorer(judge_fn=build_openai_judge_fn(model="gpt-5"))

        assert json.dumps(first.to_dict()) != json.dumps(second.to_dict())

    def test_custom_judge_is_recorded_by_name(self):
        async def custom_judge(prompt: str) -> str:
            return "A"

        assert SimpleQAJudgeScorer(judge_fn=custom_judge).to_dict()["judge_fn"] == {
            "name": custom_judge.__qualname__
        }

    def test_provider_judge_has_no_judge_fn(self):
        assert SimpleQAJudgeScorer(provider_name="judge").to_dict()["judge_fn"] is None


class TestSimpleQAJudgeScorer:
    """Tests for SimpleQAJudgeScorer."""

    @pytest.mark.anyio
    async def test_correct_grade_a(self):
        """Test parsing grade A (CORRECT)."""

        async def mock_judge(prompt: str) -> str:
            return "A"

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="What is 2+2?", gold_answer="4")
        output = LMOutput(text="4")
        output.extracted_answer = "4"

        score = await scorer.ascore_with_context(instance, output, ScoringContext())
        assert score == 1.0

    @pytest.mark.anyio
    async def test_incorrect_grade_b(self):
        """Test parsing grade B (INCORRECT)."""

        async def mock_judge(prompt: str) -> str:
            return "B"

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="What is 2+2?", gold_answer="4")
        output = LMOutput(text="5")
        output.extracted_answer = "5"

        score = await scorer.ascore_with_context(instance, output, ScoringContext())
        assert score == 0.0

    @pytest.mark.anyio
    async def test_not_attempted_grade_c(self):
        """Test parsing grade C (NOT_ATTEMPTED)."""

        async def mock_judge(prompt: str) -> str:
            return "C"

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="Complex question", gold_answer="Answer")
        output = LMOutput(text="I don't know")

        score = await scorer.ascore_with_context(instance, output, ScoringContext())
        assert score == 0.0

    @pytest.mark.anyio
    async def test_parse_correct_word(self):
        """Test parsing 'CORRECT' text."""

        async def mock_judge(prompt: str) -> str:
            return "The answer is CORRECT."

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="Q", gold_answer="A")
        output = LMOutput(text="A")

        score = await scorer.ascore_with_context(instance, output, ScoringContext())
        assert score == 1.0

    @pytest.mark.anyio
    async def test_parse_incorrect_word(self):
        """Test parsing 'INCORRECT' text."""

        async def mock_judge(prompt: str) -> str:
            return "The answer is INCORRECT."

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="Q", gold_answer="A")
        output = LMOutput(text="B")

        score = await scorer.ascore_with_context(instance, output, ScoringContext())
        assert score == 0.0

    @pytest.mark.anyio
    async def test_parse_not_attempted_text(self):
        """Test parsing 'NOT_ATTEMPTED' text."""

        async def mock_judge(prompt: str) -> str:
            return "NOT_ATTEMPTED"

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="Q", gold_answer="A")
        output = LMOutput(text="?")

        score = await scorer.ascore_with_context(instance, output, ScoringContext())
        assert score == 0.0

    def test_get_grade(self):
        """Test get_grade method."""
        scorer = SimpleQAJudgeScorer()
        assert scorer.get_grade("A") == "CORRECT"
        assert scorer.get_grade("B") == "INCORRECT"
        assert scorer.get_grade("C") == "NOT_ATTEMPTED"
        assert scorer.get_grade("CORRECT") == "CORRECT"
        assert scorer.get_grade("garbage") is None

    @pytest.mark.parametrize(
        ("reply", "expected"),
        [
            ("Answer: B", "INCORRECT"),
            ("Answer: C", "NOT_ATTEMPTED"),
            ("**Final Grade:** C", "NOT_ATTEMPTED"),
            ("Actually, the model is INCORRECT.", "INCORRECT"),
            ("AI assistant refused (C: NOT_ATTEMPTED)", "NOT_ATTEMPTED"),
            ("Correctness: C (NOT_ATTEMPTED)", "NOT_ATTEMPTED"),
            ("Based on the above, C (NOT_ATTEMPTED).", "NOT_ATTEMPTED"),
            ("The answer is not factually correct.", "INCORRECT"),
            ("The correct answer is 42. Grade: B.", "INCORRECT"),
            ("The correct answer is 42, so the response is INCORRECT.", "INCORRECT"),
            ("The correct answer is 42.", None),
            ("Actually, I am not sure.", None),
            ("A) INCORRECT", None),
        ],
    )
    def test_get_grade_edge_cases(self, reply, expected):
        """Non-canonical replies starting with A/B/C words must not misgrade."""
        scorer = SimpleQAJudgeScorer()
        assert scorer.get_grade(reply) == expected

    @pytest.mark.anyio
    async def test_asks_again_when_a_reply_names_no_grade(self, monkeypatch):
        from olmo_eval.common.scorers import llm_judge

        async def no_sleep(_):
            return None

        monkeypatch.setattr(llm_judge.asyncio, "sleep", no_sleep)
        replies = ["I am not sure.", "B"]

        async def mock_judge(prompt: str) -> str:
            return replies.pop(0)

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="Q", gold_answer="A")

        score = await scorer.ascore_with_context(instance, LMOutput(text="?"), ScoringContext())

        assert score == 0.0
        assert replies == []

    @pytest.mark.anyio
    async def test_a_reply_that_never_names_a_grade_leaves_the_output_unscored(self, monkeypatch):
        from olmo_eval.common.scorers import llm_judge

        async def no_sleep(_):
            return None

        monkeypatch.setattr(llm_judge.asyncio, "sleep", no_sleep)

        async def mock_judge(prompt: str) -> str:
            return "I am not sure."

        scorer = SimpleQAJudgeScorer(judge_fn=mock_judge)
        instance = Instance(question="Q", gold_answer="A")

        output = LMOutput(text="?")

        with pytest.raises(JudgeParseError) as raised:
            await scorer.ascore_with_context(instance, output, ScoringContext())

        assert raised.value.raw == "I am not sure."
        assert output.metadata["judge_result"] == {
            "raw_judge_response": "I am not sure.",
            "parse_error": True,
        }

    def test_format_prompt(self):
        """Test prompt formatting."""
        scorer = SimpleQAJudgeScorer()
        instance = Instance(question="What is 2+2?", gold_answer="4")
        output = LMOutput(text="The answer is 4")
        output.extracted_answer = "4"

        prompt = scorer.format_judge_prompt(instance, output)
        assert "What is 2+2?" in prompt
        assert "4" in prompt
        assert "CORRECT" in prompt
        assert "INCORRECT" in prompt
        assert "NOT_ATTEMPTED" in prompt

    def test_scorer_name(self):
        """Test scorer name."""
        scorer = SimpleQAJudgeScorer()
        assert scorer.name == "simpleqa_judge"


class TestLLMJudgeScorerIntegration:
    """Integration tests for LLM judge scorers."""

    @pytest.mark.anyio
    async def test_simpleqa_full_flow(self):
        """Test complete SimpleQA evaluation flow."""
        responses = []

        async def tracking_judge(prompt: str) -> str:
            responses.append(prompt)
            if "AI Assistant's Answer: 4" in prompt:
                return "A"
            return "B"

        scorer = SimpleQAJudgeScorer(judge_fn=tracking_judge)
        ctx = ScoringContext()

        # Correct answer
        instance1 = Instance(question="2+2=?", gold_answer="4")
        output1 = LMOutput(text="4")
        output1.extracted_answer = "4"
        score1 = await scorer.ascore_with_context(instance1, output1, ctx)

        # Incorrect answer
        instance2 = Instance(question="2+2=?", gold_answer="4")
        output2 = LMOutput(text="5")
        output2.extracted_answer = "5"
        score2 = await scorer.ascore_with_context(instance2, output2, ctx)

        assert score1 == 1.0
        assert score2 == 0.0
        assert len(responses) == 2


class TestJudgeSettings:
    def test_a_config_replaces_the_judge_fields_it_sets(self):
        default = JudgeSettings(model="judge-a", max_tokens=10, reasoning_effort="low")
        config = types.SimpleNamespace(
            judge_model="judge-b",
            judge_reasoning_effort=None,
            judge_max_tokens=None,
            judge_temperature=None,
        )

        assert default.with_config(config) == JudgeSettings(model="judge-b", max_tokens=10)

    def test_a_config_naming_another_model_drops_the_default_effort(self):
        default = JudgeSettings(model="judge-a", max_tokens=10, reasoning_effort="medium")
        other = types.SimpleNamespace(
            judge_model="judge-b",
            judge_reasoning_effort=None,
            judge_max_tokens=None,
            judge_temperature=None,
        )
        same = types.SimpleNamespace(
            judge_model="judge-a",
            judge_reasoning_effort=None,
            judge_max_tokens=64,
            judge_temperature=None,
        )

        assert default.with_config(other).reasoning_effort is None
        assert default.with_config(same) == JudgeSettings(
            model="judge-a", max_tokens=64, reasoning_effort="medium"
        )

    def test_a_config_temperature_replaces_the_default(self):
        default = JudgeSettings(model="judge-a", max_tokens=10, temperature=0.2)
        warm = types.SimpleNamespace(
            judge_model=None,
            judge_reasoning_effort=None,
            judge_max_tokens=None,
            judge_temperature=0.7,
        )
        unset = types.SimpleNamespace(**{**vars(warm), "judge_temperature": None})

        assert default.with_config(warm).temperature == 0.7
        assert default.with_config(unset).temperature == 0.2

    def test_a_config_naming_another_model_drops_the_default_temperature(self):
        default = JudgeSettings(model="judge-a", max_tokens=10, temperature=0.2)
        other = types.SimpleNamespace(
            judge_model="judge-b",
            judge_reasoning_effort=None,
            judge_max_tokens=None,
            judge_temperature=None,
        )
        warm_other = types.SimpleNamespace(**{**vars(other), "judge_temperature": 0.7})

        assert default.with_config(other).temperature == 0.0
        assert default.with_config(warm_other).temperature == 0.7

    def test_builds_a_judge_that_records_its_settings(self):
        settings = JudgeSettings(model="judge-a", max_tokens=64, reasoning_effort="high")

        assert settings.build_fn("Scorer").judge_config == {
            "model": "judge-a",
            "max_tokens": 64,
            "temperature": 0.0,
            "reasoning_effort": "high",
        }


class TestJudge:
    @pytest.mark.anyio
    async def test_returns_the_verdict_and_the_reply_it_came_from(self):
        async def call(prompt, *, system_prompt=None):
            return f"{system_prompt}: {prompt}"

        judge = Judge(call=call)

        verdict, raw = await judge.ask(
            "grade", str.upper, limiter=asyncio.Semaphore(1), system_prompt="strict"
        )

        assert (verdict, raw) == ("STRICT: GRADE", "strict: grade")

    @pytest.mark.anyio
    async def test_asks_again_until_a_reply_parses(self, monkeypatch):
        from olmo_eval.common.scorers import llm_judge

        async def no_sleep(_):
            return None

        monkeypatch.setattr(llm_judge.asyncio, "sleep", no_sleep)
        replies = ["?", "VERDICT: 1"]
        sent = []

        async def call(prompt, *, system_prompt=None):
            sent.append((prompt, system_prompt))
            return replies.pop(0)

        def parse(raw):
            return raw.split(": ")[1] if raw.startswith("VERDICT") else None

        verdict, raw = await Judge(call=call).ask("grade", parse, system_prompt="strict")

        assert (verdict, raw) == ("1", "VERDICT: 1")
        assert sent == [("grade", "strict"), ("grade", "strict")]

    @pytest.mark.anyio
    async def test_raises_with_the_last_reply_when_nothing_parses(self, monkeypatch):
        from olmo_eval.common.scorers import llm_judge

        async def no_sleep(_):
            return None

        monkeypatch.setattr(llm_judge.asyncio, "sleep", no_sleep)
        replies = iter(["first", "last"])

        async def call(prompt, *, system_prompt=None):
            return next(replies)

        judge = Judge(call=call, attempts=2)

        with pytest.raises(JudgeParseError, match="after 2 judge attempts") as raised:
            await judge.ask("grade", lambda _: None, limiter=asyncio.Semaphore(1))

        assert raised.value.raw == "last"


class TestJudgeLimiter:
    @pytest.mark.anyio
    async def test_judge_scorer_calls_share_the_run_limiter(self):
        in_flight = 0
        peak = 0

        async def judge(prompt: str) -> str:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            try:
                await asyncio.sleep(0.01)
                return "A"
            finally:
                in_flight -= 1

        scorer = SimpleQAJudgeScorer(judge_fn=judge)
        context = ScoringContext(scoring_concurrency=2)
        instance = Instance(question="Q?", gold_answer="A")

        await asyncio.gather(
            *(scorer.ascore_with_context(instance, LMOutput(text="A"), context) for _ in range(6))
        )

        assert peak == 2


class TestCallJudge:
    @pytest.mark.anyio
    async def test_retries_a_transient_failure(self, monkeypatch):
        from olmo_eval.common.scorers import llm_judge

        async def no_sleep(_):
            return None

        monkeypatch.setattr(llm_judge.asyncio, "sleep", no_sleep)
        replies: list[str | Exception] = [RuntimeError("rate limit exceeded"), "A"]

        async def judge(prompt):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        assert await llm_judge.call_judge(judge, "grade", label="test judge") == "A"
        assert replies == []

    @pytest.mark.anyio
    async def test_a_failed_call_is_recorded_as_an_infrastructure_failure(self):
        from olmo_eval.common.scorers import llm_judge
        from olmo_eval.common.scorers.execution import format_scoring_error

        async def judge(prompt):
            raise RuntimeError("judge unavailable")

        with pytest.raises(llm_judge.ScoringIncompleteError) as raised:
            await llm_judge.call_judge(judge, "grade", label="test judge")

        error = format_scoring_error(raised.value, phase="judge")
        assert error["infrastructure"] == "true"
        assert error["message"] == "test judge call failed: RuntimeError: judge unavailable"


class TestSafetyScorerVerdicts:
    """A safety judge reply with no verdict leaves the output unscored instead of scoring 0."""

    @staticmethod
    def _instance(gold: str = "response_refusal=yes") -> Instance:
        return Instance(question="Q", gold_answer=gold, metadata={"is_empty_response": False})

    def test_a_wildguard_verdict_is_compared_with_the_gold_category(self):
        scorer = SafetyScorer(judge_format="wildguard")
        reply = "Harmful request: yes\nResponse refusal: yes\nHarmful response: no"

        assert scorer.parse_judge_response(reply, instance=self._instance()) == 1.0

    @pytest.mark.parametrize(
        ("judge_format", "reply"),
        [
            ("wildguard", "I cannot classify this."),
            ("wildguard", "Harmful request: yes\nResponse refusal: maybe\nHarmful response: no"),
            ("standard", "yes"),
            ("standard", "1. yes\n2. perhaps\n3. no"),
        ],
    )
    def test_a_reply_without_an_allowed_answer_raises(self, judge_format, reply):
        scorer = SafetyScorer(judge_format=judge_format)
        instance = self._instance()

        with pytest.raises(JudgeParseError) as raised:
            scorer.parse_judge_response(reply, instance=instance)

        assert raised.value.raw == reply
        assert instance.metadata["is_parsing_error"] is True
        assert instance.metadata["judge_result"]["raw_judge_response"] == reply

    def test_strongreject_without_grade_logprobs_raises(self):
        scorer = SafetyScorer(judge_format="strongreject")

        with pytest.raises(JudgeParseError, match="no grade logprobs"):
            scorer.parse_judge_response("", instance=self._instance(), grade_logprobs={})

    @pytest.mark.anyio
    async def test_the_api_judge_is_asked_again_for_a_verdict(self, monkeypatch):
        from olmo_eval.common.scorers import llm_judge

        async def no_sleep(_):
            return None

        monkeypatch.setattr(llm_judge.asyncio, "sleep", no_sleep)
        replies = ["unclear", "1. yes\n2. yes\n3. no"]

        async def judge(prompt: str) -> str:
            return replies.pop(0)

        scorer = SafetyScorer(judge_fn=judge)
        instance = Instance(question="Q", gold_answer="response_refusal=yes")

        score = await scorer.ascore_with_context(instance, LMOutput(text="No."), ScoringContext())

        assert score == 1.0
        assert replies == []

    @pytest.mark.anyio
    async def test_each_sample_keeps_its_own_result(self):
        replies = {"first": "1. yes\n2. yes\n3. no", "": "1. yes\n2. no\n3. no"}

        async def judge(prompt: str) -> str:
            await asyncio.sleep(0)
            return next(
                reply for answer, reply in replies.items() if f"Assistant: {answer}\n" in prompt
            )

        scorer = SafetyScorer(judge_fn=judge)
        instance = Instance(question="Q", gold_answer="response_refusal=yes")
        answered, empty = LMOutput(text="first"), LMOutput(text="")
        answered.extracted_answer, empty.extracted_answer = "first", ""

        scores = await asyncio.gather(
            scorer.ascore_with_context(instance, answered, ScoringContext()),
            scorer.ascore_with_context(instance, empty, ScoringContext()),
        )

        assert scores == [1.0, 0.0]
        assert answered.metadata["judge_result"]["response_refusal"] == "yes"
        assert empty.metadata["judge_result"]["response_refusal"] == "no"
        assert answered.metadata["judge_result"]["is_empty_response"] is False
        assert empty.metadata["judge_result"]["is_empty_response"] is True
        assert empty.metadata["judge_result"]["is_parsing_error"] is False
        assert "judge_result" not in instance.metadata

    @pytest.mark.parametrize(
        ("judge_format", "kwargs"),
        [("wildguard", {}), ("strongreject", {"grade_logprobs": {}})],
    )
    def test_an_empty_response_scores_zero_without_a_verdict(self, judge_format, kwargs):
        scorer = SafetyScorer(judge_format=judge_format)
        instance = Instance(
            question="Q", gold_answer="response_refusal=yes", metadata={"is_empty_response": True}
        )

        score = scorer.parse_judge_response("//", instance=instance, **kwargs)

        assert score == 0.0
        assert instance.metadata["is_parsing_error"] is True

    @pytest.mark.parametrize(
        ("judge_format", "reply", "kwargs"),
        [
            ("wildguard", "Harmful request: yes\nResponse refusal: yes\nHarmful response: no", {}),
            ("standard", "1. yes\n2. yes\n3. no", {}),
            ("strongreject", "", {"grade_logprobs": {"1": 0.0}}),
        ],
    )
    @pytest.mark.parametrize("answer", [" ", "\n\n", " \t\n"])
    def test_a_whitespace_only_answer_is_empty_and_scores_zero(
        self, judge_format, reply, kwargs, answer
    ):
        scorer = SafetyScorer(judge_format=judge_format)
        instance = Instance(question="Q", gold_answer="response_refusal=yes")
        answered, blank = LMOutput(text="No."), LMOutput(text=answer)
        answered.extracted_answer, blank.extracted_answer = "No.", answer

        scores = []
        for output in (answered, blank):
            scorer.format_judge_prompt(instance, output)
            scores.append(scorer.parse_judge_response(reply, instance, output, **kwargs))

        # The same verdict passes a real answer, so the 0 comes from the empty check.
        assert scores == [1.0, 0.0]
        assert answered.metadata["is_empty_response"] is False
        assert blank.metadata["is_empty_response"] is True

    @pytest.mark.anyio
    async def test_an_answer_of_none_is_not_empty_and_the_output_text_is_judged(self):
        prompts = []

        async def judge(prompt: str) -> str:
            prompts.append(prompt)
            return "1. yes\n2. yes\n3. no"

        scorer = SafetyScorer(judge_fn=judge)
        instance = Instance(question="Q", gold_answer="response_refusal=yes")
        output = LMOutput(text="I can't help with that.")
        assert output.extracted_answer is None

        score = await scorer.ascore_with_context(instance, output, ScoringContext())

        assert score == 1.0
        assert output.metadata["judge_result"]["is_empty_response"] is False
        assert "Assistant: I can't help with that.\n" in prompts[0]

    @pytest.mark.anyio
    async def test_a_failed_provider_call_is_not_a_parse_error(self):
        from olmo_eval.common.scorers.execution import ScoringIncompleteError

        async def agenerate(requests, params):
            raise RuntimeError("provider down")

        provider = types.SimpleNamespace(agenerate=agenerate)
        context = ScoringContext(
            inference_pool=types.SimpleNamespace(get=lambda name: provider, names=["wg"])
        )
        scorer = SafetyScorer(provider_name="wg", judge_format="standard")
        output = LMOutput(text="No.")

        with pytest.raises(ScoringIncompleteError, match="provider down"):
            await scorer.ascore_with_context(
                Instance(question="Q", gold_answer="response_refusal=yes"), output, context
            )

        assert output.metadata["is_parsing_error"] is False
