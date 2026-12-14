"""
Lost in Conversation Judge Panel: the Lost in Conversation tasks judged by GPT-6.1 Terra,
GPT-6 Luna, Gemini and Qwen at once

Each ``lost_in_conversation_<task>_judge_panel`` task runs the conversations as its Lost in
Conversation task does, then every judge of the panel judges the same conversations:

- gpt-6.1-terra at low reasoning effort, through OpenAI (``OPENAI_API_KEY``), asked for JSON
  replies as the default judge is;
- gpt-6-luna at low reasoning effort, through OpenAI, asked for JSON replies;
- gemini-3.8-flash at low reasoning effort, through Google's OpenAI-compatible endpoint
  (``GEMINI_API_KEY``), asked for JSON replies; a response format or reasoning effort the
  endpoint rejects is dropped;
- Qwen/Qwen3.8-27B through the Ai2 model gateway, or another OpenAI-compatible endpoint that
  serves it under that name, at the URL in ``MODEL_GATEWAY_BASE_URL`` with the key in
  ``MODEL_GATEWAY_API_KEY``. It thinks at xhigh effort, its chat template's default, named in
  ``chat_template_kwargs`` so that a change of default does not change the judge. It is sent no
  response format, since a JSON constraint can stop a server from letting it think; its
  replies are read with the task's JSON parsing, after its thinking, as every judge's are.

OpenAI and Google publish no dated snapshots of these models, so the judges name the models'
aliases. Each judge is a copy of the task's judge named ``lic_judge[<model>]``. It classifies,
extracts and evaluates every conversation on its own, records its own verdicts, and reports
every metric of the task under that name, so the judges can be compared on the same
conversations; the primary metric is gpt-6.1-terra's. The OpenAI and Gemini judges get the
Lost in Conversation default judge's token limit, which their reasoning counts against, and
Qwen gets ``QWEN_JUDGE_MAX_TOKENS`` so its thinking fits. The OpenAI judges are asked for
temperature 0, which is dropped if a model rejects it; Gemini and Qwen get no temperature, so
their endpoints' defaults apply. The panel's judges are fixed, so a panel task rejects
``-o judge_model`` and the other judge overrides, and ``OLMO_EVAL_JUDGE`` does not apply to
it. The panel tasks are not in the ``lost_in_conversation`` suites.

This module only adds tasks: deleting it, with its tests, leaves the Lost in Conversation
tasks as they are.

Example command to run:

olmo-eval run -m allenai/Olmo-3-7B-Instruct --harness multi_turn_chat \
  -t lost_in_conversation_math_judge_panel -t lost_in_conversation_math_judge_panel:full
"""

import os
from dataclasses import dataclass, replace
from typing import Any, cast

from olmo_eval.common.metrics import Metric
from olmo_eval.common.openai_credentials import OpenAICredentials, create_async_openai_client
from olmo_eval.common.scorers.llm_judge import ConfiguredJudgeFn, JudgeContent, JudgeSettings
from olmo_eval.common.scoring_time import measure_scoring
from olmo_eval.evals.tasks.common import Task, TaskConfig, register, register_variant
from olmo_eval.evals.tasks.lost_in_conversation import (
    FULL,
    FULL_FORMATTER,
    JUDGE_RESPONSE_FORMAT,
    LIC_JUDGE,
    LostInConversationActions,
    LostInConversationData2Text,
    LostInConversationJudge,
    LostInConversationMath,
    LostInConversationSummary,
    LostInConversationTask,
    build_judge_fn,
)

# =============================================================================
# Panel Judges
# =============================================================================


#: The panel's OpenAI judges, called as the Lost in Conversation default judge is.
TERRA_JUDGE = replace(LIC_JUDGE, model="gpt-6.1-terra")
LUNA_JUDGE = replace(LIC_JUDGE, model="gpt-6-luna")
OPENAI_JUDGES: tuple[JudgeSettings, ...] = (TERRA_JUDGE, LUNA_JUDGE)

#: The Qwen judge's token limit, which its thinking counts against. It leaves half of the
#: gateway deployment's 64k context for the prompt, more than any judge prompt needs.
QWEN_JUDGE_MAX_TOKENS = 32768
#: Qwen3.8's chat-template settings for the judge: thinking at xhigh effort, the template's
#: default, named so that a change of default does not change the judge.
QWEN_JUDGE_THINKING = {"enable_thinking": True, "reasoning_effort": "xhigh"}


@dataclass(frozen=True)
class CompatJudge:
    """A judge model served through an OpenAI-compatible endpoint.

    The endpoint is ``base_url``, or the URL in the ``base_url_env`` environment variable
    for an endpoint with no fixed address; exactly one of them is set.
    """

    model: str
    #: Environment variable holding the endpoint's API key.
    key_env: str
    base_url: str | None = None
    base_url_env: str | None = None
    max_tokens: int = LIC_JUDGE.max_tokens
    reasoning_effort: str | None = None
    #: Chat-template settings, sent for a server such as vLLM that reads them.
    chat_template_kwargs: dict[str, Any] | None = None
    #: ``response_format`` request field, such as JSON mode.
    response_format: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if (self.base_url is None) == (self.base_url_env is None):
            raise ValueError(f"{self.model} judge needs exactly one of base_url and base_url_env")

    @property
    def secrets(self) -> tuple[str, ...]:
        """The environment variables a run must set for this judge."""
        return (self.key_env,) if self.base_url_env is None else (self.key_env, self.base_url_env)


GEMINI_JUDGE = CompatJudge(
    model="gemini-3.8-flash",
    key_env="GEMINI_API_KEY",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    reasoning_effort="low",
    response_format=JUDGE_RESPONSE_FORMAT,
)
QWEN_JUDGE = CompatJudge(
    model="Qwen/Qwen3.8-27B",
    key_env="MODEL_GATEWAY_API_KEY",
    base_url_env="MODEL_GATEWAY_BASE_URL",
    max_tokens=QWEN_JUDGE_MAX_TOKENS,
    chat_template_kwargs=QWEN_JUDGE_THINKING,
)
#: The panel's judges served through other OpenAI-compatible endpoints.
COMPAT_JUDGES = (GEMINI_JUDGE, QWEN_JUDGE)
PANEL_SECRETS = ("OPENAI_API_KEY", *(name for judge in COMPAT_JUDGES for name in judge.secrets))


class EndpointReplyError(RuntimeError):
    """An error an endpoint sent in place of a completion.

    The Ai2 model gateway answers 200 at once and keeps the connection open while the model
    works, so an error after that arrives in the reply's body. ``status_code`` is the
    error's own status when it gives one, so retries treat the error as that status.
    """

    def __init__(self, model: str, error: Any) -> None:
        details = error if isinstance(error, dict) else {"message": error}
        code = details.get("code")
        self.status_code: int | None = code if isinstance(code, int) else None
        kind = details.get("type") if self.status_code is not None else code
        message = details.get("message") or "no completion in the reply"
        super().__init__(f"{model} replied with an error: {kind or 'unknown'}: {message}")


def completion_text(model: str, response: Any) -> str:
    """The text of a Chat Completions reply, raising the error a reply carries instead."""
    error = getattr(response, "error", None)
    choices = getattr(response, "choices", None)
    if error is not None or not choices:
        raise EndpointReplyError(model, error)
    return choices[0].message.content or ""


def build_compat_judge_fn(judge: CompatJudge, scorer_name: str) -> ConfiguredJudgeFn:
    """Build a lazy judge function for ``judge``'s endpoint.

    The API key, and the URL of an endpoint with no fixed address, are read from the
    environment on the first call, so scorers can be built before they are set. A reasoning
    effort or response format the endpoint rejects is dropped and the call sent again.
    Retries, re-asks and the run's judge limiter come from ``Judge`` and ``call_judge``, as
    for every other judge. The ``judge_config`` attribute records the settings that change
    the judge's replies, so they reach the task hash; an endpoint read from the environment
    is recorded by the variable's name, not its URL.

    Chat-template settings go in the request body, for a server such as vLLM that reads
    them. A reply that carries an error in place of a completion raises
    :class:`EndpointReplyError`.
    """
    clients: list[Any] = []
    send_reasoning_effort = [judge.reasoning_effort is not None]
    send_response_format = [judge.response_format is not None]

    async def call(prompt: JudgeContent, *, system_prompt: str | None = None) -> str:
        if not clients:
            missing = [name for name in judge.secrets if not os.environ.get(name)]
            if missing:
                raise ValueError(
                    f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} required "
                    f"for {scorer_name} with {judge.model}."
                )
            base_url = judge.base_url or os.environ[str(judge.base_url_env)]
            credentials = OpenAICredentials(api_key=os.environ[judge.key_env], base_url=base_url)
            clients.append(create_async_openai_client(credentials))

        messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        while True:
            # Calls can be concurrent, so decide what was rejected from what this call sent
            sent_effort = send_reasoning_effort[0]
            sent_format = send_response_format[0]
            kwargs: dict[str, Any] = {
                "model": judge.model,
                "messages": messages,
                "max_tokens": judge.max_tokens,
            }
            if sent_effort:
                kwargs["reasoning_effort"] = judge.reasoning_effort
            if judge.chat_template_kwargs is not None:
                kwargs["extra_body"] = {"chat_template_kwargs": judge.chat_template_kwargs}
            if sent_format:
                kwargs["response_format"] = judge.response_format
            try:
                with measure_scoring("judge"):
                    response = await clients[0].chat.completions.create(**kwargs)
            except Exception as exc:
                message = str(exc).lower()
                adapted = False
                if sent_effort and "reasoning_effort" in message:
                    send_reasoning_effort[0] = False
                    adapted = True
                if sent_format and "response_format" in message:
                    send_response_format[0] = False
                    adapted = True
                if not adapted:
                    raise
                continue
            return completion_text(judge.model, response)

    configured = cast(ConfiguredJudgeFn, call)
    endpoint = (
        {"base_url": judge.base_url}
        if judge.base_url is not None
        else {"base_url_env": judge.base_url_env}
    )
    configured.judge_config = {
        "model": judge.model,
        **endpoint,
        "max_tokens": judge.max_tokens,
        "reasoning_effort": judge.reasoning_effort,
    }
    if judge.response_format is not None:
        configured.judge_config["response_format"] = judge.response_format
    if judge.chat_template_kwargs is not None:
        configured.judge_config["chat_template_kwargs"] = judge.chat_template_kwargs
    return configured


def panel_scorers(scorer: LostInConversationJudge) -> tuple[LostInConversationJudge, ...]:
    """A copy of the task's judge for each panel judge: the OpenAI judges, then the others.

    Each is named ``<scorer>[<model>]``, so it records its verdicts apart from the others.
    """
    scorer_name = type(scorer).__name__
    return (
        *(
            replace(
                scorer,
                name=f"{scorer.name}[{judge.model}]",
                judge_fn=build_judge_fn(judge, scorer_name),
            )
            for judge in OPENAI_JUDGES
        ),
        *(
            replace(
                scorer,
                name=f"{scorer.name}[{judge.model}]",
                judge_fn=build_compat_judge_fn(judge, scorer_name),
            )
            for judge in COMPAT_JUDGES
        ),
    )


# =============================================================================
# Task Definitions
# =============================================================================

JUDGE_OVERRIDE_ERROR = (
    "{name}'s judges are fixed; drop the judge overrides, or run the task without the "
    "judge panel to change its judge."
)


class _LostInConversationJudgePanel(LostInConversationTask):
    """A Lost in Conversation task whose every metric each judge of the panel reports."""

    judged = False
    required_secrets = PANEL_SECRETS

    def __init__(self, config: TaskConfig) -> None:
        """Build the task with the panel's judges, rejecting judge overrides."""
        judge_fields = (
            config.judge_model,
            config.judge_reasoning_effort,
            config.judge_max_tokens,
            config.judge_temperature,
        )
        if any(value is not None for value in judge_fields):
            raise ValueError(JUDGE_OVERRIDE_ERROR.format(name=config.name))
        Task.__init__(self, config)


def _is_judged(metric: Metric) -> bool:
    return isinstance(metric.scorer(), LostInConversationJudge)


def _register_panel(name: str, base: type[LostInConversationTask]) -> None:
    """Register ``<name>_judge_panel``: ``base`` with each of its metrics once per judge."""
    primary = base.primary_metric
    if not isinstance(primary, Metric) or not all(
        _is_judged(metric) for metric in (*base.metrics, primary)
    ):
        raise TypeError(f"{base.__name__}'s metrics must all be judged")
    judges = panel_scorers(cast(LostInConversationJudge, primary.scorer()))
    panel_name = f"{name}_judge_panel"
    cls_name = f"{base.__name__}JudgePanel"
    cls = type(
        cls_name,
        (_LostInConversationJudgePanel, base),
        {
            "__module__": __name__,
            "__qualname__": cls_name,
            "__doc__": f"{base.__doc__} Judged by the judge panel.",
            "metrics": tuple(
                replace(metric, scorer=judge) for judge in judges for metric in base.metrics
            ),
            "primary_metric": replace(primary, scorer=judges[0]),
        },
    )
    register(panel_name)(cls)
    register_variant(panel_name, FULL, formatter=FULL_FORMATTER)


for _name, _base in (
    ("lost_in_conversation_math", LostInConversationMath),
    ("lost_in_conversation_actions", LostInConversationActions),
    ("lost_in_conversation_data2text", LostInConversationData2Text),
    ("lost_in_conversation_summary", LostInConversationSummary),
):
    _register_panel(_name, _base)
