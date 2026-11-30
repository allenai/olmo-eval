"""
Lost in Conversation Judge Panel: the Lost in Conversation tasks judged by gpt-5-mini, Gemini
and Claude at once

Each ``lost_in_conversation_<task>_judge_panel`` task runs the conversations as its Lost in
Conversation task does, then every judge of the panel judges the same conversations:

- gpt-5-mini-2025-08-07 at low reasoning effort, the Lost in Conversation default judge,
  through OpenAI (``OPENAI_API_KEY``);
- gemini-3.6-flash at low reasoning effort, through Google's OpenAI-compatible endpoint
  (``GEMINI_API_KEY``). It is asked for JSON replies, as the default judge is; a response
  format or reasoning effort the endpoint rejects is dropped;
- claude-sonnet-5-5 through Anthropic's OpenAI-compatible endpoint (``ANTHROPIC_API_KEY``),
  which ignores the reasoning effort and thinks by default. It is sent no response format,
  since that endpoint accepts only a strict JSON schema; its replies are read with the
  task's JSON parsing, as every judge's are.

Each judge is a copy of the task's judge named ``lic_judge[<model>]``. It classifies, extracts
and evaluates every conversation on its own, records its own verdicts, and reports every
metric of the task under that name, so the judges can be compared on the same
conversations; the primary metric is gpt-5-mini's. Gemini and Claude get the default
judge's token limit, which their thinking counts against, and no temperature: Claude's
endpoint rejects a temperature below 1 for current models, and Gemini's default is kept.
The panel's judges are fixed, so a panel task rejects ``-o judge_model`` and the other judge
overrides, and ``OLMO_EVAL_JUDGE`` does not apply to it. The panel tasks are not in the
``lost_in_conversation`` suites.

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
from olmo_eval.common.scorers.llm_judge import ConfiguredJudgeFn, JudgeContent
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
)

# =============================================================================
# Panel Judges
# =============================================================================


@dataclass(frozen=True)
class CompatJudge:
    """A judge model served through a vendor's OpenAI-compatible endpoint."""

    model: str
    base_url: str
    #: Environment variable holding the endpoint's API key.
    key_env: str
    max_tokens: int = LIC_JUDGE.max_tokens
    reasoning_effort: str | None = None
    #: ``response_format`` request field, such as JSON mode.
    response_format: dict[str, Any] | None = None


GEMINI_JUDGE = CompatJudge(
    model="gemini-3.6-flash",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    key_env="GEMINI_API_KEY",
    reasoning_effort="low",
    response_format=JUDGE_RESPONSE_FORMAT,
)
CLAUDE_JUDGE = CompatJudge(
    model="claude-sonnet-5-5",
    base_url="https://api.anthropic.com/v1/",
    key_env="ANTHROPIC_API_KEY",
)
#: The judges beside the task's default judge.
PANEL_JUDGES = (GEMINI_JUDGE, CLAUDE_JUDGE)
PANEL_SECRETS = ("OPENAI_API_KEY", *(judge.key_env for judge in PANEL_JUDGES))


def build_compat_judge_fn(judge: CompatJudge, scorer_name: str) -> ConfiguredJudgeFn:
    """Build a lazy judge function for ``judge``'s endpoint.

    The API key is read from ``judge.key_env`` on the first call, so scorers can be built
    before it is set. A reasoning effort or response format the endpoint rejects is dropped
    and the call sent again. Retries, re-asks and the run's judge limiter come from ``Judge``
    and ``call_judge``, as for every other judge. The ``judge_config`` attribute records the
    settings that change the judge's replies, so they reach the task hash.
    """
    clients: list[Any] = []
    send_reasoning_effort = [judge.reasoning_effort is not None]
    send_response_format = [judge.response_format is not None]

    async def call(prompt: JudgeContent, *, system_prompt: str | None = None) -> str:
        if not clients:
            api_key = os.environ.get(judge.key_env)
            if not api_key:
                raise ValueError(
                    f"{judge.key_env} is required for {scorer_name} with {judge.model}."
                )
            credentials = OpenAICredentials(api_key=api_key, base_url=judge.base_url)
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
            return response.choices[0].message.content or ""

    configured = cast(ConfiguredJudgeFn, call)
    configured.judge_config = {
        "model": judge.model,
        "base_url": judge.base_url,
        "max_tokens": judge.max_tokens,
        "reasoning_effort": judge.reasoning_effort,
    }
    if judge.response_format is not None:
        configured.judge_config["response_format"] = judge.response_format
    return configured


def panel_scorers(scorer: LostInConversationJudge) -> tuple[LostInConversationJudge, ...]:
    """The task's judge with the default judge, then a copy for each panel judge.

    Each is named ``<scorer>[<model>]``, so it records its verdicts apart from the others.
    """
    scorer_name = type(scorer).__name__
    return (
        replace(scorer, name=f"{scorer.name}[{LIC_JUDGE.model}]"),
        *(
            replace(
                scorer,
                name=f"{scorer.name}[{judge.model}]",
                judge_fn=build_compat_judge_fn(judge, scorer_name),
            )
            for judge in PANEL_JUDGES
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
