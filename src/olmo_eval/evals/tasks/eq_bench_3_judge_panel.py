"""
EQ-Bench 3 Judge Panel: EQ-Bench 3 graded by gpt-5-mini, Gemini and Claude at once

``eq_bench_3_judge_panel`` runs the EQ-Bench 3 conversations as ``eq_bench_3`` does, then every
judge of the panel scores the same conversations on the rubric:

- gpt-5-mini-2025-08-07 at low reasoning effort, the EQ-Bench 3 default judge, through OpenAI
  (``OPENAI_API_KEY``);
- gemini-3.6-flash at low reasoning effort, through Google's OpenAI-compatible endpoint
  (``GEMINI_API_KEY``);
- claude-sonnet-5-5 through Anthropic's OpenAI-compatible endpoint (``ANTHROPIC_API_KEY``),
  which ignores the reasoning effort and thinks by default.

Each judge is a copy of the rubric scorer named ``eq_bench_3_judge[<model>]``. It records its
own criterion scores and reports every rubric score under that name, so the judges can be
compared on the same conversations; the primary metric is gpt-5-mini's. Gemini and Claude get
the default judge's 8000-token limit, which their thinking counts against, and no
temperature: Claude's endpoint rejects a temperature below 1 for current models, and Gemini's
default is kept. The panel's judges are fixed, so the task rejects ``-o judge_model`` and the
other judge overrides, and ``OLMO_EVAL_JUDGE`` does not apply to it.

This module only adds a task: deleting it, with its tests, leaves ``eq_bench_3`` as it is.

Example command to run:

olmo-eval run -m allenai/Olmo-3-7B-Instruct --harness multi_turn_chat -t eq_bench_3_judge_panel
"""

import os
from dataclasses import dataclass, replace
from typing import Any, cast

from olmo_eval.common.openai_credentials import OpenAICredentials, create_async_openai_client
from olmo_eval.common.scorers.llm_judge import ConfiguredJudgeFn, JudgeContent
from olmo_eval.common.scoring_time import measure_scoring
from olmo_eval.evals.tasks.common import Task, TaskConfig, register
from olmo_eval.evals.tasks.eq_bench_3 import (
    EQ_BENCH_3_JUDGE,
    EQBench3,
    EQBench3RubricScorer,
    rubric_score_metrics,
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
    max_tokens: int = EQ_BENCH_3_JUDGE.max_tokens
    reasoning_effort: str | None = None


GEMINI_JUDGE = CompatJudge(
    model="gemini-3.6-flash",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    key_env="GEMINI_API_KEY",
    reasoning_effort="low",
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
    before it is set. A reasoning effort the endpoint rejects is dropped and the call sent
    again. Retries, re-asks and the run's judge limiter come from ``Judge`` and
    ``call_judge``, as for every other judge. The ``judge_config`` attribute records the
    settings that change the judge's replies, so they reach the task hash.
    """
    clients: list[Any] = []
    send_reasoning_effort = [judge.reasoning_effort is not None]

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
            sent_effort = send_reasoning_effort[0]
            kwargs: dict[str, Any] = {
                "model": judge.model,
                "messages": messages,
                "max_tokens": judge.max_tokens,
            }
            if sent_effort:
                kwargs["reasoning_effort"] = judge.reasoning_effort
            try:
                with measure_scoring("judge"):
                    response = await clients[0].chat.completions.create(**kwargs)
            except Exception as exc:
                if sent_effort and "reasoning_effort" in str(exc).lower():
                    send_reasoning_effort[0] = False
                    continue
                raise
            return response.choices[0].message.content or ""

    configured = cast(ConfiguredJudgeFn, call)
    configured.judge_config = {
        "model": judge.model,
        "base_url": judge.base_url,
        "max_tokens": judge.max_tokens,
        "reasoning_effort": judge.reasoning_effort,
    }
    return configured


def panel_scorers(scorer: EQBench3RubricScorer) -> tuple[EQBench3RubricScorer, ...]:
    """The task's scorer with the default judge, then a copy for each panel judge.

    Each is named ``<scorer>[<model>]``, so it records its verdicts apart from the others.
    """
    scorer_name = type(scorer).__name__
    return (
        replace(scorer, name=f"{scorer.name}[{EQ_BENCH_3_JUDGE.model}]"),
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
# Task Definition
# =============================================================================

_PANEL = panel_scorers(EQBench3RubricScorer())
_PANEL_METRICS = tuple(metric for judge in _PANEL for metric in rubric_score_metrics(judge))


@register("eq_bench_3_judge_panel")
class EQBench3JudgePanel(EQBench3):
    """EQ-Bench 3 scenarios, scored on the rubric by every judge of the panel."""

    judged = False
    required_secrets = PANEL_SECRETS
    metrics = _PANEL_METRICS
    primary_metric = _PANEL_METRICS[0]

    def __init__(self, config: TaskConfig) -> None:
        """Build the task with the panel's judges, rejecting judge overrides."""
        judge_fields = (
            config.judge_model,
            config.judge_reasoning_effort,
            config.judge_max_tokens,
            config.judge_temperature,
        )
        if any(value is not None for value in judge_fields):
            raise ValueError(
                f"{config.name}'s judges are fixed; drop the judge overrides, or run "
                "eq_bench_3 to change its judge."
            )
        Task.__init__(self, config)
