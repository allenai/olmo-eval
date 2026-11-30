"""
WildBench Judge Panel: the WildBench tasks graded by gpt-5-mini, Gemini and Claude at once

Each ``wildbench_<task>_judge_panel`` task generates as its WildBench task does, then every
judge of the panel grades the same outputs:

- gpt-5-mini-2025-08-07 at low reasoning effort, the WildBench default judge, through OpenAI
  (``OPENAI_API_KEY``), asked for a JSON object as the default judge is;
- gemini-3.6-flash at low reasoning effort, through Google's OpenAI-compatible endpoint
  (``GEMINI_API_KEY``), asked for a JSON object unless the endpoint rejects that;
- claude-sonnet-5-5 through Anthropic's OpenAI-compatible endpoint (``ANTHROPIC_API_KEY``),
  which ignores the reasoning effort and thinks by default. That endpoint accepts only a
  strict JSON schema as a response format, so Claude is sent none; its replies follow the
  judge prompt's JSON layout and are read with the reference's key-matching fallback when
  they are not valid JSON.

Each judge is a copy of the task's scorer named ``<scorer>[<model>]``. It records its own
verdicts and reports every metric under that name, so the judges can be compared on the same
outputs; the primary metric is gpt-5-mini's. Gemini and Claude get the default judge's token
limit, which their thinking counts against, and no temperature: Claude's endpoint rejects a
temperature below 1 for current models, and Gemini's default is kept. The panel's judges are
fixed, so a panel task rejects ``-o judge_model`` and the other judge overrides, and
``OLMO_EVAL_JUDGE`` does not apply to it.

This module only adds tasks: deleting it, with its tests, leaves the WildBench tasks as they
are.

Example command to run:

olmo-eval run -m allenai/Olmo-3-7B-Instruct \
  -t wildbench_score_judge_panel -t wildbench_reward_judge_panel
"""

import os
from dataclasses import dataclass, replace
from typing import Any, cast

from olmo_eval.common.metrics import Metric
from olmo_eval.common.openai_credentials import OpenAICredentials, create_async_openai_client
from olmo_eval.common.scorers.llm_judge import ConfiguredJudgeFn, JudgeContent
from olmo_eval.common.scoring_time import measure_scoring
from olmo_eval.evals.tasks.common import Task, TaskConfig, register, register_variant
from olmo_eval.evals.tasks.wildbench import (
    JUDGE_RESPONSE_FORMAT,
    THINKING_SAMPLING,
    WILDBENCH_JUDGE,
    WildBenchReward,
    WildBenchScore,
    WildBenchScorer,
    WildBenchTask,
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
    max_tokens: int = WILDBENCH_JUDGE.max_tokens
    reasoning_effort: str | None = None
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
    optional = {
        "reasoning_effort": judge.reasoning_effort,
        "response_format": judge.response_format,
    }
    # The optional settings still sent, shared by concurrent calls
    sending = {name: value is not None for name, value in optional.items()}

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
            # Decide what was rejected from what this attempt sent, not from the shared
            # state a racing call may already have changed
            sent = [name for name, send in sending.items() if send]
            kwargs: dict[str, Any] = {
                "model": judge.model,
                "messages": messages,
                "max_tokens": judge.max_tokens,
                **{name: optional[name] for name in sent},
            }
            try:
                with measure_scoring("judge"):
                    response = await clients[0].chat.completions.create(**kwargs)
            except Exception as exc:
                rejected = [name for name in sent if name in str(exc).lower()]
                if not rejected:
                    raise
                for name in rejected:
                    sending[name] = False
                continue
            return response.choices[0].message.content or ""

    configured = cast(ConfiguredJudgeFn, call)
    configured.judge_config = {
        "model": judge.model,
        "base_url": judge.base_url,
        "max_tokens": judge.max_tokens,
        "reasoning_effort": judge.reasoning_effort,
        "response_format": judge.response_format,
    }
    return configured


def panel_scorers(scorer: WildBenchScorer) -> tuple[WildBenchScorer, ...]:
    """The task's scorer with the default judge, then a copy for each panel judge.

    Each is named ``<scorer>[<model>]``, so it records its verdicts apart from the others.
    """
    scorer_name = type(scorer).__name__
    return (
        replace(scorer, name=f"{scorer.name}[{WILDBENCH_JUDGE.model}]"),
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


class _WildBenchJudgePanel(WildBenchTask):
    """A WildBench task whose every metric each judge of the panel reports."""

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


def _register_panel(name: str, base: type[WildBenchTask]) -> None:
    """Register ``<name>_judge_panel``: ``base`` with each metric once per panel judge."""
    scorer = base.metrics[0].scorer()
    primary = base.primary_metric
    if not isinstance(scorer, WildBenchScorer) or not isinstance(primary, Metric):
        raise TypeError(f"{base.__name__} needs a WildBench scorer and a primary metric")
    judges = panel_scorers(scorer)
    panel_name = f"{name}_judge_panel"
    cls_name = f"{base.__name__}JudgePanel"
    cls = type(
        cls_name,
        (_WildBenchJudgePanel, base),
        {
            "__module__": __name__,
            "__qualname__": cls_name,
            "__doc__": f"{base.__doc__} Graded by the judge panel.",
            "metrics": tuple(
                replace(metric, scorer=judge) for judge in judges for metric in base.metrics
            ),
            "primary_metric": replace(primary, scorer=judges[0]),
        },
    )
    register(panel_name)(cls)
    register_variant(panel_name, "thinking", sampling_params=THINKING_SAMPLING)


for _name, _base in (("wildbench_score", WildBenchScore), ("wildbench_reward", WildBenchReward)):
    _register_panel(_name, _base)
