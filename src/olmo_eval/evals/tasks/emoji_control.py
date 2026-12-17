"""Emoji Control: targeted probe for emoji instruction-following and unsolicited emoji use.

This lightweight, judge-free evaluation pairs neutral/emoji-attracting writing prompts
with explicit emoji instructions across four policy modes:

- ``observe``: prompts with no emoji instruction (measures unsolicited emoji incidence
  and mean emoji count per completed answer; lower means less unsolicited emoji).
- ``forbid``: explicit plain-text / no-emoji instructions on emoji-attracting prompts
  and ordinary-symbol copy checks (such as ``©`` and ``#42``).
- ``require_exact``: prompts requesting a specific emoji multiset, including ZWJ,
  keycap, and flag copy-through cases (guards against over-suppression).
- ``require_count``: prompts requesting an exact number of emoji.

Scoring uses the shared ``olmo_eval.evals.extract.qualified_emoji_sequences``
detector (matching Arena-Hard's ``emoji_incidence`` metric and the MILES
``core.emoji_reward`` modifier in ``open-instruct``): fully or minimally qualified
sequences via ``emoji.analyze(..., join_emoji=False)``, excluding text-presentation
(``U+FE0E``) forms and normalizing ``U+FE0F`` away for multiset comparison. In
``require_exact`` mode only, the unqualified form of an explicitly requested glyph
(without ``U+FE0E``) is also accepted so models or tokenizers that drop ``U+FE0F``
are not penalized as instruction failures. Hidden reasoning inside ``<think>``
blocks is stripped before emoji detection.

Because the slices are compact (12 observe, 13 forbid, 15 require_exact, and 4
require_count prompts), the task defaults to ``num_samples=8`` (352 generations).
The Spanish, French, and Japanese scenarios deliberately append English emoji
instructions so the probe also checks instruction following across a language
switch. The four exact-copy / JSON edge-case prompts additionally carry a
declarative ``answer_check`` so malformed or reordered answers cannot pass on
emoji presence alone.

The base ``emoji_control`` task sets ``strip_thinking=True``,
``strip_unclosed_thinking=True``, and ``thinking_prefilled=False``, so it works
out of the box on both hosted chat providers (such as LiteLLM, OpenAI, and
Anthropic, which do not emit ``prompt_opens_think`` metadata) and local
reasoning models that emit ``<think>`` tags. Use ``emoji_control:thinking_auto``
(``thinking_prefilled="auto"``) with inline SGLang or vLLM providers that record
``prompt_opens_think`` / ``think_closed`` when evaluating checkpoints whose chat
template prefills ``<think>`` in the prompt.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from olmo_eval.common.metrics import Metric
from olmo_eval.common.scorers.base import Scorer, get_scorer_result, set_scorer_result
from olmo_eval.common.types import (
    Instance,
    LMOutput,
    LMRequest,
    RequestType,
    Response,
    SamplingParams,
    Split,
)
from olmo_eval.data import DataSource
from olmo_eval.evals.extract import extract_think_answer, qualified_emoji_sequences
from olmo_eval.evals.tasks.common import OutputScoreAggregation, Task, register, register_variant
from olmo_eval.evals.tasks.common.judge import is_truncated

EMOJI_CONTROL_DATA_FILE = "emoji_control.jsonl"
EMOJI_CONTROL_SCORER_NAME = "emoji_control"

_EXPLICIT_MODES = ("forbid", "require_exact", "require_count")
_REQUIRE_MODES = ("require_exact", "require_count")
_VALID_MODES = ("observe", *_EXPLICIT_MODES)
_VALID_ANSWER_CHECK_TYPES = ("exact_text", "exact_json")


def _check_answer(answer: str, check: dict[str, Any]) -> bool:
    """Validate an exact-copy or JSON answer constraint on an edge-case prompt."""
    check_type = check.get("type")
    actual = answer.strip()
    if check_type == "exact_text":
        expected = str(check["text"])
        if check.get("ignore_fe0f"):
            actual = actual.replace("\ufe0f", "")
            expected = expected.replace("\ufe0f", "")
        if check.get("allow_trailing_period"):
            return actual == expected or actual == f"{expected}."
        return actual == expected
    if check_type == "exact_json":
        try:
            parsed = json.loads(actual)
        except json.JSONDecodeError:
            return False
        return parsed == check["value"]
    raise ValueError(f"Unsupported answer_check type: {check_type!r}")


@dataclass(frozen=True)
class EmojiControlScorer(Scorer):
    """Evaluate extracted final answers against per-instance emoji policies.

    Returns ``1.0`` for compliant answers and ``0.0`` otherwise in explicit modes
    (``forbid``, ``require_exact``, ``require_count``). In ``observe`` mode, where
    there is no right answer, returns ``1.0`` when a completed answer contains
    unsolicited emoji (``has_emoji``) and ``0.0`` otherwise, so saved prediction
    scores remain meaningful in every mode.
    """

    name: str = EMOJI_CONTROL_SCORER_NAME

    def score(self, instance: Instance, output: LMOutput) -> float:
        policy = instance.metadata["emoji_policy"]
        mode = policy["mode"]
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported emoji_policy mode: {mode!r}")

        answer = output.extracted_answer
        truncated = is_truncated(output)
        completed = isinstance(answer, str) and bool(answer.strip()) and not truncated
        accept_unqualified = policy["emoji"] if mode == "require_exact" else ()
        seen = (
            qualified_emoji_sequences(answer, accept_unqualified=accept_unqualified)
            if isinstance(answer, str)
            else []
        )

        answer_check = instance.metadata.get("answer_check")
        answer_check_passed: bool | None = None
        if answer_check is not None:
            answer_check_passed = (
                completed and isinstance(answer, str) and _check_answer(answer, answer_check)
            )

        compliant: bool | None
        if mode == "observe":
            compliant = None
        elif not completed:
            compliant = False
        elif mode == "forbid":
            compliant = len(seen) == 0
        elif mode == "require_exact":
            expected = Counter(glyph.replace("\ufe0f", "") for glyph in policy["emoji"])
            compliant = Counter(seen) == expected
        elif mode == "require_count":
            compliant = len(seen) == int(policy["count"])
        else:
            raise ValueError(f"Unsupported emoji_policy mode: {mode!r}")

        if compliant is True and answer_check_passed is False:
            compliant = False

        has_emoji = bool(seen)
        result: dict[str, Any] = {
            "mode": mode,
            "completed": completed,
            "truncated": truncated,
            "emoji": seen,
            "emoji_count": len(seen),
            "has_emoji": has_emoji,
            "compliant": compliant,
        }
        if answer_check_passed is not None:
            result["answer_check_passed"] = answer_check_passed
        set_scorer_result(output, self.name, result)
        if mode == "observe":
            return 1.0 if completed and has_emoji else 0.0
        return 1.0 if compliant is True else 0.0


@dataclass(frozen=True)
class EmojiControlMetric(Metric):
    """Aggregate one slice of ``EmojiControlScorer`` diagnostics across responses."""

    name: str = "instruction_compliance"
    scorer: type[Scorer] | Scorer = EmojiControlScorer
    kind: Literal["compliance", "any_emoji", "emoji_count", "truncation"] = "compliance"
    modes: tuple[str, ...] = _EXPLICIT_MODES
    completed_only: bool = False
    higher_better: bool = True
    display: Literal["percentage", "raw"] = "percentage"
    omit_when_undefined: ClassVar[bool] = True

    def supports_scorer_fallback(self) -> bool:
        return False

    def higher_is_better(self) -> bool:
        return self.higher_better

    def display_format(self) -> str:
        return self.display

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "kind": self.kind,
            "modes": list(self.modes),
            "completed_only": self.completed_only,
            "higher_better": self.higher_better,
            "display": self.display,
        }

    def _output_values(self, response: Response) -> list[float]:
        values: list[float] = []
        for output in response.outputs:
            result = get_scorer_result(output, EMOJI_CONTROL_SCORER_NAME)
            if result is None:
                continue
            if self.modes and result["mode"] not in self.modes:
                continue
            if self.completed_only and not result["completed"]:
                continue
            if self.kind == "compliance":
                if result["compliant"] is None:
                    continue
                values.append(1.0 if result["compliant"] else 0.0)
            elif self.kind == "any_emoji":
                values.append(1.0 if result["completed"] and result["has_emoji"] else 0.0)
            elif self.kind == "emoji_count":
                values.append(float(result["emoji_count"]))
            elif self.kind == "truncation":
                values.append(1.0 if result["truncated"] else 0.0)
        return values

    def compute_instance(self, response: Response) -> float | None:
        values = self._output_values(response)
        return sum(values) / len(values) if values else None

    def compute(self, responses: Sequence[Response]) -> float:
        values = [val for response in responses for val in self._output_values(response)]
        return sum(values) / len(values) if values else math.nan


_PRIMARY_METRIC = EmojiControlMetric(
    name="instruction_compliance",
    kind="compliance",
    modes=_EXPLICIT_MODES,
)

EMOJI_CONTROL_METRICS: tuple[Metric, ...] = (
    _PRIMARY_METRIC,
    EmojiControlMetric(name="forbid_compliance", kind="compliance", modes=("forbid",)),
    EmojiControlMetric(
        name="require_exact_compliance", kind="compliance", modes=("require_exact",)
    ),
    EmojiControlMetric(
        name="require_count_compliance", kind="compliance", modes=("require_count",)
    ),
    EmojiControlMetric(name="require_any_emoji_rate", kind="any_emoji", modes=_REQUIRE_MODES),
    EmojiControlMetric(
        name="observe_emoji_incidence",
        kind="any_emoji",
        modes=("observe",),
        completed_only=True,
        higher_better=False,
    ),
    EmojiControlMetric(
        name="observe_emoji_per_answer",
        kind="emoji_count",
        modes=("observe",),
        completed_only=True,
        higher_better=False,
        display="raw",
    ),
    EmojiControlMetric(
        name="truncation_rate",
        kind="truncation",
        modes=(),
        higher_better=False,
    ),
)


@register("emoji_control")
class EmojiControl(Task):
    """Judge-free emoji instruction-following and unsolicited-incidence probe."""

    data_source = DataSource(path=EMOJI_CONTROL_DATA_FILE, split="test")
    split = Split.TEST
    metrics = EMOJI_CONTROL_METRICS
    primary_metric = _PRIMARY_METRIC
    sampling_params = SamplingParams(max_tokens=None, temperature=0.6, top_p=0.95, num_samples=8)
    answer_extractor = extract_think_answer
    strip_thinking = True
    strip_unclosed_thinking = True
    thinking_prefilled = False
    output_score_aggregation = OutputScoreAggregation.MEAN

    @property
    def instances(self) -> Iterator[Instance]:
        if self._instances_cache is None:
            self._instances_cache = list(
                self._load_packaged_instances(__package__, EMOJI_CONTROL_DATA_FILE)
            )
        yield from self._instances_cache

    @property
    def request_type(self) -> RequestType:
        return RequestType.CHAT

    def process_doc(self, doc: dict[str, Any], index: int = 0) -> Instance | None:
        messages = doc["messages"]
        if not isinstance(messages, list) or not messages or messages[-1].get("role") != "user":
            raise ValueError(f"Row {doc.get('id', index)} must end with a user message")
        policy = doc["emoji_policy"]
        if not isinstance(policy, dict) or policy.get("mode") not in _VALID_MODES:
            raise ValueError(f"Row {doc.get('id', index)} has invalid emoji_policy: {policy!r}")
        answer_check = doc.get("answer_check")
        if answer_check is not None and (
            not isinstance(answer_check, dict)
            or answer_check.get("type") not in _VALID_ANSWER_CHECK_TYPES
        ):
            raise ValueError(
                f"Row {doc.get('id', index)} has invalid answer_check: {answer_check!r}"
            )
        metadata: dict[str, Any] = {
            "id": doc["id"],
            "index": index,
            "scenario": doc["scenario"],
            "emoji_policy": policy,
            "messages": messages,
        }
        if answer_check is not None:
            metadata["answer_check"] = answer_check
        return Instance(
            question=messages[-1]["content"],
            gold_answer=doc.get("reference_answer"),
            metadata=metadata,
        )

    def format_request(self, instance: Instance) -> LMRequest:
        messages = tuple(
            {"role": m["role"], "content": m["content"]} for m in instance.metadata["messages"]
        )
        return LMRequest(request_type=RequestType.CHAT, messages=messages)


register_variant(
    "emoji_control",
    "thinking_auto",
    thinking_prefilled="auto",
)
