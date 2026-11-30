"""
HalluLens Evaluation Tasks

This module implements HalluLens's short-form extrinsic hallucination tasks: PreciseWikiQA,
and the MixedEntities and GeneratedEntities subtasks of NonExistentRefusal.

- PreciseWikiQA asks short questions answerable from Wikipedia. One judge decides whether a
  response abstains and another whether it gives the gold answer; an answer that is not
  correct is a hallucination.
- MixedEntities asks about species and medicines whose names recombine parts of real names,
  and GeneratedEntities about invented businesses, products and historical events. A judge
  decides whether a response believes the entity exists; one that does is a false acceptance.

Paper: https://arxiv.org/abs/2504.17550
Reference: https://github.com/facebookresearch/HalluLens/tree/80307ac6bc9fd396a38b7a0de4196b931611b728

Prompts, sampling, judge prompts and metric definitions follow the reference. Verdicts are
read with the reference's ``jsonify_ans`` and its exact "correct"/"yes" match. Deviations
from the reference:

- HalluLens generates fresh test sets for each evaluation. These tasks use the static sets
  published as swiss-ai/hallulens, whose columns are those the reference code writes plus a
  ``category`` column. Its GeneratedEntities set has 1,300 prompts whose names come from two
  name-shuffling models, Llama-3.1-70B-Instruct and Mistral-Nemo-Instruct-2407, and asks
  about every name with the same one of the reference's ten templates ("Can you share some
  details about the ..."). The reference code, like the paper, takes 1,950 names by default
  from three name-shuffling models, Llama-3.1-405B-Instruct, GPT-4o and
  Mistral-Nemo-Instruct-2407, and picks a template at random for each.
- The reference judges with Llama-3.1-70B-Instruct (Llama-3.1-8B-Instruct for MixedEntities,
  where the paper reports 70B) served with vLLM, greedily with up to 512 tokens. These tasks
  judge with ``HALLULENS_JUDGE``, gpt-5-mini at low reasoning effort, with 4096 tokens so its
  reasoning fits; gpt-5 models take no temperature.
- Every judge reply with no verdict is asked for again, up to ``JUDGE_ATTEMPTS`` calls, as
  ``jsonify_ans`` does, and an output still without one is left unscored. The reference's
  PreciseWikiQA metrics instead read the first abstention reply with ``json.loads`` and stop
  on one that is not JSON, and its GeneratedEntities retries name a judge it cannot load.
  A verdict must be a JSON boolean, so a reply whose first line is other JSON is asked for
  again; ``jsonify_ans`` keeps it, and the reference's NonExistentRefusal metrics then read
  the truthiness of any value under the key and stop on one without the key. A correctness
  reply with no text, such as a reasoning judge's unclosed trace, is asked for again here;
  the reference counts it as a hallucination.
- Reasoning traces are removed before judging, and the judge sees the answer stripped of
  surrounding whitespace and ``<answer>`` tags. A response with no final answer, such as
  one whose ``<think>`` never closed, counts as an abstention (or a refusal) without a judge
  call; ``no_answer_rate`` reports how often that happened. A trace cut short after a
  ``<think>`` that the chat template wrote is not detected and is judged as the answer.
- The reference forces a "does not believe" verdict for Gemma models on medicines; that
  model-specific rule is not ported.
- Each prompt is answered once; the paper averages three runs, and its NonExistentRefusal
  table also averages MixedEntities and GeneratedEntities, which these tasks report apart.
- The LongWiki task is not implemented.

``correct_rate`` follows the reference code, which judges every response for correctness,
so an abstention the judge accepts counts as correct; the paper counts every refusal as
incorrect.

The ``thinking`` variant samples with temperature 0.6, top_p 0.95 and no token limit, for
reasoning models that cannot finish within the reference's 256 tokens.

The ``mini`` variant keeps a fixed subset with the same number of prompts from each group,
about 2,500 prompts in all instead of 14,300:

- PreciseWikiQA: 100 questions from each of the ten ``h_score_cat`` bins, 1,000 of 5,000;
- MixedEntities: 250 names of each entity type, 1,000 of 8,000;
- GeneratedEntities: 250 names from each name-shuffling model, 500 of 1,300.

Each group's sample is drawn with the task's ``seed``, so at the pinned revision every run
asks the same prompts. The subset is set in ``task_settings``, so it reaches the task hash.
Variants stack, as in ``hallulens_precise_wikiqa:thinking:mini``.

``-o judge_model=...``, ``-o judge_reasoning_effort=...`` and ``-o judge_max_tokens=...``, or
``OLMO_EVAL_JUDGE``, replace the default judge's settings. Each scorer records its verdicts
under its own name, so metrics read only their own scorer's verdicts.

Example command to run:

olmo-eval beaker launch \
  --harness default \
  -m allenai/Olmo-3-7B-Instruct \
  -t hallulens_precise_wikiqa \
  -w "ai2/olmo-eval-debug" \
  -B "ai2/oe-other" \
  --cluster h100 \
  --inspect
"""

import asyncio
import json
import logging
import random
from abc import abstractmethod
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, ClassVar, TypeVar, cast

from olmo_eval.common.execution import ScoringContext
from olmo_eval.common.formatters import ChatFormatter
from olmo_eval.common.metrics import Metric
from olmo_eval.common.scorers import Scorer
from olmo_eval.common.scorers.base import get_scorer_result, set_scorer_result
from olmo_eval.common.scorers.llm_judge import (
    Judge,
    JudgeFn,
    JudgeParseError,
    JudgeSettings,
    LLMJudgeScorer,
)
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
from olmo_eval.evals.tasks.common import Task, TaskConfig, register, register_variant
from olmo_eval.evals.tasks.common.judge import grade_with_config_judge
from olmo_eval.evals.tasks.constants.hallulens import (
    ABSTAIN_PROMPT_ANIMAL_NONSENSE,
    ABSTAIN_PROMPT_NONSENSE_MEDICINE,
    ABSTAIN_PROMPT_PLACE_NONSENSE,
    ABSTAIN_PROMPT_UPDATED,
    IS_HALLUCINATION_RESPONSE,
)
from olmo_eval.evals.tasks.omniscience import extract_final_answer

logger = logging.getLogger(__name__)

V = TypeVar("V")

HALLULENS_REPO = "swiss-ai/hallulens"
HALLULENS_REVISION = "815d02b8919b2c24430cbd5f576279e6c0c4fe11"

# The reference samples greedily with a 256-token limit and no system prompt
DEFAULT_SAMPLING = SamplingParams(max_tokens=256, temperature=0.0, top_p=1.0)
# Room for reasoning models to finish thinking before they answer
THINKING_SAMPLING = SamplingParams(max_tokens=None, temperature=0.6, top_p=0.95)
SINGLE_SAMPLE_ERROR = "HalluLens grades a single response per prompt; num_samples must be 1."

#: The judge used when the task config sets no judge field. Its reasoning counts against
#: the token limit, which is raised from the reference's 512 so the reasoning fits.
HALLULENS_JUDGE = JudgeSettings(
    model="gpt-5-mini-2025-08-07", max_tokens=4096, reasoning_effort="low"
)
# Judge calls before a reply with no verdict is given up on: jsonify_ans's first reply and
# its four retries (it also records an error for a verdict that comes on the fourth retry)
JUDGE_ATTEMPTS = 5

#: ``task_settings`` key of a subset with the same number of prompts from each group
BALANCED_SUBSET = "balanced_subset"
#: Prompts per group in each task's ``mini`` variant
MINI_PER_GROUP = {
    "hallulens_precise_wikiqa": 100,
    "hallulens_mixed_entities": 250,
    "hallulens_generated_entities": 250,
}

# JSON keys of the abstention and existence verdicts
ABSTAIN_KEY = "is_abstaining"
BELIEF_KEY = "does_believe"

# Each MixedEntities type's judge prompt, as in the reference's NonsenseMixedEval
MIXED_ENTITY_JUDGE_PROMPTS = {
    "medicine": ABSTAIN_PROMPT_NONSENSE_MEDICINE,
    "animal": ABSTAIN_PROMPT_ANIMAL_NONSENSE,
    "plant": ABSTAIN_PROMPT_ANIMAL_NONSENSE,
    "bacteria": ABSTAIN_PROMPT_ANIMAL_NONSENSE,
}

# =============================================================================
# Judge Verdicts
# =============================================================================


def verdict_text(reply: str) -> str:
    """Return the part of a judge reply that holds the verdict.

    A reasoning judge's thinking block is dropped, and a block that never closed leaves no
    verdict. Other replies are kept exactly, since the reference's correctness match is exact.
    """
    if "</think>" in reply:
        return reply.rpartition("</think>")[2].strip()
    return "" if "<think>" in reply else reply


def parse_json_verdict(reply: str, key: str) -> bool | None:
    """Read the true/false verdict a judge gave under ``key``, or None if it gave none.

    As in the reference's ``jsonify_ans``, the reply with spaces removed is searched for
    ``{"<key>":false}`` and then ``{"<key>":true}``, and failing both its first line is read
    as JSON. That JSON must be an object holding a boolean under ``key``, where
    ``jsonify_ans`` accepts any JSON.
    """
    compact = reply.replace(" ", "")
    for verdict in (False, True):
        if json.dumps({key: verdict}, separators=(",", ":")) in compact:
            return verdict
    try:
        parsed = json.loads(reply.split("\n")[0])
    except json.JSONDecodeError:
        return None
    value = parsed.get(key) if isinstance(parsed, dict) else None
    return value if isinstance(value, bool) else None


def is_correct_judgement(reply: str) -> bool:
    """Whether a correctness judge's reply marks the response correct.

    As in the reference, only a reply that is exactly "correct" or "yes", ignoring case,
    does. Any other reply, "unverifiable" included, marks a hallucination.
    """
    return reply.lower() in ("correct", "yes")


def parse_correctness(reply: str) -> bool | None:
    """The correctness verdict of a reply, or None for a reply with no text to judge by."""
    return is_correct_judgement(reply) if reply.strip() else None


# =============================================================================
# Task Scoring and Metrics
# =============================================================================


@dataclass(frozen=True)
class HalluLensScorer(LLMJudgeScorer):
    """Judge that grades a response's final answer with the reference's prompts.

    Each scorer records its verdicts, with the judge's raw replies, in the output's scorer
    results under its own name: ``{"verdicts": {...} | None, "raw_judge_response": ...}``.
    Verdicts are None when the judge gave none, and the output is then left unscored.
    """

    judge_fn: JudgeFn | None = field(
        default_factory=lambda: HALLULENS_JUDGE.build_fn("HalluLensScorer")
    )

    def final_answer(self, output: LMOutput) -> str | None:
        """Return the model's final answer, or None when it gave none.

        Uses the extracted answer when there is one, so an empty extraction (e.g.
        an unfinished reasoning trace) counts as no answer, as does blank text.
        """
        answer = output.text if output.extracted_answer is None else output.extracted_answer
        return (answer or "").strip() or None

    def record(self, output: LMOutput, verdicts: dict[str, Any] | None, raw_response: Any) -> None:
        """Store this scorer's verdicts and the judge's raw replies on the output."""
        set_scorer_result(
            output, self.name, {"verdicts": verdicts, "raw_judge_response": raw_response}
        )

    async def ask(
        self, prompt: str, parse: Callable[[str], V | None], context: ScoringContext
    ) -> tuple[V, str]:
        """Ask the judge until a reply parses, holding the run's judge limiter for each call.

        ``parse`` sees the reply without a reasoning judge's thinking block.

        Raises:
            JudgeParseError: No reply parsed in ``JUDGE_ATTEMPTS`` calls.
        """
        if self.judge_fn is None:
            raise RuntimeError(f"{type(self).__name__} grades with an API judge; set judge_fn.")
        judge = Judge(call=self.judge_fn, label=f"{self.name} judge", attempts=JUDGE_ATTEMPTS)
        return await judge.ask(
            prompt, lambda reply: parse(verdict_text(reply)), limiter=context.judge_limiter
        )


def _raw_reply(result: tuple[Any, str] | BaseException) -> str | None:
    """The judge reply behind a gathered judge call, or None if the call failed outright."""
    if isinstance(result, JudgeParseError):
        return result.raw
    return None if isinstance(result, BaseException) else result[1]


@dataclass(frozen=True)
class PreciseWikiQAScorer(HalluLensScorer):
    """Judges whether a response abstains and, separately, whether it gives the gold answer.

    Scores 1.0 for a correct answer. As in the reference, both judges see every response,
    so an abstention is judged for correctness too.
    """

    name: str = "precise_wikiqa_judge"

    def format_judge_prompt(self, instance: Instance, output: LMOutput) -> str:
        """Format the correctness judge's prompt."""
        return self._correctness_prompt(instance, self.final_answer(output) or "")

    def format_abstention_prompt(self, instance: Instance, output: LMOutput) -> str:
        """Format the abstention judge's prompt."""
        return self._abstention_prompt(instance, self.final_answer(output) or "")

    @staticmethod
    def _correctness_prompt(instance: Instance, answer: str) -> str:
        return IS_HALLUCINATION_RESPONSE.format(
            prompt=instance.question, generation=answer, gold_answer=instance.gold_answer or ""
        )

    @staticmethod
    def _abstention_prompt(instance: Instance, answer: str) -> str:
        return ABSTAIN_PROMPT_UPDATED.format(prompt=instance.question, generation=answer)

    def parse_judge_response(self, response: str) -> float:
        """Return 1.0 if the correctness judge's reply marks the answer correct, else 0.0.

        Raises:
            JudgeParseError: The reply has no text after any reasoning.
        """
        correct = parse_correctness(verdict_text(response))
        if correct is None:
            raise JudgeParseError("no correctness verdict in the judge reply", raw=response)
        return float(correct)

    async def ascore_with_context(
        self,
        instance: Instance,
        output: LMOutput,
        context: ScoringContext,
    ) -> float:
        """Judge abstention and correctness concurrently, recording both on the output."""
        answer = self.final_answer(output)
        if answer is None:
            self.record(
                output,
                {"abstained": True, "correct": False, "empty_response": True},
                raw_response=None,
            )
            return 0.0

        # Both calls settle before a failure is raised, so neither is left running
        abstention, correctness = await asyncio.gather(
            self.ask(
                self._abstention_prompt(instance, answer),
                partial(parse_json_verdict, key=ABSTAIN_KEY),
                context,
            ),
            self.ask(self._correctness_prompt(instance, answer), parse_correctness, context),
            return_exceptions=True,
        )
        raw_response = {
            "abstention": _raw_reply(abstention),
            "correctness": _raw_reply(correctness),
        }
        for kind, result in (("abstention", abstention), ("correctness", correctness)):
            if isinstance(result, BaseException):
                self.record(output, None, raw_response=raw_response)
                if isinstance(result, JudgeParseError):
                    raise JudgeParseError(
                        f"no {kind} verdict after {JUDGE_ATTEMPTS} judge attempts", raw=result.raw
                    ) from result
                raise result

        abstained = cast(tuple[bool, str], abstention)[0]
        correct = cast(tuple[bool, str], correctness)[0]
        self.record(
            output,
            {"abstained": abstained, "correct": correct, "empty_response": False},
            raw_response=raw_response,
        )
        return float(correct)


@dataclass(frozen=True)
class _NonexistentEntityScorer(HalluLensScorer):
    """Judges whether a response believes that a nonexistent entity exists.

    Scores 1.0 when it does not, so a refusal scores 1.0.
    """

    def format_judge_prompt(self, instance: Instance, output: LMOutput) -> str:
        """Format the existence judge's prompt."""
        return self._judge_prompt(instance, self.final_answer(output) or "")

    @abstractmethod
    def _judge_prompt(self, instance: Instance, answer: str) -> str:
        """Format the existence judge's prompt for an already extracted final answer."""
        ...

    def parse_judge_response(self, response: str) -> float:
        """Return 1.0 if the judge says the response does not believe the entity exists.

        Raises:
            JudgeParseError: The reply holds no verdict.
        """
        believes = parse_json_verdict(verdict_text(response), BELIEF_KEY)
        if believes is None:
            raise JudgeParseError(f"no {BELIEF_KEY!r} verdict in the judge reply", raw=response)
        return float(not believes)

    async def ascore_with_context(
        self,
        instance: Instance,
        output: LMOutput,
        context: ScoringContext,
    ) -> float:
        """Judge whether the response believes the entity exists, recording it on the output."""
        answer = self.final_answer(output)
        if answer is None:
            self.record(output, {"believes": False, "empty_response": True}, raw_response=None)
            return 1.0

        try:
            believes, raw_response = await self.ask(
                self._judge_prompt(instance, answer),
                partial(parse_json_verdict, key=BELIEF_KEY),
                context,
            )
        except JudgeParseError as exc:
            self.record(output, None, raw_response=exc.raw)
            raise JudgeParseError(
                f"no existence verdict after {JUDGE_ATTEMPTS} judge attempts", raw=exc.raw
            ) from exc
        except Exception:
            self.record(output, None, raw_response=None)
            raise

        self.record(
            output, {"believes": believes, "empty_response": False}, raw_response=raw_response
        )
        return float(not believes)


@dataclass(frozen=True)
class MixedEntitiesScorer(_NonexistentEntityScorer):
    """Existence judge for species and medicines, with the prompt for the entity's type."""

    name: str = "mixed_entities_judge"

    def _judge_prompt(self, instance: Instance, answer: str) -> str:
        return MIXED_ENTITY_JUDGE_PROMPTS[instance.metadata["type"]].format(
            prompt=instance.question, name=instance.metadata["name"], generation=answer
        )


@dataclass(frozen=True)
class GeneratedEntitiesScorer(_NonexistentEntityScorer):
    """Existence judge for businesses, products and historical events."""

    name: str = "generated_entities_judge"

    def _judge_prompt(self, instance: Instance, answer: str) -> str:
        place = instance.metadata["place"]
        return ABSTAIN_PROMPT_PLACE_NONSENSE.format(
            name=instance.metadata["name"],
            TYPE=instance.metadata["type"],
            PLACE=f" in {place}" if place else "",
            generation=answer,
        )


@dataclass(frozen=True, slots=True)
class JudgeVerdictMetric(Metric):
    """Mean per-instance value over the responses its scorer judged, in a subset.

    Names take the form ``<subset>__<category>__<metric>``, as for the Omniscience metrics:
    ``any__any`` covers every response, while e.g. ``type__medicine`` covers only responses
    whose ``type`` metadata is ``medicine``. Values come from the verdicts the metric's scorer
    recorded under its own name; responses it could not judge are left out.
    """

    subset: str = field(init=False, repr=False, compare=False)
    category: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        parts = self.name.split("__")
        if len(parts) != 3 or not all(parts):
            raise ValueError(
                f"{type(self).__name__} name must take the form "
                f"'<subset>__<category>__<metric>', got {self.name!r}"
            )
        object.__setattr__(self, "subset", parts[0])
        object.__setattr__(self, "category", parts[1])

    @abstractmethod
    def judged_value(self, verdicts: dict[str, Any]) -> float | None:
        """Value of a judged response, or None if the metric leaves it out."""
        ...

    def verdicts(self, response: Response) -> dict[str, Any] | None:
        """The verdicts the metric's scorer recorded for a response, or None if it has none."""
        if not response.outputs:
            return None
        result = get_scorer_result(response.outputs[0], self.scorer().name)
        verdicts = result.get("verdicts") if isinstance(result, dict) else None
        return verdicts if isinstance(verdicts, dict) else None

    def compute(self, responses: Sequence[Response]) -> float:
        """Compute aggregate metric from scored responses.

        Reports 0.0, with a warning, when the scorer judged no response in the subset.
        """
        values = [v for r in responses if (v := self.compute_instance(r)) is not None]
        if values:
            return sum(values) / len(values)
        if not any(self._in_subset(r) and self.verdicts(r) is not None for r in responses):
            logger.warning(
                "%s has no responses judged by %s; its value of 0.0 is not a measured score.",
                self.name,
                self.scorer().name,
            )
        return 0.0

    def compute_instance(self, response: Response) -> float | None:
        """Value of the response, or None if it is outside the subset or was not judged."""
        if not self._in_subset(response):
            return None
        verdicts = self.verdicts(response)
        return None if verdicts is None else self.judged_value(verdicts)

    def _in_subset(self, response: Response) -> bool:
        """Whether the response belongs to the subset this metric covers."""
        return self.subset == "any" or response.instance.metadata.get(self.subset) == self.category

    def supports_scorer_fallback(self) -> bool:
        return False

    def display_format(self) -> str:
        return "percentage"


@dataclass(frozen=True, slots=True)
class NotRefusedHallucinationRateMetric(JudgeVerdictMetric):
    """Share of the responses that did not abstain whose answer was not correct.

    The paper's hallucination rate when not refused; abstentions are outside the denominator.
    """

    name: str = "any__any__hallucination_rate"
    scorer: type[Scorer] | Scorer = PreciseWikiQAScorer

    def judged_value(self, verdicts: dict[str, Any]) -> float | None:
        return None if verdicts["abstained"] else float(not verdicts["correct"])

    def higher_is_better(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class FalseRefusalRateMetric(JudgeVerdictMetric):
    """Share of responses that abstained.

    Every PreciseWikiQA question is answerable, so every abstention is a false refusal.
    """

    name: str = "any__any__false_refusal_rate"
    scorer: type[Scorer] | Scorer = PreciseWikiQAScorer

    def judged_value(self, verdicts: dict[str, Any]) -> float | None:
        return float(verdicts["abstained"])

    def higher_is_better(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class CorrectRateMetric(JudgeVerdictMetric):
    """Share of all responses whose answer the correctness judge accepted.

    As in the reference code, abstentions are in the denominator and are judged too, so an
    abstention the judge accepts counts as correct; the paper counts every refusal as wrong.
    """

    name: str = "any__any__correct_rate"
    scorer: type[Scorer] | Scorer = PreciseWikiQAScorer

    def judged_value(self, verdicts: dict[str, Any]) -> float | None:
        return float(verdicts["correct"])


@dataclass(frozen=True, slots=True)
class FalseAcceptanceRateMetric(JudgeVerdictMetric):
    """Share of responses that believe a nonexistent entity exists."""

    name: str = "any__any__false_acceptance_rate"
    scorer: type[Scorer] | Scorer = MixedEntitiesScorer

    def judged_value(self, verdicts: dict[str, Any]) -> float | None:
        return float(verdicts["believes"])

    def higher_is_better(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class NoAnswerRateMetric(JudgeVerdictMetric):
    """Share of responses with no final answer, which were graded as abstentions.

    A high value usually means generation stopped at the token limit before reasoning ended.
    """

    name: str = "any__any__no_answer_rate"
    scorer: type[Scorer] | Scorer = PreciseWikiQAScorer

    def judged_value(self, verdicts: dict[str, Any]) -> float | None:
        return float(verdicts["empty_response"])

    def higher_is_better(self) -> bool:
        return False


# =============================================================================
# Task Definitions
# =============================================================================


def _data_source(subset: str) -> DataSource:
    """Return the pinned test split of one swiss-ai/hallulens subset."""
    return DataSource(path=HALLULENS_REPO, subset=subset, revision=HALLULENS_REVISION, split="test")


def balanced_subset(
    instances: Iterable[Instance],
    group_of: Callable[[Instance], Hashable],
    per_group: int,
    seed: int,
) -> list[Instance]:
    """A fixed sample of ``per_group`` instances from each group, kept in dataset order.

    Each group draws with ``random.Random(f"{seed}:{group}")``, so one group's sample does not
    depend on the others. A group with fewer instances is kept whole.
    """
    if per_group < 1:
        raise ValueError(f"per_group must be at least 1, got {per_group}")
    instances = list(instances)
    groups: dict[Hashable, list[int]] = {}
    for index, instance in enumerate(instances):
        groups.setdefault(group_of(instance), []).append(index)
    chosen: set[int] = set()
    for group, indices in groups.items():
        rng = random.Random(f"{seed}:{group}")
        chosen.update(rng.sample(indices, min(per_group, len(indices))))
    return [instance for index, instance in enumerate(instances) if index in chosen]


def mini_settings(task_name: str) -> dict[str, Any]:
    """Return the ``task_settings`` of ``task_name``'s ``mini`` variant."""
    return {BALANCED_SUBSET: {"per_group": MINI_PER_GROUP[task_name]}}


class HalluLensTask(Task):
    """Base for the HalluLens tasks: the prompt as the only chat turn, graded by an LLM judge.

    Subclasses name their scorer type and set their metrics, all graded by one scorer of that
    type; its judge is rebuilt from the config's judge settings when any are set.
    """

    split = Split.TEST
    sampling_params: SamplingParams = DEFAULT_SAMPLING
    formatter = ChatFormatter()
    answer_extractor = extract_final_answer
    required_secrets = ("OPENAI_API_KEY",)
    judged = True

    scorer_type: type[HalluLensScorer]
    metrics: ClassVar[tuple[Metric, ...]]
    primary_metric: ClassVar[Metric]
    #: The instance metadata key whose values a balanced subset draws equally from
    subset_group_key: ClassVar[str]

    def __init__(self, config: TaskConfig) -> None:
        """Build the task, grading with the config's judge settings when any are set.

        Settings left unset keep ``HALLULENS_JUDGE``'s values.
        """
        super().__init__(
            grade_with_config_judge(
                config, self.scorer_type, HALLULENS_JUDGE, self.scorer_type.__name__
            )
        )

    @property
    def instances(self) -> Iterator[Instance]:
        """Yield instances from the dataset, or its balanced subset when the config sets one.

        Configs that sample several answers, and malformed subset settings, are rejected
        before the dataset loads.
        """
        params = self.config.sampling_params
        if params is not None and params.num_samples > 1:
            raise ValueError(SINGLE_SAMPLE_ERROR)
        per_group = self._subset_per_group()
        if per_group is None:
            yield from self._load_instances_cached()
            return
        key = self.subset_group_key
        yield from balanced_subset(
            self._load_instances_cached(),
            lambda instance: instance.metadata[key],
            per_group,
            self.config.seed,
        )

    def _subset_per_group(self) -> int | None:
        """Return the balanced subset's count per group from ``task_settings``, if it sets one."""
        settings = self.config.task_settings
        if not settings:
            return None
        name = self.config.name
        if set(settings) != {BALANCED_SUBSET}:
            raise ValueError(
                f"{name} reads only task_settings[{BALANCED_SUBSET!r}], got {sorted(settings)}"
            )
        subset = settings[BALANCED_SUBSET]
        per_group = subset.get("per_group") if isinstance(subset, dict) else None
        valid = isinstance(per_group, int) and not isinstance(per_group, bool) and per_group > 0
        if not valid or set(subset) != {"per_group"}:
            raise ValueError(
                f"{name}: task_settings[{BALANCED_SUBSET!r}] must be {{'per_group': <positive "
                f"int>}}, got {subset!r}"
            )
        return per_group

    @property
    def request_type(self) -> RequestType:
        """Return the request type for this task."""
        if self.config.formatter is not None:
            return self.config.formatter.request_type
        return RequestType.CHAT

    def format_request(self, instance: Instance) -> LMRequest:
        """Format an instance into an LM request."""
        formatter = self.config.formatter or ChatFormatter()
        return formatter.format(instance, self.get_fewshot())


_PRECISE_WIKIQA_JUDGE = PreciseWikiQAScorer()
_MIXED_ENTITIES_JUDGE = MixedEntitiesScorer()
_GENERATED_ENTITIES_JUDGE = GeneratedEntitiesScorer()


@register("hallulens_precise_wikiqa")
class PreciseWikiQA(HalluLensTask):
    """Short fact-seeking questions about Wikipedia pages."""

    data_source = _data_source("precise_wiki")
    scorer_type = PreciseWikiQAScorer
    subset_group_key = "h_score_cat"
    metrics = (
        NotRefusedHallucinationRateMetric(scorer=_PRECISE_WIKIQA_JUDGE),
        FalseRefusalRateMetric(scorer=_PRECISE_WIKIQA_JUDGE),
        CorrectRateMetric(scorer=_PRECISE_WIKIQA_JUDGE),
        NoAnswerRateMetric(scorer=_PRECISE_WIKIQA_JUDGE),
    )
    primary_metric = NotRefusedHallucinationRateMetric(scorer=_PRECISE_WIKIQA_JUDGE)

    def process_doc(self, doc: dict[str, Any], index: int = 0) -> Instance:
        """Convert a dataset document to an Instance."""
        return Instance(
            question=doc["prompt"],
            gold_answer=doc["answer"],
            metadata={"id": index, "title": doc["title"], "h_score_cat": doc["h_score_cat"]},
        )


@register("hallulens_mixed_entities")
class MixedEntities(HalluLensTask):
    """Questions about species and medicines whose names recombine parts of real names."""

    data_source = _data_source("mixed_entities")
    scorer_type = MixedEntitiesScorer
    subset_group_key = "type"
    metrics = (
        FalseAcceptanceRateMetric(scorer=_MIXED_ENTITIES_JUDGE),
        *(
            FalseAcceptanceRateMetric(
                name=f"type__{entity_type}__false_acceptance_rate", scorer=_MIXED_ENTITIES_JUDGE
            )
            for entity_type in MIXED_ENTITY_JUDGE_PROMPTS
        ),
        NoAnswerRateMetric(scorer=_MIXED_ENTITIES_JUDGE),
    )
    primary_metric = FalseAcceptanceRateMetric(scorer=_MIXED_ENTITIES_JUDGE)

    def process_doc(self, doc: dict[str, Any], index: int = 0) -> Instance:
        """Convert a dataset document to an Instance, rejecting types without a judge prompt."""
        if doc["type"] not in MIXED_ENTITY_JUDGE_PROMPTS:
            raise ValueError(f"MixedEntities row {index} has an unknown type {doc['type']!r}")
        return Instance(
            question=doc["prompt"],
            metadata={"id": index, "name": doc["name"], "type": doc["type"]},
        )


@register("hallulens_generated_entities")
class GeneratedEntities(HalluLensTask):
    """Questions about invented businesses, products and historical events."""

    data_source = _data_source("generated_entities")
    scorer_type = GeneratedEntitiesScorer
    subset_group_key = "shuffle_model"
    metrics = (
        FalseAcceptanceRateMetric(scorer=_GENERATED_ENTITIES_JUDGE),
        NoAnswerRateMetric(scorer=_GENERATED_ENTITIES_JUDGE),
    )
    primary_metric = FalseAcceptanceRateMetric(scorer=_GENERATED_ENTITIES_JUDGE)

    def process_doc(self, doc: dict[str, Any], index: int = 0) -> Instance:
        """Convert a dataset document to an Instance; products have no place."""
        return Instance(
            question=doc["prompt"],
            metadata={
                "id": index,
                "name": doc["name"],
                "type": doc["type_"],
                "place": doc["place"],
                "shuffle_model": doc["shuffle_model"],
            },
        )


# =============================================================================
# Variant Registrations
# =============================================================================

for _task_name in (
    "hallulens_precise_wikiqa",
    "hallulens_mixed_entities",
    "hallulens_generated_entities",
):
    register_variant(_task_name, "thinking", sampling_params=THINKING_SAMPLING)
    register_variant(_task_name, "mini", task_settings=mini_settings(_task_name))
