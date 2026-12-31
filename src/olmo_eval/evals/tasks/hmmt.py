import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

from olmo_eval.common.formatters import ChatFormatter
from olmo_eval.common.metrics import AccuracyMetric, PassAtKMetric
from olmo_eval.common.scorers import MinervaMathScorer
from olmo_eval.common.types import Instance, LMOutput, Response, SamplingParams, Split
from olmo_eval.data import DataLoader, DataSource
from olmo_eval.evals.extract.math import minerva_is_equiv
from olmo_eval.evals.extract.reasoning import visible_answer
from olmo_eval.evals.tasks.common import register, register_variant
from olmo_eval.evals.tasks.minerva_math import FINAL_ANSWER_OVERRIDES, MinervaMathTask

_PASS_AT_32_METRICS = {
    "acc": AccuracyMetric(scorer=MinervaMathScorer),
    "k1": PassAtKMetric(k=1, scorer=MinervaMathScorer),
    "k4": PassAtKMetric(k=4, scorer=MinervaMathScorer),
    "k8": PassAtKMetric(k=8, scorer=MinervaMathScorer),
    "k16": PassAtKMetric(k=16, scorer=MinervaMathScorer),
    "k32": PassAtKMetric(k=32, scorer=MinervaMathScorer),
}

_PASS_AT_32_SAMPLING = SamplingParams(
    max_tokens=32768,
    temperature=0.6,
    top_p=0.95,
    num_samples=32,
)
_PASS_AT_32_16K_SAMPLING = replace(_PASS_AT_32_SAMPLING, max_tokens=16384)

# Hill-climbing tier: the pass_at_32 prompt, budget and primary metric (pass@1), from 8 samples.
_PASS_AT_8_METRICS = {
    k: v for k, v in _PASS_AT_32_METRICS.items() if k in ("acc", "k1", "k4", "k8")
}
_PASS_AT_8_SAMPLING = replace(_PASS_AT_32_SAMPLING, num_samples=8)

_COT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{{}}."

_PASS_AT_32_FORMATTER = ChatFormatter(
    user_template="{question}" + _COT_SUFFIX,
)

_RLZERO_FORMATTER = ChatFormatter(user_template="{question}")

_RLZERO_SAMPLING = SamplingParams(
    max_tokens=16384,
    temperature=1.0,
    top_p=0.95,
    num_samples=32,
)

# A grouped number is a single value even though it contains commas.
_GROUPED_NUMBER = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d)")
_ANSWER_JOIN = r"(?:\b(?:and|or)\b|\\text\{\s*(?:and|or)\s*\})"
_DELIMITERS = re.compile(
    r"\\[{},]|[{}()\[\]]|" rf"(?P<separator>,(?:\s*{_ANSWER_JOIN})?|{_ANSWER_JOIN})",
    re.IGNORECASE,
)
_CLOSERS = {"{": "}", "(": ")", "[": "]"}
_BOX_TOKENS = re.compile(r"(?P<box>\\(?:boxed|fbox)\s*\{)|\\[{}]|[{}]")
_TEX_SPACING = r"\\(?:[,;!: ]|quad\b|qquad\b|(?-i:hspace\{\d+(?:\.\d+)?(?:em|ex|pt)\}))"
_BOX_SEPARATOR = re.compile(
    rf"(?:[\s$,;]|\\[\[\]()]|{_TEX_SPACING}|{_ANSWER_JOIN})*",
    re.IGNORECASE,
)
_VALUE_PADDING = re.compile(rf"(?:\s|{_TEX_SPACING}|\\displaystyle\b)+")


def _trim_value(value: str) -> str:
    # Keep interior TeX intact. Stripping whitespace first would split a trailing control space.
    return _VALUE_PADDING.sub(
        lambda m: "" if m.start() == 0 or m.end() == len(value) else m[0], value
    )


def _split_answer_values(answer: str) -> list[str]:
    """Split a value list outside of nested LaTeX groups."""
    answer = _GROUPED_NUMBER.sub(lambda match: match[0].replace(",", ""), answer)
    closers: list[str] = []
    values: list[str] = []
    start = 0
    for match in _DELIMITERS.finditer(answer):
        delimiter = match[0]
        if delimiter in _CLOSERS:
            closers.append(_CLOSERS[delimiter])
        elif delimiter in _CLOSERS.values():
            if not closers or closers.pop() != delimiter:
                return []
        elif match.group("separator") and not closers:
            values.append(_trim_value(answer[start : match.start()]))
            start = match.end()
    values.append(_trim_value(answer[start:]))
    return values if not closers and all(values) else []


def _final_boxed_values(output: LMOutput) -> list[str]:
    """Read the last group of boxes joined by math punctuation, 'and' or 'or'."""
    text = visible_answer(output.text, output.metadata)
    boxes: list[str] = []
    start = end = depth = 0
    for token in _BOX_TOKENS.finditer(text):
        if token.group("box"):
            if depth == 0:
                if not _BOX_SEPARATOR.fullmatch(text, end, token.start()):
                    boxes.clear()
                start = token.end()
            depth += 1
        elif depth and token[0] == "{":
            depth += 1
        elif depth and token[0] == "}":
            depth -= 1
            if depth == 0:
                boxes.append(text[start : token.start()])
                end = token.end()

    if depth:
        return []
    values: list[str] = []
    for box in boxes:
        parts = _split_answer_values(box)
        if not parts:
            return []
        values.extend(parts)
    return values


@dataclass(frozen=True)
class HMMTAnswerListScorer(MinervaMathScorer):
    """Require one match for every member of a multi-value final answer."""

    name: str = "hmmt_answer_list"

    def process_score(self, instance: Instance, output: LMOutput) -> float:
        remaining = _split_answer_values(str(instance.gold_answer or ""))
        if len(remaining) < 2:
            return super().process_score(instance, output)

        values = output.extracted_answer
        if not isinstance(values, list):
            values = _final_boxed_values(output)
        if len(values) != len(remaining):
            return 0.0
        for value in values:
            for index, gold in enumerate(remaining):
                if value == gold or minerva_is_equiv(value, gold, strict=True):
                    remaining.pop(index)
                    break
            else:
                return 0.0
        return 1.0


@dataclass(frozen=True, slots=True)
class HMMTCompetition:
    dataset_path: str
    year: int
    season: str
    date: str

    @property
    def competition(self) -> str:
        return f"{self.season}_{self.year}"


_HMMT_COMPETITIONS = (
    HMMTCompetition(
        dataset_path="MathArena/hmmt_feb_2025",
        year=2025,
        season="feb",
        date="2025-02-15",
    ),
    HMMTCompetition(
        dataset_path="MathArena/hmmt_nov_2025",
        year=2025,
        season="nov",
        date="2025-11-08",
    ),
    HMMTCompetition(
        dataset_path="MathArena/hmmt_feb_2026",
        year=2026,
        season="feb",
        date="2026-02-14",
    ),
)

_HMMT_COMPETITIONS_BY_PATH = {
    competition.dataset_path: competition for competition in _HMMT_COMPETITIONS
}


def _normalize_problem_types(problem_types: Any) -> list[str] | None:
    if problem_types is None:
        return None

    if isinstance(problem_types, str):
        problem_types = [problem_types]

    normalized = [str(problem_type).strip() for problem_type in problem_types]
    filtered = [problem_type for problem_type in normalized if problem_type]
    return filtered or None


class HMMTTask(MinervaMathTask):
    split = Split.TRAIN  # MathArena HMMT datasets only expose train
    formatter = ChatFormatter(user_template="{question}")
    metrics = (AccuracyMetric(scorer=MinervaMathScorer),)
    num_fewshot = 0
    sampling_params = SamplingParams(max_tokens=32768, temperature=0.0)

    years: tuple[int, ...] | None = None
    seasons: tuple[str, ...] | None = None

    def _extract_answers(self, responses: Sequence[Response]) -> None:
        if all(metric.scorer is not HMMTAnswerListScorer for metric in self.config.metrics):
            super()._extract_answers(responses)
            return

        for response in responses:
            gold = _split_answer_values(str(response.instance.gold_answer or ""))
            for output in response.outputs:
                if len(gold) > 1:
                    output.extracted_answer = _final_boxed_values(output)
                else:
                    output.extracted_answer = self.extract_answer(output)

    @property
    def instances(self) -> Iterator[Instance]:
        yield from self._load_instances_cached()

    def _selected_competitions(self) -> tuple[HMMTCompetition, ...]:
        competitions = []
        for competition in _HMMT_COMPETITIONS:
            if self.years is not None and competition.year not in self.years:
                continue
            if self.seasons is not None and competition.season not in self.seasons:
                continue
            competitions.append(competition)
        return tuple(competitions)

    def _resolve_competition(self, doc: dict[str, Any]) -> HMMTCompetition:
        competition = doc.get("_hmmt_competition")
        if competition is not None:
            return competition

        dataset_path = doc.get("dataset_path")
        if dataset_path in _HMMT_COMPETITIONS_BY_PATH:
            return _HMMT_COMPETITIONS_BY_PATH[dataset_path]

        config_source = self.config.data_source
        if (
            isinstance(config_source, DataSource)
            and config_source.path in _HMMT_COMPETITIONS_BY_PATH
        ):
            return _HMMT_COMPETITIONS_BY_PATH[config_source.path]

        selected = self._selected_competitions()
        if len(selected) == 1:
            return selected[0]

        year = doc.get("year")
        season = doc.get("season")
        for candidate in selected:
            if candidate.year == year and candidate.season == season:
                return candidate

        raise ValueError("Could not determine HMMT competition for document")

    def _build_identifier(
        self,
        *,
        problem_idx: Any,
        fallback_index: int,
        competition: HMMTCompetition,
    ) -> Any:
        base_identifier = problem_idx if problem_idx is not None else fallback_index
        if len(self._selected_competitions()) == 1:
            return base_identifier
        return f"{competition.competition}:{base_identifier}"

    def _load_instances_cached(self, split: str | None = None) -> Iterator[Instance]:
        if self._instances_cache is not None:
            yield from self._instances_cache
            return

        current_split = split or self.config.split.value
        self._instances_cache = []
        loader = DataLoader()

        for competition in self._selected_competitions():
            source = DataSource(path=competition.dataset_path, split=current_split)
            for index, doc in enumerate(loader.load(source)):
                doc_with_metadata = dict(doc)
                doc_with_metadata["_hmmt_competition"] = competition
                instance = self.process_doc(doc_with_metadata, index)
                if instance is not None:
                    self._instances_cache.append(instance)

        yield from self._instances_cache

    def process_doc(self, doc: dict[str, Any], index: int = 0) -> Instance | None:
        competition = self._resolve_competition(doc)

        if self.years is not None and competition.year not in self.years:
            return None
        if self.seasons is not None and competition.season not in self.seasons:
            return None

        problem_idx = doc.get("problem_idx")
        gold_answer = str(doc["answer"]).strip()

        return Instance(
            question=doc["problem"],
            gold_answer=gold_answer,
            metadata={
                "id": self._build_identifier(
                    problem_idx=problem_idx,
                    fallback_index=index,
                    competition=competition,
                ),
                "year": competition.year,
                "season": competition.season,
                "competition": competition.competition,
                "date": competition.date,
                "problem_number": problem_idx,
                "problem_types": _normalize_problem_types(doc.get("problem_type")),
                "all_gold_answers": [gold_answer],
            },
        )


@register("hmmt_feb_2025")
class HMMTFeb2025Task(HMMTTask):
    data_source = DataSource(path="MathArena/hmmt_feb_2025")
    years = (2025,)
    seasons = ("feb",)


@register("hmmt_nov_2025")
class HMMTNov2025Task(HMMTTask):
    data_source = DataSource(path="MathArena/hmmt_nov_2025")
    years = (2025,)
    seasons = ("nov",)


@register("hmmt_feb_2026")
class HMMTFeb2026Task(HMMTTask):
    data_source = DataSource(path="MathArena/hmmt_feb_2026")
    years = (2026,)
    seasons = ("feb",)


for _task_name in ("hmmt_feb_2025", "hmmt_nov_2025", "hmmt_feb_2026"):
    register_variant(
        _task_name,
        "pass_at_32",
        formatter=_PASS_AT_32_FORMATTER,
        metrics=tuple(_PASS_AT_32_METRICS.values()),
        primary_metric=_PASS_AT_32_METRICS["k1"],
        sampling_params=_PASS_AT_32_SAMPLING,
    )

    register_variant(
        _task_name,
        "pass_at_8",
        formatter=_PASS_AT_32_FORMATTER,
        metrics=tuple(_PASS_AT_8_METRICS.values()),
        primary_metric=_PASS_AT_8_METRICS["k1"],
        sampling_params=_PASS_AT_8_SAMPLING,
    )

    register_variant(
        _task_name,
        "pass_at_32_rlzero",
        formatter=_RLZERO_FORMATTER,
        metrics=tuple(_PASS_AT_32_METRICS.values()),
        primary_metric=_PASS_AT_32_METRICS["k1"],
        sampling_params=_RLZERO_SAMPLING,
    )

    register_variant(_task_name, "final_answer", **FINAL_ANSWER_OVERRIDES)
    # Stack on a sampling variant (``hmmt_feb_2025:pass_at_8:v2``), as AIME's ``v2``: a
    # reasoning trace that never closed is no answer, including a trace the chat template
    # opened. A finished response is extracted from as before.
    register_variant(
        _task_name,
        "v2",
        strip_unclosed_thinking=True,
        thinking_prefilled="auto",
    )

for _task_name in ("hmmt_nov_2025", "hmmt_feb_2026"):
    register_variant(
        _task_name,
        "16k",
        sampling_params=_PASS_AT_32_16K_SAMPLING,
    )

# Keep the complete-answer scoring under its own task hash.
_COMPLETE_ANSWER_METRICS = {
    key: replace(metric, scorer=HMMTAnswerListScorer) for key, metric in _PASS_AT_8_METRICS.items()
}
register_variant(
    "hmmt_feb_2025",
    "pass_at_8_t10_32k_v2",
    formatter=_PASS_AT_32_FORMATTER,
    metrics=tuple(_COMPLETE_ANSWER_METRICS.values()),
    primary_metric=_COMPLETE_ANSWER_METRICS["k1"],
    sampling_params=replace(_PASS_AT_8_SAMPLING, temperature=1.0),
)
