"""RULER: What's the Real Context Size of Your Long-Context Language Models?

This task implements the RULER benchmark for evaluating long-context language models.
RULER generates synthetic examples to evaluate models across 4 task categories:
- NIAH (Needle in a Haystack): Single/multi-key/multi-value/multi-query variants
- Multi-hop tracing: Variable tracking (VT)
- Aggregation: Common word extraction (CWE), Frequency word extraction (FWE)
- Question Answering: QA with long context

Paper: https://arxiv.org/abs/2404.06654
Original implementation: https://github.com/hsiehjackson/RULER
"""

import os
import random
import re
import string
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from olmo_eval.common.formatters import ChatFormatter, PPLFormatter
from olmo_eval.common.metrics import Metric, RecallMetric
from olmo_eval.common.scorers.base import Scorer
from olmo_eval.common.types import (
    CONTEXT_CUT_TOKENS_KEY,
    ContextFit,
    Instance,
    LMOutput,
    LMRequest,
    RequestType,
    Response,
    SamplingParams,
)
from olmo_eval.data.ruler_loader import download_ruler_data, load_ruler_dataset
from olmo_eval.data.ruler_tasks import RULER_TASKS
from olmo_eval.evals.tasks.common.base import Task, TaskConfig
from olmo_eval.evals.tasks.common.registry import register, register_variant
from olmo_eval.evals.tasks.ruler_ablations import (
    VT_TRACK_VARIANTS,
    VT_VARIANTS,
    ExampleCopyScorer,
    VTDistractorScorer,
    VTExactSetScorer,
    cwe_swap_example,
    example_answer_words,
    fwe_ablate,
    fwe_variants,
    qa_drop_gold,
    vt_prompt,
    vt_track,
)


def _normalize_answer(s: str) -> str:
    """Normalize answer text for QA scoring (matches HELMET/old framework)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


@dataclass(frozen=True, slots=True)
class RulerQAScorer(Scorer):
    """Substring scorer for RULER QA tasks with HELMET-style normalization.

    Matches old framework behavior: normalizes both gold and prediction
    (lowercase, remove punctuation, remove articles) then checks if any
    normalized gold answer is a substring of the normalized prediction.
    Takes max over all gold answers.
    """

    name: str = "substring_recall"

    def score(self, instance: Instance, output: LMOutput) -> float:
        if instance.gold_answer is None or output.text is None:
            return 0.0

        gold_answers = (
            instance.gold_answer
            if isinstance(instance.gold_answer, list)
            else [str(instance.gold_answer)]
        )
        if not gold_answers:
            return 0.0

        pred_norm = _normalize_answer(output.text)

        # max over ground truths (1.0 if any gold answer is found)
        for answer in gold_answers:
            if _normalize_answer(str(answer)) in pred_norm:
                return 1.0
        return 0.0


class RulerTask(Task):
    """Base RULER task implementation.

    Each RULER task variant (e.g., niah_s_1__4096) is registered as a separate task
    with specific configuration from RULER_TASKS.

    Subclasses point at a different task registry and name prefix by overriding
    ``_tasks_registry`` and ``_name_prefix``, and can customize data loading by
    overriding ``_load_data`` (e.g. RulerPlusTask, where each task needs only
    one shard of a much larger dataset repo).
    """

    _tasks_registry: dict[str, dict[str, Any]] = RULER_TASKS
    _name_prefix: str = "ruler_"
    #: Joins the rendered question and the answer prefix in a completion prompt.
    answer_prefix_separator: str = "\n"

    def __init__(self, config: TaskConfig) -> None:
        super().__init__(config)
        task_name = config.name.removeprefix(self._name_prefix)
        self.task_name = task_name
        self.ruler_config = self._tasks_registry[task_name]

        # Extract context size from task name
        task_type, context_size_str = task_name.rsplit("__", 1)
        self.task_type = task_type
        self.context_size = int(context_size_str)

        # Load dataset during initialization
        self._dataset = None
        self._templates = None

    def _load_data(self) -> None:
        """Load RULER dataset if not already loaded.

        RULER uses a custom data loader rather than the standard HuggingFace pipeline
        because its data is pre-generated offline at specific context lengths (e.g. 4096,
        8192 tokens) and stored as task-specific JSONL files.
        Each file pairs synthetic context (needle-in-haystack padding, variable tracking
        chains, etc.) with gold answers and formatting templates that vary by task type.
        """
        if self._dataset is not None:
            return

        # Download RULER data if needed
        root_dir = download_ruler_data()

        # Get data path from config
        data_path = os.path.join(root_dir, self.ruler_config["data"])

        # Load dataset
        loaded = load_ruler_dataset(
            task_name=self.task_name,
            data_path=data_path,
            max_samples=self.config.limit,
            seed=42,
        )

        self._dataset = loaded["data"]
        self._templates = {
            "prompt": loaded["prompt_template"],
            "user": loaded["user_template"],
            "system": loaded["system_template"],
        }

    @property
    def instances(self) -> Iterator[Instance]:
        """Generate Instance objects from the dataset."""
        # Load data if needed
        self._load_data()

        # Check cache first
        if self._instances_cache is not None:
            yield from self._instances_cache
            return

        # Generate instances
        self._instances_cache = []
        for idx, doc in enumerate(self._dataset):  # type: ignore
            instance = self.process_doc(cast(dict[str, Any], doc), index=idx)
            if instance is not None:
                self._instances_cache.append(instance)
                yield instance

    def process_doc(self, doc: dict[str, Any], index: int = 0) -> Instance | None:
        """Convert a raw document to an Instance.

        Args:
            doc: Raw document from dataset
            index: Index of the document

        Returns:
            Instance object or None if document should be skipped
        """
        settings = self.config.task_settings or {}
        if fwe_variant := settings.get("fwe_ablation"):
            doc = fwe_ablate(doc, fwe_variant, index)
        if settings.get("drop_gold"):
            doc = qa_drop_gold(doc, self.task_type, self.context_size, index)
        if track_variant := settings.get("vt_track"):
            doc = vt_track(doc, track_variant, index)
        # Build the context by formatting the user template
        context_fields = dict(doc)
        if "context" not in context_fields:
            context_fields["context"] = ""

        # Prefer the preformatted RULER input when present. The released JSONL
        # already includes the benchmark's exact prompt plus answer prefix.
        question = doc.get("input")
        prepend_text = ""
        has_input = isinstance(question, str) and bool(question)
        example_answers: list[str] | None = None
        if cwe_mode := settings.get("cwe_example"):
            # CWE's released input already starts with its worked example (A); `copy_alt`
            # puts example B, the same words with the answer swapped, in its place.
            # (The loader appends a blank line to the stored example; the input has one or two.)
            example = str(doc.get("example") or "").rstrip()
            if cwe_mode not in ("own", "swap") or not has_input or not example or not question.startswith(example):
                raise ValueError(f"{self.config.name}: row {doc.get('index', index)}: cannot apply cwe_example {cwe_mode!r}")
            if cwe_mode == "swap":
                swapped = cwe_swap_example(example, doc.get("index", index))
                question = swapped + question[len(example) :]
                example = swapped
            example_answers = example_answer_words(example, "cwe")
        example_mode = self.example_mode
        if example_mode is not None and not has_input:
            # The template path would fill its {example} with the stored example as is.
            raise ValueError(
                f"{self.config.name}: row {doc.get('index', index)} has no preformatted input "
                "to put the worked example before"
            )
        if not has_input:
            # Format the question using the user template
            if self._templates is None:
                raise RuntimeError("Templates not loaded. Call _load_data() first.")
            question = self._templates["user"].format(**context_fields)

            # Add system template as prepend text for non-chat format
            if not self.ruler_config.get("use_chat_template", False):
                prepend_text = self._templates["system"].format(**context_fields)
        elif example_mode is not None:
            # The preformatted input leaves out the worked example the data row carries
            # (VT's one-shot demonstration); the template path above already includes it.
            # Each instance gets its own variable names and value, none of them in its input.
            # A row without one fails: sending the bare input would score :v2 as :v3.
            example = str(doc.get("example") or "").strip()
            if not example:
                raise ValueError(
                    f"{self.config.name}: row {doc.get('index', index)} has no worked example "
                    "to prepend"
                )
            # `:v3_fixed` keeps the data's one example as it is, for an ablation.
            if example_mode in ("random", "random_alt"):
                answers = [str(a) for a in (doc.get("outputs") or doc.get("answer") or [])]
                # `random_alt` (example B of `:v3_copy_alt`) draws the same instance's example
                # from another seed, so A and B share nothing but the chain's shape.
                seed = doc.get("index", index)
                example = randomize_vt_example(
                    example,
                    seed=seed if example_mode == "random" else f"{seed}-alt",
                    avoid_names=[*answers, *re.findall(r"\bVAR ([A-Z]+)\b", question)],
                    avoid_value=str(doc.get("query", "")),
                )
            question = example + "\n\n" + question
            example_answers = example_answer_words(example, "vt")

        if (vt_variant := settings.get("vt_ablation")) and isinstance(question, str):
            seed = doc.get("index", index)
            avoid = [str(a) for a in (doc.get("outputs") or doc.get("answer") or [])]

            def redraw(example: str, shot: int, name_len: int | None) -> str:
                return randomize_vt_example(
                    example,
                    seed=seed if shot == 0 else f"{seed}-{shot}",
                    avoid_names=avoid,
                    avoid_value=str(doc.get("query", "")),
                    name_len=name_len,
                )

            question = vt_prompt(question, str(doc.get("example") or "").strip(), vt_variant, redraw)

        if self.closed_book:
            # The question alone, without the documents: the input's closing instruction and
            # question, with "based on the given documents" removed (a contamination probe).
            tail = question.rfind(CLOSED_BOOK_INSTRUCTION)
            if tail < 0:
                raise ValueError(f"{self.task_name}: no closing instruction to keep in the input")
            question = "Answer the question." + question[tail + len(CLOSED_BOOK_INSTRUCTION) :]

        # Get answer (handle both "answer" and "outputs" fields)
        answer = doc.get("answer") or doc.get("outputs")

        # QA tasks have list gold answers. Keep the list for SubstringRecallScorer
        # (which handles lists natively) and store it in metadata for other scorers.
        metadata: dict = {
            "id": doc.get("index", index),
            "task_type": self.task_type,
            "context_size": self.context_size,
            "prepend_text": prepend_text,
            "tag": self.ruler_config["tag"],
        }
        if isinstance(answer, list):
            metadata["all_gold_answers"] = answer
        if example_answers is not None:
            metadata["example_answers"] = example_answers
        for field in ("dropped_gold_docs", "answer_in_remaining_docs", "vt_distractors", "fwe_decoys"):
            if field in doc:
                metadata[field] = doc[field]
        haystack = doc.get("context")
        if self.scores_overflow_zero and isinstance(haystack, str) and haystack:
            start = question.find(haystack)
            if start >= 0 and question.count(haystack) == 1:
                metadata["haystack_span"] = (start, start + len(haystack))

        return Instance(
            question=question,
            gold_answer=answer,
            metadata=metadata,
        )

    @property
    def scores_overflow_zero(self) -> bool:
        """Whether a prompt too long for the model's window scores 0 (the ``:v2`` variant).

        The haystack is marked so a provider cuts its end to fit, so the prompt can be sent
        without failing its batch, and an output whose haystack was cut is emptied.
        """
        return (self.config.task_settings or {}).get("overflow") == "score_zero"

    @property
    def closed_book(self) -> bool:
        """Whether the documents are left out and only the question is asked (QA's ``:closedbook``).

        A model that still answers knew the answer without the context, e.g. from training data.
        """
        return bool((self.config.task_settings or {}).get("closed_book"))

    @property
    def example_mode(self) -> str | None:
        """How the data row's worked ``example`` precedes the preformatted input (VT's ``:v3``).

        RULER's released ``input`` for VT omits the one-shot example, so models below ~1B
        often answer in the wrong format (numbers, prose) instead of naming variables.
        ``None`` leaves it out; ``"random"`` prepends it with its names and value re-drawn
        per instance (see randomize_vt_example); ``"fixed"`` prepends the data's one example
        as it is (``:v3_fixed``, an ablation). Any other value raises ``ValueError``
        rather than run without the example.
        """
        mode = (self.config.task_settings or {}).get("prepend_example")
        if mode not in (None, "random", "random_alt", "fixed"):
            raise ValueError(f"{self.config.name}: unknown prepend_example {mode!r}")
        return mode

    @property
    def cuts_answer(self) -> bool:
        """Whether outputs are scored only up to their first ``Question:`` (VT's ``:v2``).

        Having answered, base models go on writing questions of their own in the prompt's
        ``Question: ... Answer:`` format, naming variables that substring recall credits.
        """
        return (self.config.task_settings or {}).get("answer_cut") == "before_question"

    def strip_thinking_traces(self, responses: Sequence[Response]) -> None:
        """Strip thinking traces, then apply the ``:v2`` scoring rules (idempotent).

        As the base class does, a changed output keeps its text in
        ``metadata["original_text"]``.
        """
        super().strip_thinking_traces(responses)
        for response in responses:
            for output in response.outputs:
                text = output.text or ""
                if self.scores_overflow_zero and output.metadata.get(CONTEXT_CUT_TOKENS_KEY):
                    kept = ""
                elif self.cuts_answer:
                    kept = text.partition("Question:")[0]
                else:
                    continue
                if kept != text:
                    output.metadata.setdefault("original_text", text)
                    output.text = kept

    @property
    def request_type(self) -> RequestType:
        """Return the request type for this task."""
        return super().request_type

    def format_request(self, instance: Instance) -> LMRequest:
        """Format an instance as an LMRequest.

        Args:
            instance: Instance to format

        Returns:
            LMRequest for model inference
        """
        # Use config formatter if provided
        if self.config.formatter is not None:
            if isinstance(self.config.formatter, ChatFormatter):
                prefix = (instance.metadata or {}).get("prepend_text", "")
                if prefix:
                    instance = replace(instance, question=instance.question + "\n" + prefix)
            # For PPL formatters (BPB variant), convert list answers to strings
            if isinstance(self.config.formatter, PPLFormatter) and isinstance(
                instance.gold_answer, list
            ):
                # Create a modified instance with string answer
                instance = Instance(
                    question=instance.question,
                    gold_answer=", ".join(str(a) for a in instance.gold_answer),
                    metadata=instance.metadata,
                )
            request = self.config.formatter.format(instance, self.get_fewshot())
            return self._with_haystack_fit(request, instance)

        # Build prompt: append system template as completion prefix for non-chat format.
        # For base models, the prefix anchors the expected output format.
        prompt = instance.question
        prepend_text = (instance.metadata or {}).get("prepend_text", "")
        if prepend_text:
            prompt = prompt + self.answer_prefix_separator + prepend_text

        return self._with_haystack_fit(
            LMRequest(request_type=self.request_type, prompt=prompt), instance
        )

    def _with_haystack_fit(self, request: LMRequest, instance: Instance) -> LMRequest:
        """Mark the haystack, if any, as a ContextFit with no budget beyond the window."""
        span = (instance.metadata or {}).get("haystack_span")
        if not span:
            return request
        start, end = span
        return replace(request, context_fit=ContextFit(text=instance.question[start:end]))

    def extract_answer(self, output: LMOutput) -> Any:
        """Extract answer from model output.

        For RULER tasks, we don't parse the output - we use the raw text
        for substring matching in the scorer.

        Args:
            output: Model output

        Returns:
            Raw output text
        """
        return output.text


def randomize_vt_example(
    example: str,
    seed: Any,
    avoid_names: Sequence[str] = (),
    avoid_value: str = "",
    name_len: int | None = None,
) -> str:
    """Give a VT worked example new variable names and a new value, drawn per instance.

    The released data stores one example for every row. This re-draws it deterministically
    from ``seed`` (the instance index), keeping its chain and wording: each variable becomes
    random uppercase letters of the same length and the assigned value a random 5-digit
    number, so nothing in the example is constant across instances and a model cannot
    score by copying it. New names never equal ``avoid_names`` (the caller passes every
    variable of the instance) or ``VAR``, and the new value never equals ``avoid_value``.
    An example in an unexpected shape raises ``ValueError``: returning it unchanged would
    give every instance the same example. ``name_len`` gives the new names that many
    letters instead of the old length (the VT prompt ablations).

    This follows current upstream RULER (``randomize_icl``): names re-drawn per instance
    since NVIDIA/RULER c5341b44, and the value since 26ed7bab, whose generator writes 12345
    into the example for ``randomize_icl`` to replace. It is not parity with the released
    data, which predates both and carries one fixed example (value 64886), nor with HELMET,
    which uses that fixed example. Upstream does not check the new names and value against
    the instance's own; this does.
    """
    head, sep, tail = example.rpartition("they are:")
    names = tail.split()
    value = re.search(r"VAR [A-Z]+ = (\d+)", head)
    if not sep or not names or value is None or not all(n.isalpha() and n.isupper() for n in names):
        raise ValueError(f"not a RULER VT worked example: {example[:200]!r}")
    rng = random.Random(f"ruler-vt-example-{seed}")
    taken = {*names, *avoid_names, "VAR"}  # a name "VAR" would garble the chain
    new_names = {}
    for name in names:
        while (new := "".join(rng.choices(string.ascii_uppercase, k=name_len or len(name)))) in taken:
            pass
        taken.add(new)
        new_names[name] = new
    while (new_value := str(rng.randint(10000, 99999))) in (value.group(1), avoid_value):
        pass
    pattern = re.compile(
        r"\b(" + "|".join(map(re.escape, new_names)) + r"|" + value.group(1) + r")\b"
    )
    return pattern.sub(lambda m: new_names.get(m.group(1), new_value), example)


#: RULER's newline stops: the newline character and the byte-level spellings some
#: tokenizers decode it to.
RULER_STOP_SEQUENCES = ("\n", "Ċ", "ĊĊ", "<0x0A>")


def make_ruler_task_class(
    task_name: str,
    task_cfg: dict,
    *,
    base_cls: type[RulerTask] = RulerTask,
    class_prefix: str = "Ruler",
    limit: int | None = 100,
    metrics: tuple[Metric, ...] | None = None,
    primary_metric: Metric | str = "recall",
    stop_sequences: tuple[str, ...] = RULER_STOP_SEQUENCES,
    extra_bases: tuple[type, ...] = (),
    attrs: dict[str, Any] | None = None,
) -> type[RulerTask]:
    """Create a task subclass for a RULER task variant.

    Subclasses carry only class-level attributes (metrics, sampling_params, limit);
    all runtime state is derived from config.name inside RulerTask.__init__.

    Args:
        task_name: Task variant key (e.g., "niah_s_1__4096"), matching a key in
            base_cls's ``_tasks_registry``.
        task_cfg: Task configuration dict (see RULER_TASKS/RULER_PLUS_TASKS).
        base_cls: RulerTask subclass to build on (allows other data sources/prefixes).
        class_prefix: Prefix for the generated class name.
        limit: Number of samples to draw per task/context-size condition.
        metrics: The task's metrics; RULER's recall metric by default.
        primary_metric: The primary metric, or its name.
        stop_sequences: Stops used when the task config sets ``stop_new_line``.
        extra_bases: Classes mixed in ahead of ``base_cls``.
        attrs: Further class attributes.
    """
    if metrics is None:
        # QA tasks use RulerQAScorer which applies HELMET-style normalization
        # (removes articles/punctuation, normalizes whitespace) matching the old
        # framework. All other tasks use the standard SubstringRecallScorer via
        # RecallMetric.
        metrics = (
            (RecallMetric(scorer=RulerQAScorer),) if task_cfg["tag"] == "qa" else (RecallMetric(),)
        )
    return type(
        f"{class_prefix}_{task_name}",
        (*extra_bases, base_cls),
        {
            "__module__": base_cls.__module__,
            "metrics": metrics,
            "primary_metric": primary_metric,
            "sampling_params": SamplingParams(
                temperature=0.0,
                top_p=1.0,
                max_tokens=task_cfg.get("max_gen_toks", 50),
                stop_sequences=stop_sequences if task_cfg.get("stop_new_line", False) else None,
            ),
            "limit": limit,
            **(attrs or {}),
        },
    )


#: `:v2`: a prompt too long for the model's window scores 0 instead of failing its batch.
RULER_V2_TASK_SETTINGS = {"overflow": "score_zero"}

#: `:v2` generation budgets by task type: VT answers that restate the chain need ~60 tokens.
RULER_V2_MAX_GEN_TOKS = {"vt": 100}

#: Task types whose `:v2` outputs are scored only up to their first `Question:`.
RULER_V2_ANSWER_CUT = ("vt",)

#: QA's closing instruction; `:closedbook` keeps the prompt from here on, minus the documents.
CLOSED_BOOK_INSTRUCTION = "Answer the question based on the given documents."

#: Task types with a `:closedbook`: `:v2` with the documents left out.
RULER_CLOSED_BOOK = ("qa_1", "qa_2")

#: Task types with a `:nogold`: `:v2` with the instance's gold documents removed (an
#: ablation: does the score come from the gold documents?); see ruler_ablations.qa_drop_gold.
RULER_NO_GOLD = ("qa_1", "qa_2")

#: Task types with a `:v3`: `:v2` plus the data row's worked example before the input,
#: re-drawn per instance (`:v3_fixed`: the data's one example, kept for an ablation).
RULER_V3_PREPEND_EXAMPLE = ("vt",)

# Dynamically register all RULER tasks
for _task_name, _task_config in RULER_TASKS.items():
    _cls = make_ruler_task_class(_task_name, _task_config)
    # Inject into module globals so pickle can find the class by name
    globals()[_cls.__name__] = _cls
    register(f"ruler_{_task_name}")(_cls)
    # `:chat` serves the same preformatted RULER input (it already ends with the answer prefix)
    # as one user turn through the model's chat template, for chat models judged in their
    # serving format. Sampling, scoring and items are unchanged, so a `:chat` cell pairs
    # item-for-item with the completion cell on the same checkpoint.
    register_variant(
        f"ruler_{_task_name}", "chat", formatter=ChatFormatter(user_template="{question}")
    )
    # `:v2`: see RULER_V2_TASK_SETTINGS, RULER_V2_MAX_GEN_TOKS and RULER_V2_ANSWER_CUT.
    _v2_type = _task_name.rsplit("__", 1)[0]
    _v2_budget = RULER_V2_MAX_GEN_TOKS.get(_v2_type)
    _v2_settings = {
        **RULER_V2_TASK_SETTINGS,
        **({"answer_cut": "before_question"} if _v2_type in RULER_V2_ANSWER_CUT else {}),
    }
    _v2_sampling = (
        {"sampling_params": replace(vars(_cls)["sampling_params"], max_tokens=_v2_budget)}
        if _v2_budget is not None
        else {}
    )
    register_variant(f"ruler_{_task_name}", "v2", task_settings=_v2_settings, **_v2_sampling)
    # `:v3` (VT only): `:v2` with the worked example restored, see RULER_V3_PREPEND_EXAMPLE.
    if _v2_type in RULER_V3_PREPEND_EXAMPLE:
        register_variant(
            f"ruler_{_task_name}",
            "v3",
            task_settings={**_v2_settings, "prepend_example": "random"},
            **_v2_sampling,
        )
        register_variant(
            f"ruler_{_task_name}",
            "v3_fixed",
            task_settings={**_v2_settings, "prepend_example": "fixed"},
            **_v2_sampling,
        )
    # Worked-example copying (ablation; see ruler_ablations.ExampleCopyScorer): each instance
    # after example A and after example B, scored for recall and for the example's answer.
    _copy_metrics = (RecallMetric(), RecallMetric(name="example_copy", scorer=ExampleCopyScorer))
    if _v2_type == "vt":
        for _variant, _mode in (("v3_copy", "random"), ("v3_copy_alt", "random_alt")):
            register_variant(
                f"ruler_{_task_name}",
                _variant,
                task_settings={**_v2_settings, "prepend_example": _mode},
                metrics=_copy_metrics,
                **_v2_sampling,
            )
    if _v2_type == "cwe":
        for _variant, _mode in (("copy", "own"), ("copy_alt", "swap")):
            register_variant(
                f"ruler_{_task_name}",
                _variant,
                task_settings={**_v2_settings, "cwe_example": _mode},
                metrics=_copy_metrics,
                **_v2_sampling,
            )
    # FWE and VT prompt ablations (scaling-ladders #106, #107), on top of `:v2`; see
    # ruler_ablations. Ablations only, not paper numbers.
    if _v2_type == "fwe":
        for _variant in fwe_variants(int(_task_name.rsplit("__", 1)[1])):
            register_variant(
                f"ruler_{_task_name}",
                _variant,
                task_settings={**_v2_settings, "fwe_ablation": _variant},
                **_v2_sampling,
            )
    if _v2_type == "vt":
        for _variant in VT_VARIANTS:
            register_variant(
                f"ruler_{_task_name}",
                _variant,
                task_settings={**_v2_settings, "vt_ablation": _variant},
                **_v2_sampling,
            )
        # Tracking ablations on top of `:v3`, see ruler_ablations.VT_TRACK_VARIANTS. Recall
        # stays the primary metric; distractor recall and exact set tell tracking from listing.
        for _variant in VT_TRACK_VARIANTS:
            register_variant(
                f"ruler_{_task_name}",
                _variant,
                task_settings={**_v2_settings, "prepend_example": "random", "vt_track": _variant},
                metrics=(
                    RecallMetric(),
                    RecallMetric(name="vt_distractor_recall", scorer=VTDistractorScorer),
                    RecallMetric(name="vt_exact_set", scorer=VTExactSetScorer),
                ),
                **_v2_sampling,
            )
    # `:closedbook` (QA only): `:v2` with the documents left out, see RULER_CLOSED_BOOK.
    if _v2_type in RULER_CLOSED_BOOK:
        register_variant(
            f"ruler_{_task_name}",
            "closedbook",
            task_settings={**_v2_settings, "closed_book": True},
            **_v2_sampling,
        )
    # `:nogold` (QA only): `:v2` without the gold documents, see RULER_NO_GOLD.
    if _v2_type in RULER_NO_GOLD:
        register_variant(
            f"ruler_{_task_name}",
            "nogold",
            task_settings={**_v2_settings, "drop_gold": True},
            **_v2_sampling,
        )
