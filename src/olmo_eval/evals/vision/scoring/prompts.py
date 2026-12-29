"""mm_olmo's "model prompt" (``_mp``) pointing prompts.

The ``_mp`` pointing datasets hand the model a bare ``label`` rather than a
pre-built question, and mm_olmo's ``DataFormatter`` turns that label into the
prompt. Two independent settings from the checkpoint's own config decide the
result:

``prompt_templates``
    ``"none"`` uses the lowercased label verbatim. ``"uber_model_v2"`` lowercases
    the label half the time and wraps it in one of :data:`POINTING_TEMPLATES`.

``system_prompt``
    ``"demo_or_style_v2"``/``"v3"`` add nothing. ``"style_and_length"``/``"_v2"``
    prefix the style name.

Template choice is seeded from the example's index in the dataset, so prompts are
reproducible but differ per example. Instruction-tuned checkpoints were trained on
the templated form and pretrain checkpoints on the terse prefixed form, so the
setting has to follow the checkpoint rather than the task.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

#: mm_olmo's ``GENERAL_PROMPTS_V1["pointing"]``. Two entries are identical, which
#: doubles their sampling weight; keep them.
POINTING_TEMPLATES: tuple[str, ...] = (
    "Point to {label}\nPlease say 'There are none.' if it is not in the image.",
    'Point to all occurrences of "{label}"',
    "Point to any {label} in the image",
    "Point to any {label} in the image.",
    "Point: Where are the {label}",
    "Show me where the {label} are",
    "Can you show me where the {label} are?",
    "Show me where the {label} are",
    "Show me where a {label} is",
    "Show me where a {label} is.",
    "If there are any {label} in the image? Show me where they are.",
    "Where are the {label}?",
    "Generate a list of points showing where the {label} are.",
    'Find the "{label}".',
    'Find a "{label}".',
    "Locate all {label}.",
    "Locate an {label}.",
    "Locate a {label}.",
    "Locate every {label}.",
    "Locate {label}.",
    "Locate the {label}.",
    "Object: {label}\nInstruction: Point to the object.",
    "find {label}",
    "find {label}.",
    "Point to every {label}",
    "find any {label} in the picture",
    "Find the {label}",
    "Find any {label}",
    "Point to a {label}",
    "Point to an {label}",
    "Look for {label} in the image and show me where they are.",
    "Help me find an object in the image by pointing to them.\nObject: {label}.",
    "I am looking for {label}, where can they be found in the image?",
    "Can you see any {label} in the image? Point to them.",
    "Point out each {label} in the image.",
    "Point out every {label} in the image.",
    "Point to the {label} in the image.",
    "Locate each {label} in the image.",
    "Can you point out all {label} in this image?",
    "Please find {label} and show me where they are.",
    "If there are any {label} present, indicate their positions.",
    "If there is a {label} present, indicate its positions.",
    "show me all visible {label}",
)

#: The eval dataloader seed and index multiplier mm_olmo derives per-example RNG from.
EVAL_DATA_SEED = 691203
_SEED_MULTIPLIER = 195172

_TEMPLATED_STYLES = ("uber_model", "uber_model_v2")
NO_PREFIX_STYLES = ("demo_or_style_v2", "demo_or_style_v3")
STYLE_PREFIX_STYLES = ("style_and_length", "style_and_length_v2")

#: The formatter's style name for these tasks, used as the system prefix.
POINTING_STYLE = "pointing"
#: The formatter's style name for the counting benchmarks (PixMo-Count, CountBenchQA).
POINT_COUNT_STYLE = "point_count"


def pointing_rng(index: int) -> np.random.RandomState:
    """RNG for the example at ``index``, matching mm_olmo's per-example seeding."""
    import numpy as np

    return np.random.RandomState((EVAL_DATA_SEED * _SEED_MULTIPLIER + index) % (2**32 - 1))


def system_prefix(system_prompt: str, style: str = POINTING_STYLE) -> str:
    """Prefix that ``system_prompt`` puts in front of a question of ``style``.

    mm_olmo's ``DataFormatter`` prefixes ``"<style>:"`` for the pointing/counting style
    family under ``style_and_length``/``_v2`` and adds nothing under ``demo_or_style_v*``
    (``olmo/data/data_formatter.py``). It keys off the *style*, not off whether the
    benchmark supplied a ready-made question, so the pre-built-question benchmarks need the
    prefix just as much as the ``_mp`` ones.
    """
    if system_prompt in NO_PREFIX_STYLES:
        return ""
    if system_prompt in STYLE_PREFIX_STYLES:
        return f"{style}:"
    raise ValueError(
        f"Unsupported system_prompt {system_prompt!r} for {style}; "
        f"expected one of {NO_PREFIX_STYLES + STYLE_PREFIX_STYLES}"
    )


def apply_style_prefix(question: str, system_prompt: str, style: str) -> str:
    """Return ``question`` with the family's ``"<style>:"`` prefix, if the family adds one."""
    prefix = system_prefix(system_prompt, style)
    if not prefix:
        return question
    return f"{prefix} {question}" if question else prefix


def build_pointing_prompt(
    label: str,
    index: int,
    *,
    prompt_templates: str = "uber_model_v2",
    system_prompt: str = "demo_or_style_v2",
) -> str:
    """Render the prompt mm_olmo would send for ``label`` at dataset position ``index``.

    :param index: Position in the dataset build order. Template choice is seeded
        from it, so the order has to match mm_olmo's or every prompt shifts.
    """
    if prompt_templates == "none":
        question = label.lower()
    elif prompt_templates in _TEMPLATED_STYLES:
        rng = pointing_rng(index)
        text = label.lower() if rng.random() > 0.5 else label
        template = POINTING_TEMPLATES[rng.randint(0, len(POINTING_TEMPLATES))]
        # mm_olmo's `apply_keywords` splits on the placeholder, replacing only the first.
        question = template.replace("{label}", text, 1)
    else:
        raise ValueError(
            f"Unsupported prompt_templates {prompt_templates!r} for pointing; "
            f"expected 'none' or one of {_TEMPLATED_STYLES}"
        )

    prefix = system_prefix(system_prompt)
    if prefix:
        return f"{prefix} {question}" if question else prefix
    return question


# ---------------------------------------------------------------------------
# Qwen prompt family (``-o prompt_templates=qwen``)
# ---------------------------------------------------------------------------

#: ``prompt_templates`` value selecting Qwen's own prompts and answer formats, for evaluating
#: Qwen3.5-family VL checkpoints as baselines.
QWEN_PROMPT_FAMILY = "qwen"

#: ``prompt_templates`` for Gemma 4 baselines: Qwen's caption and counting questions, and
#: Gemma's documented detection prompt for pointing (see :func:`baseline_pointing_prompt`).
GEMMA_PROMPT_FAMILY = "gemma"

#: ``prompt_templates`` for Nemotron Nano Omni baselines. NVIDIA documents no grounding prompt or
#: output format, so it gets the Qwen prompts unchanged.
NEMOTRON_PROMPT_FAMILY = "nemotron"

#: ``prompt_templates`` for Muse Glimmer baselines. Meta documents no grounding prompt or output
#: format (model card, GETTING_STARTED, muse-inference README), so it gets the Qwen prompts
#: unchanged.
MUSE_PROMPT_FAMILY = "muse"
#: ``prompt_templates`` for Inkling 2 Mini baselines. Thinking Machines documents no grounding
#: prompt or coordinate format (model card, HF blog), so it gets the Qwen prompts unchanged.
INKLING2_PROMPT_FAMILY = "inkling"
#: ``prompt_templates`` for MiniCPM-V 4.7 baselines. OpenBMB documents only single-region box
#: grounding ("Please provide the bounding box coordinate of the region this sentence describes:
#: <ref>...</ref>", answered ``\boxed{[x1, y1, x2, y2]}`` on a 0-1000 grid; MiniCPM-V CookBook
#: ``minicpm-v4_7_grounding.md``), which cannot ask for every instance, so it gets the Qwen
#: prompts; its ``\boxed`` / ``<box>`` answers are also read (box centers, 0-1000).
MINICPM_V_PROMPT_FAMILY = "minicpm"
#: ``prompt_templates`` for Mistral Small 4 baselines. Mistral documents no grounding prompt or
#: coordinate format (model card, chat template), so it gets the Qwen prompts unchanged.
MISTRAL_PROMPT_FAMILY = "mistral"

#: Third-party baseline families: plain-language prompts, answers parsed with
#: :func:`~olmo_eval.evals.vision.scoring.count_parsing.parse_qwen_count` and
#: :func:`~olmo_eval.evals.vision.scoring.count_parsing.extract_qwen_points`.
BASELINE_PROMPT_FAMILIES = (
    QWEN_PROMPT_FAMILY,
    GEMMA_PROMPT_FAMILY,
    NEMOTRON_PROMPT_FAMILY,
    MUSE_PROMPT_FAMILY,
    INKLING2_PROMPT_FAMILY,
    MINICPM_V_PROMPT_FAMILY,
    MISTRAL_PROMPT_FAMILY,
)

#: ``Instance.metadata`` key recording the answer format a task asked for, read by the scorers.
ANSWER_FORMAT_KEY = "answer_format"
#: ``Instance.metadata`` key set on the image-QA instances of a baseline run (not on the stage-1
#: pointing / counting / caption / OCR tasks): an answer whose reasoning never finished is blanked
#: before scoring there.
BASELINE_IMAGE_QA_KEY = "baseline_image_qa"
#: ``LMOutput.metadata`` key a reasoning provider sets to ``False`` when the generation budget ran
#: out before the reasoning block closed.
FINISHED_THINKING_KEY = "finished_thinking"
#: Task metric: the share of responses whose reasoning did not finish.
UNFINISHED_THINKING_METRIC = "unfinished_thinking_rate"


def qwen_pointing_prompt(label: str) -> str:
    """Qwen's multi-instance point grounding prompt for ``label``.

    The wording of the "Locate every ... with points" example in Qwen3-VL's
    ``cookbooks/2d_grounding.ipynb``; the answer is a JSON list of ``{"point_2d": [x, y]}``
    entries on a 0-1000 grid (see :func:`~olmo_eval.evals.vision.scoring.count_parsing.
    extract_qwen_points`).
    """
    return (
        f"Locate every {label} in the image with points, report their point coordinates in "
        f'JSON format like this: {{"point_2d": [x, y], "label": "{label}"}}'
    )


def baseline_pointing_prompt(family: str, label: str) -> str:
    """The pointing prompt for a :data:`BASELINE_PROMPT_FAMILIES` family.

    Gemma 4 documents no pointing prompt, only detection ("detect person and car, output only
    ```json", gemma.ai image capabilities page), answered as a JSON list of
    ``{"box_2d": [y_min, x_min, y_max, x_max], "label": ...}`` on a 0-1000 grid; each box is
    scored by its center. Qwen, Nemotron, Inkling, MiniCPM-V and Mistral get
    :func:`qwen_pointing_prompt`.
    """
    if family == GEMMA_PROMPT_FAMILY:
        return f"detect {label}, output only ```json"
    return qwen_pointing_prompt(label)


def qwen_count_prompt(label: str) -> str:
    """A plain counting question, answered in Qwen's own words (parsed by ``parse_qwen_count``)."""
    return f"How many {label} are there in the image?"


#: The dense-caption instruction for Qwen checkpoints.
QWEN_CAPTION_PROMPT = "Describe this image in detail."


# ---------------------------------------------------------------------------
# Baseline families on the image-QA ("SFT") benchmarks
# ---------------------------------------------------------------------------

#: The short-answer instruction lmms-eval and VLMEvalKit append (DocVQA, InfoVQA, ChartQA,
#: TextVQA, VQAv2, MMMU open questions), which is how vendors report these benchmarks.
BASELINE_SHORT_ANSWER_INSTRUCTION = "Answer the question using a single word or phrase."
#: The multiple-choice instruction of the same harnesses (AI2D, MMMU, MuirBench, ...).
BASELINE_MC_INSTRUCTION = "Answer with the option's letter from the given choices directly."


def is_baseline_family(family: str | None) -> bool:
    """Whether ``family`` (a ``prompt_templates`` value) is a third-party baseline family."""
    return family in BASELINE_PROMPT_FAMILIES


def baseline_short_answer_prompt(question: str) -> str:
    """``question`` with no style tag, followed by the standard short-answer instruction."""
    return f"{question.strip()}\n{BASELINE_SHORT_ANSWER_INSTRUCTION}"


def baseline_mc_prompt(question: str, options: list[str]) -> str:
    """``question``, its options as ``A. ...`` lines, then the standard letter instruction."""
    lines = [f"{chr(ord('A') + i)}. {option}" for i, option in enumerate(options)]
    return "\n".join([question.strip(), *lines, BASELINE_MC_INSTRUCTION])
