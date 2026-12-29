"""Baseline prompt families (``-o prompt_templates=qwen|gemma|...``) on the image-QA benchmarks.

Under a baseline family the 13 "SFT" image-QA tasks send the plain question with the
community-standard answer instruction (no Molmo style tag) and reduce the model's answer to a
letter / short phrase before the unchanged scorers. The default family is pinned here too: its
prompts and scoring must not move.

No benchmark data is read: each task builds its instances from a tiny synthetic dataset shaped
like the real one.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

import olmo_eval.evals  # noqa: F401  (registration side effect)
from olmo_eval.common.types import Instance, LMOutput
from olmo_eval.evals.tasks.common.registry import get_task
from olmo_eval.evals.vision.scoring.answer_extraction import (
    extract_mc_letter,
    extract_short_answer,
)
from olmo_eval.evals.vision.scoring.image_qa import (
    Ai2dScorer,
    AnlsScorer,
    EmScorer,
    MmmuScorer,
    RealWorldQaScorer,
    RelaxedCorrectnessScorer,
    ScifiRelaxedScorer,
    VqaScoreScorer,
)
from olmo_eval.evals.vision.scoring.mmmu_pro import MmmuProScorer
from olmo_eval.evals.vision.scoring.multi_image import MultiImageMcScorer
from olmo_eval.evals.vision.scoring.prompts import (
    ANSWER_FORMAT_KEY,
    BASELINE_PROMPT_FAMILIES,
)

datasets = pytest.importorskip("datasets")
Image = pytest.importorskip("PIL.Image")

SHORT = "Answer the question using a single word or phrase."
MC = "Answer with the option's letter from the given choices directly."
RWQA_MC = "Please answer directly with only the letter of the correct option and nothing else."
RWQA_SHORT = "Please answer directly with a single word or number."
BLINK_PROMPT = (
    "How many people are wearing glasses?\nSelect from the following choices.\n(A) 3\n(B) 2\n"
)
MMMU_PRO_STANDARD = "Answer with the option letter from the given choices directly."
MMMU_PRO_VISION = (
    "Answer with the option letter from the given choices directly. The last line of your "
    "response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER "
    "is one of options."
)

SFT_TASKS = (
    "chart_qa",
    "doc_qa",
    "info_qa",
    "text_vqa",
    "vqa2",
    "ai2d",
    "countbench_qa",
    "real_world_qa",
    "mmmu",
    "muir_bench",
    "mmiu",
    "blink",
    "mmmu_pro",
)

#: task -> (default-family prompts, baseline-family prompts), in instance order.
EXPECTED: dict[str, tuple[list[str], list[str]]] = {
    "chart_qa": (
        ["chart_qa: What is the peak?", "chart_qa: Which bar is tallest?"],
        [f"What is the peak?\n{SHORT}", f"Which bar is tallest?\n{SHORT}"],
    ),
    "doc_qa": (["doc_qa: What is the date?"], [f"What is the date?\n{SHORT}"]),
    "info_qa": (["info_qa: Which platform leads?"], [f"Which platform leads?\n{SHORT}"]),
    "text_vqa": (["text_vqa: what brand is this?"], [f"what brand is this?\n{SHORT}"]),
    "vqa2": (["vqa2: What color is the bus?"], [f"What color is the bus?\n{SHORT}"]),
    "ai2d": (
        [
            "What forms igneous rock?\nOnly return the correct answer option.\n"
            "A. Uplift\nB. Cooling\nC. Erosion\nD. Melting",
            "What letter is magma?\nOnly return the correct answer option.\nB\nD\nA\nC",
        ],
        [
            f"What forms igneous rock?\nA. Uplift\nB. Cooling\nC. Erosion\nD. Melting\n{MC}",
            f"What letter is magma?\nA. B\nB. D\nC. A\nD. C\n{MC}",
        ],
    ),
    "countbench_qa": (
        ["How many headsets are there in the image?"],
        ["How many headsets are there in the image?"],
    ),
    "real_world_qa": (
        [f"Which is smallest?\nA. Left\nB. Right\n{RWQA_MC}", "vqa2: Is the light green?"],
        [f"Which is smallest?\nA. Left\nB. Right\n{RWQA_MC}", f"Is the light green?\n{RWQA_SHORT}"],
    ),
    "mmmu": (
        [
            "<image 1> What is the unit cost?\nOnly return the correct answer option.\n"
            "A. $6\nB. $7\nC. $8",
            "vqa2: Compute the deflection in <image 1>.",
        ],
        [
            f"<image 1> What is the unit cost?\nA. $6\nB. $7\nC. $8\n{MC}",
            f"Compute the deflection in <image 1>.\n{SHORT}",
        ],
    ),
    "muir_bench": (
        [
            "Which map matches Image 1?\nOnly return the correct answer option.\n"
            "A. None of the choices provided\nB. Image 2"
        ],
        [f"Which map matches Image 1?\nA. None of the choices provided\nB. Image 2\n{MC}"],
    ),
    "mmiu": (
        [
            "Which image is a real photograph?\nOnly return the correct answer option.\n"
            "A. the first image\nB. the second image"
        ],
        [f"Which image is a real photograph?\nA. the first image\nB. the second image\n{MC}"],
    ),
    "blink": ([BLINK_PROMPT] * 14, [f"{BLINK_PROMPT.rstrip()}\n{MC}"] * 14),
    "mmmu_pro": (
        [
            f"Compare <image> with the plot.\nA. <image>\nB. same\n{MMMU_PRO_STANDARD}",
            f"Compare <image> with the plot.\nA. <image>\nB. same\n{MMMU_PRO_STANDARD}",
            MMMU_PRO_VISION,
        ],
        [
            f"Compare <image 2> with the plot.\nA. <image 1>\nB. same\n{MMMU_PRO_STANDARD}",
            f"Compare <image 2> with the plot.\nA. <image 1>\nB. same\n{MMMU_PRO_STANDARD}",
            MMMU_PRO_VISION,
        ],
    ),
}


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def _img() -> Any:
    return Image.new("RGB", (4, 4))


def _image_columns(n: int, present: int) -> dict[str, list[Any]]:
    return {f"image_{i}": [_img() if i <= present else None] for i in range(1, n + 1)}


def _dataset(columns: dict[str, list[Any]], image_columns: tuple[str, ...] = ()) -> Any:
    plain = {k: v for k, v in columns.items() if k not in image_columns}
    features = datasets.Dataset.from_dict(plain).features.copy()
    for name in image_columns:
        features[name] = datasets.Image()
    return datasets.Dataset.from_dict(columns, features=features)


def _ai2d() -> Any:
    return datasets.DatasetDict(
        {
            "validation": _dataset(
                {
                    "question": ["What forms igneous rock?", "What letter is magma?"],
                    "answer_texts": [
                        ["Uplift", "Cooling", "Erosion", "Melting"],
                        ["b", "d", "a", "c"],
                    ],
                    "correct_answer": [1, 2],
                    "abc_label": [False, True],
                    "option_is_abc": [[False] * 4, [True] * 4],
                    "has_transparent_box": [False, True],
                    "question_id": ["q0", "q1"],
                    "image_id": ["i0", "i1"],
                    "image": [_img(), _img()],
                },
                ("image",),
            )
        }
    )


def _countbench() -> Any:
    return _dataset(
        {
            "question": ["How many headsets are there in the image?"],
            "count": [10],
            "example_id": ["c0"],
            "image_url": ["http://x/y.jpg"],
            "image": [_img()],
        },
        ("image",),
    )


def _muir_bench() -> Any:
    ds = datasets.Dataset.from_dict(
        {
            "question": ["Which map matches <image>?"],
            "options": [["None of the choices provided", "<image>"]],
            "answer": ["B"],
            "idx": ["m0"],
            "task": ["Counting"],
            "image_relation": ["r"],
            "image_type": ["t"],
            "counterpart_idx": ["m1"],
            "image_list": [[_img(), _img()]],
        },
        features=datasets.Features(
            {
                "question": datasets.Value("string"),
                "options": [datasets.Value("string")],
                "answer": datasets.Value("string"),
                "idx": datasets.Value("string"),
                "task": datasets.Value("string"),
                "image_relation": datasets.Value("string"),
                "image_type": datasets.Value("string"),
                "counterpart_idx": datasets.Value("string"),
                "image_list": [datasets.Image()],
            }
        ),
    )
    return datasets.DatasetDict({"test": ds})


def _real_world_qa() -> Any:
    return _dataset(
        {
            "question": [
                f"Which is smallest?\nA. Left\nB. Right\n{RWQA_MC}",
                f"Is the light green?\n{RWQA_SHORT}",
            ],
            "answer": ["B", "Yes"],
            "image": [_img(), _img()],
        },
        ("image",),
    )


def _mmmu() -> Any:
    columns = {
        "id": ["v0", "v1"],
        "question": ["<image 1> What is the unit cost?", "Compute the deflection in <image 1>."],
        "options": ["['$6', '$7', '$8']", "[]"],
        "answer": ["B", "1.06"],
        "question_type": ["multiple-choice", "open"],
    }
    images = {f"image_{i}": [_img() if i == 1 else None] * 2 for i in range(1, 8)}
    return _dataset({**columns, **images}, tuple(images))


def _mmiu() -> Any:
    return datasets.Dataset.from_dict(
        {
            "question": ["Which image is a real photograph?"],
            "options": ["A: the first image\nB: the second image"],
            "output": ["B"],
            "input_image_path": [["./2D-spatial/t/a.jpg", "./2D-spatial/t/b.jpg"]],
            "task": ["t"],
            "context": ["Select from the following choices."],
            "visual_input_component": ["v"],
            "source": ["s"],
        }
    )


def _blink() -> Any:
    columns = {
        "prompt": [BLINK_PROMPT],
        "answer": ["(B)"],
        "choices": [["3", "2"]],
        "idx": ["b0"],
        "sub_task": ["Counting"],
    }
    images = _image_columns(4, present=1)
    return _dataset({**columns, **images}, tuple(images))


def _mmmu_pro(config: str) -> Any:
    columns = {
        "id": ["p0"],
        "options": ["['<image 1>', 'same']"],
        "answer": ["B"],
        "subject": ["Math"],
    }
    if config == "vision":
        return _dataset({**columns, "image": [_img()]}, ("image",))
    images = _image_columns(7, present=2)
    question = {"question": ["Compare <image 2> with the plot."]}
    return _dataset({**columns, **question, **images}, tuple(images))


def _load_dataset(path: str, name: str | None = None, **kwargs: Any) -> Any:
    if path == "xai-org/RealworldQA":
        return _real_world_qa()
    if path == "MMMU/MMMU":
        # One subject carries the two rows; the other 29 are empty with the same schema.
        return _mmmu() if name == "Accounting" else _mmmu().select([])
    if path == "FanqingM/MMIU-Benchmark":
        return _mmiu()
    if path == "BLINK-Benchmark/BLINK":
        return _blink()
    if path == "MMMU/MMMU_Pro":
        return _mmmu_pro(str(name))
    raise AssertionError(f"unexpected dataset {path}")


def _load_from_disk(path: str, **kwargs: Any) -> Any:
    for suffix, build in (
        ("ai2d", _ai2d),
        ("countbench_qa", _countbench),
        ("muir_bench", _muir_bench),
    ):
        if str(path).endswith(suffix):
            return build()
    raise AssertionError(f"unexpected dataset {path}")


@pytest.fixture
def sft_data(tmp_path, monkeypatch):
    """A synthetic data root + in-memory datasets covering all 13 tasks."""
    root = tmp_path / "torch_datasets"
    files: dict[str, Any] = {
        "chartqa/val/val_human.json": [
            {"query": "What is the peak?", "label": "5", "imgname": "a"}
        ],
        "chartqa/val/val_augmented.json": [
            {"query": "Which bar is tallest?", "label": "Red", "imgname": "b"}
        ],
        "docqa/val_v1.0_withQT.json": {
            "data": [
                {
                    "question": "What is the date?",
                    "answers": ["1975"],
                    "questionId": 1,
                    "docId": 2,
                    "image": "documents/x.png",
                }
            ]
        },
        "info_qa/infographicsVQA_val_v1.0_withQT.json": {
            "data": [
                {
                    "question": "Which platform leads?",
                    "answers": ["pinterest"],
                    "questionId": 3,
                    "image_local_name": "x.jpeg",
                }
            ]
        },
        "text_vqa/TextVQA_0.5.1_val.json": {
            "data": [
                {
                    "question": "what brand is this?",
                    "answers": ["nikon"] * 10,
                    "question_id": 4,
                    "image_id": "abc",
                    "set_name": "val",
                }
            ]
        },
        "vqa2/molmo_val.json": [
            {
                "image": str(root / "vqa2" / "val2014" / "COCO_val2014_000000000001.jpg"),
                "image_id": 1,
                "messages": [
                    {
                        "question": "What color is the bus?",
                        "answers": ["red"] * 10,
                        "question_id": 5,
                    }
                ],
            }
        ],
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
    monkeypatch.setenv("MOLMO_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(datasets, "load_dataset", _load_dataset)
    monkeypatch.setattr(datasets, "load_from_disk", _load_from_disk)


def _questions(task_name: str, family: str | None) -> list[str]:
    task = get_task(task_name, {"prompt_templates": family} if family else None)
    return [instance.question for instance in task.instances]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", SFT_TASKS)
def test_default_prompts_are_unchanged(sft_data, task_name: str):
    """Molmo/OLMo checkpoints keep their style tags and Molmo multiple-choice formatting."""
    task = get_task(task_name)
    instances = list(task.instances)
    assert [i.question for i in instances] == EXPECTED[task_name][0]
    assert all(ANSWER_FORMAT_KEY not in i.metadata for i in instances)
    assert all("shown_options" not in i.metadata for i in instances)


@pytest.mark.parametrize("task_name", SFT_TASKS)
def test_baseline_prompts(sft_data, task_name: str):
    task = get_task(task_name, {"prompt_templates": "qwen"})
    instances = list(task.instances)
    assert [i.question for i in instances] == EXPECTED[task_name][1]
    assert all(i.metadata[ANSWER_FORMAT_KEY] == "qwen" for i in instances)


@pytest.mark.parametrize("task_name", SFT_TASKS)
@pytest.mark.parametrize("family", BASELINE_PROMPT_FAMILIES)
def test_every_baseline_family_is_accepted_and_shares_the_prompts(
    sft_data, task_name: str, family: str
):
    assert _questions(task_name, family) == EXPECTED[task_name][1]


@pytest.mark.parametrize("task_name", SFT_TASKS)
def test_baseline_prompts_carry_no_molmo_formatting(sft_data, task_name: str):
    for question in _questions(task_name, "gemma"):
        assert "Only return the correct answer option." not in question
        assert not question.startswith(
            ("chart_qa:", "doc_qa:", "info_qa:", "text_vqa:", "vqa2:", "point_count:")
        )


def test_countbench_baseline_ignores_the_molmo_style_prefix(sft_data):
    config = {"prompt_templates": "qwen", "system_prompt_style": "style_and_length_v2"}
    task = get_task("countbench_qa", config)
    assert [i.question for i in task.instances] == EXPECTED["countbench_qa"][1]
    molmo = get_task("countbench_qa", {"system_prompt_style": "style_and_length_v2"})
    assert [i.question for i in molmo.instances] == [
        "point_count: How many headsets are there in the image?"
    ]


def test_ai2d_baseline_always_letters_the_options(sft_data):
    """The diagram-letter questions get ``A. B`` lines and a letter gold, like lmms-eval."""
    default = list(get_task("ai2d").instances)
    baseline = list(get_task("ai2d", {"prompt_templates": "qwen"}).instances)
    assert [i.gold_answer for i in default] == ["B", "A"]  # option text for the no-letter form
    assert [i.gold_answer for i in baseline] == ["B", "C"]  # option letter
    assert baseline[1].metadata["option_names"] == "ABCD"
    assert baseline[1].metadata["shown_options"] == ["B", "D", "A", "C"]
    assert default[1].metadata["option_names"] == ["B", "D", "A", "C"]


def test_mmmu_pro_baseline_attaches_each_image_once_in_numbered_order(sft_data):
    """``<image 2>`` then ``<image 1>``: default follows appearance, baseline the numbering."""
    default = get_task("mmmu_pro")
    baseline = get_task("mmmu_pro", {"prompt_templates": "qwen"})
    for task in (default, baseline):
        standard = next(iter(task.instances))
        assert len(task.format_request(standard).images) == 2
    assert next(iter(default.instances)).question.count("<image>") == 2
    assert "<image>" not in next(iter(baseline.instances)).question


@pytest.mark.parametrize("task_name", SFT_TASKS)
def test_baseline_token_budget_has_a_floor(sft_data, task_name: str):
    default = get_task(task_name)
    baseline = get_task(task_name, {"prompt_templates": "mistral"})
    default_instance = next(iter(default.instances))
    baseline_instance = next(iter(baseline.instances))
    own = default.config.sampling_params.max_tokens
    assert default.get_sampling_params(default_instance).max_tokens == own
    assert baseline.get_sampling_params(baseline_instance).max_tokens == max(own, 64)
    # The configured budget (and so the task hash) is not rewritten.
    assert baseline.config.sampling_params.max_tokens == own


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

ANIMALS = ["dog", "cat", "bird", "fish"]


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("B", "B"),
        ("b", "B"),
        ("B.", "B"),
        ("(B)", "B"),
        ("**B**", "B"),
        ("**B.**", "B"),
        ("Answer: B", "B"),
        ("**Answer:** B", "B"),
        ("**Answer**: (B)", "B"),
        ("The answer is B", "B"),
        ("The answer is (C) because the bird is on the branch, unlike (A) and (B).", "C"),
        ("The correct option is **D**.", "D"),
        ("B) cat", "B"),
        ("B. cat", "B"),
        ("(B) cat", "B"),
        ("B: cat", "B"),
        ("**B. cat**", "B"),
        ("cat", "B"),
        ("Cat.", "B"),
        ("The animal in the picture is a cat.", "B"),
        ("Answer: cat", "B"),
        ("Looking at the image, option A shows a dog.\n\nFinal answer: C", "C"),
        ("After comparing the options, I would go with (D).", "D"),
        ("A is wrong and B is wrong.\n**Answer: C**", "C"),
    ],
)
def test_mc_letter_extraction(answer: str, letter: str):
    assert extract_mc_letter(answer, ANIMALS) == letter


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "   ",
        "I cannot tell from the image.",
        "A dog and a cat are both visible.",  # leading article, two options named
        "E",  # not one of the four letters
        "It is either (A) or (B).",
    ],
)
def test_mc_letter_extraction_declines_when_unsure(answer: str):
    assert extract_mc_letter(answer, ANIMALS) is None


def test_mc_letter_extraction_edge_cases():
    # A leading article is a letter only when the rest is that option's own text.
    assert extract_mc_letter("A dog", ANIMALS) == "A"
    assert extract_mc_letter("A fish", ANIMALS) == "D"
    # An option inside a longer option does not make the match ambiguous.
    assert extract_mc_letter("It matches image 2 best", ["image", "image 2"]) == "B"
    # Ten options (MMMU-Pro): "I" is a letter, but not as a pronoun.
    ten = [f"option text {i}" for i in range(10)]
    assert extract_mc_letter("I think the answer is G.", ten) == "G"
    assert extract_mc_letter("I", ten) == "I"
    # Letter-valued options (AI2D diagram labels): a bare letter is the option's letter, and a
    # label outside the letter range can only be the option's text.
    assert extract_mc_letter("C", ["B", "D", "A", "C"]) == "C"
    assert extract_mc_letter("E", ["A", "E", "C", "D"]) == "B"
    # Letters only, no option texts (RealWorldQA when the prompt's options are not parsed).
    assert extract_mc_letter("Answer: (C)", [], letters="ABCD") == "C"


@pytest.mark.parametrize(
    ("answer", "short"),
    [
        ("42", "42"),
        ("**Answer:** 42.", "42"),
        ("Answer: 42%", "42%"),
        ("Final answer: 3.5 million", "3.5 million"),
        ("The chart shows two peaks.\n\nFinal Answer: **1975**", "1975"),
        ("The answer is blue.", "blue"),
        ("Yes.", "Yes"),
        ("**Yes**", "Yes"),
        ('"Nikon"', "Nikon"),
        ("`0.28`", "0.28"),
        ("U.S.", "U.S."),
        ("10 a.m.", "10 a.m."),
        ("pinterest", "pinterest"),
        ("Answer: first\nAnswer: second", "second"),
        ("line one\nline two", "line one\nline two"),
    ],
)
def test_short_answer_extraction(answer: str, short: str):
    assert extract_short_answer(answer) == short


# ---------------------------------------------------------------------------
# Scoring: extraction feeds the unchanged scorers, in baseline mode only
# ---------------------------------------------------------------------------


def _instance(baseline: bool, **metadata: Any) -> Instance:
    if baseline:
        metadata[ANSWER_FORMAT_KEY] = "qwen"
    return Instance(question="q", metadata=metadata)


def _score(scorer: Any, instance: Instance, text: str) -> float:
    return scorer.score(instance, LMOutput(text=text))


@pytest.mark.parametrize(
    ("scorer", "answers", "text", "baseline_score", "default_score"),
    [
        (AnlsScorer(), ["1975"], "**Answer:** 1975.", 1.0, 0.0),
        (EmScorer(), ["1975"], "The answer is 1975.", 1.0, 0.0),
        (VqaScoreScorer(), ["yes"] * 10, "Yes.", 1.0, 1.0),
        (VqaScoreScorer(), ["red"] * 10, "**Red**", 1.0, 0.0),
        (VqaScoreScorer(), ["nikon"] * 10, "The answer is Nikon.", 1.0, 0.0),
        # ChartQA relaxed correctness: 5% tolerance on numbers, "%" divides by 100.
        (RelaxedCorrectnessScorer(), ["42"], "**Answer:** 42.", 1.0, 0.0),
        (RelaxedCorrectnessScorer(), ["42"], "Answer: 43.5", 1.0, 1.0),
        (RelaxedCorrectnessScorer(), ["42%"], "The answer is 42%.", 1.0, 0.0),
        (RelaxedCorrectnessScorer(), ["0.42"], "**42%**", 1.0, 0.0),
        # A unit keeps relaxed correctness a string match; the lenient variant reads the number.
        (RelaxedCorrectnessScorer(), ["42"], "42 million", 0.0, 0.0),
        (ScifiRelaxedScorer(), ["42"], "**Answer:** 42 million.", 1.0, 1.0),
    ],
)
def test_short_answer_scorers(scorer, answers, text, baseline_score, default_score):
    assert _score(scorer, _instance(True, answers=answers), text) == baseline_score
    assert _score(scorer, _instance(False, answers=answers), text) == default_score


def test_default_family_scoring_never_extracts():
    """Without the baseline tag every scorer sees exactly what it saw before."""
    verbose = "The answer is (B) because the cat is on the mat."
    options = ["dog", "cat", "bird", "fish"]
    instance = _instance(False, answer="B", options=options, example_id="x", answers=["cat"])
    assert _score(AnlsScorer(), instance, "The answer is cat.") == 0.0
    multi = LMOutput(text="**B**")
    MultiImageMcScorer().score(instance, multi)
    # The vendored parser cannot read "**B**" (it guesses); the baseline path below can.
    assert multi.metadata["answer_format_correct"] == 0.0
    baseline = LMOutput(text="**B**")
    assert MultiImageMcScorer().score(_instance(True, **instance.metadata), baseline) == 1.0
    assert baseline.metadata["answer_format_correct"] == 1.0
    assert _score(MultiImageMcScorer(), instance, verbose) == 1.0  # already robust


@pytest.mark.parametrize(
    "text",
    ["B", "(B)", "**B**", "Answer: B", "The answer is (B) because it is a cat.", "B) cat", "cat"],
)
def test_mc_scorers_read_baseline_answers(text: str):
    options = ["dog", "cat", "bird", "fish"]
    multi = _instance(True, answer="B", options=options, example_id="m")
    assert _score(MultiImageMcScorer(), multi, text) == 1.0
    assert _score(MmmuProScorer(), multi, text) == 1.0
    mmmu = _instance(
        True, answer="B", options=options, example_id="v", question_type="multiple-choice"
    )
    assert _score(MmmuScorer(), mmmu, text) == 1.0
    ai2d = _instance(
        True,
        option_names="ABCD",
        shown_options=options,
        answer_idx=1,
        abc_label=False,
        has_transparent_box=False,
    )
    assert _score(Ai2dScorer(), ai2d, text) == 1.0
    rwqa = _instance(
        True,
        answer="B",
        question_type="multiple_choice",
        original_question=f"Which animal?\nA. dog\nB. cat\nC. bird\nD. fish\n{RWQA_MC}",
    )
    assert _score(RealWorldQaScorer(), rwqa, text) == 1.0


def test_mc_scorers_reject_a_wrong_baseline_letter():
    options = ["dog", "cat", "bird", "fish"]
    multi = _instance(True, answer="B", options=options, example_id="m")
    assert _score(MultiImageMcScorer(), multi, "The answer is (C).") == 0.0
    assert _score(MmmuProScorer(), multi, "**C**") == 0.0
    assert _score(MultiImageMcScorer(), multi, "") == 0.0
    assert _score(MmmuProScorer(), multi, "") == 0.0


def test_open_ended_baseline_answers():
    mmmu = _instance(True, answer="1.06", question_type="open", example_id="o")
    assert _score(MmmuScorer(), mmmu, "**Answer:** 1.06 in.") == 1.0
    rwqa = _instance(True, answer="Yes", question_type="short_answer")
    assert _score(RealWorldQaScorer(), rwqa, "Yes.") == 1.0
    assert _score(RealWorldQaScorer(), rwqa, "**Answer:** Yes") == 1.0
    assert _score(RealWorldQaScorer(), rwqa, "No.") == 0.0


def test_ai2d_baseline_scores_the_option_letter_for_diagram_labels():
    """Options ``A. B / B. D / C. A / D. C`` with gold option C (diagram label "A")."""
    ai2d = _instance(
        True,
        option_names="ABCD",
        shown_options=["B", "D", "A", "C"],
        answer_idx=2,
        abc_label=True,
        has_transparent_box=True,
    )
    output = LMOutput(text="Answer: C")
    assert Ai2dScorer().score(ai2d, output) == 1.0
    assert output.metadata["ai2d_result"]["has_transparent_box"] is True
    # Naming the diagram label instead of the option letter reads as option A: wrong, as in
    # lmms-eval / VLMEvalKit.
    assert _score(Ai2dScorer(), ai2d, "A") == 0.0
