"""Unit tests for MMMU-Pro (parser, prompts, image-order, metrics, request).

Pure CPU — no GPU, no model, no dataset. The parser/prompt logic mirrors the official
``MMMU-Benchmark/MMMU`` ``mmmu-pro`` repo.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from olmo_eval.common.images import resolve_images
from olmo_eval.common.types import Instance, LMOutput, Response
from olmo_eval.evals.tasks.common.registry import get_task
from olmo_eval.evals.vision.benchmarks.mmmu_pro import (
    _SCORER,
    MmmuProOverallMetric,
    MmmuProSettingMetric,
)
from olmo_eval.evals.vision.scoring.mmmu_pro import (
    MMMU_PRO_STANDARD_DIRECT,
    MMMU_PRO_VISION_DIRECT,
    construct_standard_prompt,
    get_multi_choice_info,
    mmmu_pro_score,
    parse_multi_choice_response,
    replace_images_tokens,
)

_OPTS10 = [f"opt{i}" for i in range(10)]
_I2A, _CHOICES = get_multi_choice_info(_OPTS10)  # A..J


class TestParseMultiChoiceResponse:
    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ("blah Answer: J", "J"),  # rfind("Answer:") priority
            ("I think (J) is right", "J"),  # (X)
            ("the answer is J here", "J"),  # "X "
            ("J.", "J"),  # "X."
            ("the correct choice is opt3 obviously here", "D"),  # option text (>5 tokens)
            ("(A) no wait (C)", "C"),  # multiple -> last occurrence
            ("(A) ... Answer: D", "D"),  # Answer: overrides an earlier bracket letter
        ],
    )
    def test_ladder(self, response: str, expected: str) -> None:
        assert parse_multi_choice_response(response, _CHOICES, _I2A, seed=1) == expected

    def test_ten_options_reach_j(self) -> None:
        assert "J" in _CHOICES and len(_CHOICES) == 10

    def test_fallback_is_seeded_deterministic(self) -> None:
        a = parse_multi_choice_response("xyzzy", _CHOICES, _I2A, seed=123)
        b = parse_multi_choice_response("xyzzy", _CHOICES, _I2A, seed=123)
        assert a == b and a in _CHOICES

    def test_score_match(self) -> None:
        assert mmmu_pro_score("Answer: B", _OPTS10, "B", example_id="x") == 1.0
        assert mmmu_pro_score("Answer: A", _OPTS10, "B", example_id="x") == 0.0

    def test_empty_response_scores_zero_for_every_gold(self) -> None:
        for gold in _CHOICES:
            assert mmmu_pro_score("", _OPTS10, gold, example_id="x") == 0.0
            assert mmmu_pro_score(" \n", _OPTS10, gold, example_id="x") == 0.0


class TestPromptsAndImageOrder:
    def test_replace_images_tokens_shuffled(self) -> None:
        text, order = replace_images_tokens("Compare <image 2> and <image 1>.\nA. <image 3>\nB. x")
        assert order == [2, 1, 3]  # token-appearance order, not key order
        assert "<image 2>" not in text and text.count("<image>") == 3

    def test_construct_standard_prompt(self) -> None:
        prompt = construct_standard_prompt("Q?", ["a", "b"])
        assert prompt == f"Q?\nA. a\nB. b\n{MMMU_PRO_STANDARD_DIRECT}"

    def test_prompt_constants_verbatim(self) -> None:
        assert MMMU_PRO_STANDARD_DIRECT == (
            "Answer with the option letter from the given choices directly."
        )
        assert MMMU_PRO_VISION_DIRECT.startswith(
            "Answer with the option letter from the given choices directly. The last line"
        )


def _resp(setting: str, score: float) -> Response:
    instance = Instance(question="q", metadata={"mmmu_pro_setting": setting})
    output = LMOutput(text="", metadata={})
    response = Response(instance=instance, request=None, outputs=[output])
    response.scores["mmmu_pro"] = score
    return response


class TestMetrics:
    RESPONSES = [
        _resp("standard10", 1.0),
        _resp("standard10", 0.0),
        _resp("standard4", 1.0),
        _resp("vision", 1.0),
        _resp("vision", 0.0),
    ]

    def test_per_setting(self) -> None:
        assert MmmuProSettingMetric(name="s", scorer=_SCORER, setting="standard10").compute(
            self.RESPONSES
        ) == pytest.approx(0.5)
        assert MmmuProSettingMetric(name="s", scorer=_SCORER, setting="standard4").compute(
            self.RESPONSES
        ) == pytest.approx(1.0)
        assert MmmuProSettingMetric(name="s", scorer=_SCORER, setting="vision").compute(
            self.RESPONSES
        ) == pytest.approx(0.5)

    def test_overall_ignores_standard4(self) -> None:
        # (mean(standard10)=0.5 + mean(vision)=0.5) / 2
        assert MmmuProOverallMetric(name="overall", scorer=_SCORER).compute(
            self.RESPONSES
        ) == pytest.approx(0.5)

    def test_empty(self) -> None:
        assert MmmuProOverallMetric(name="overall", scorer=_SCORER).compute([]) == 0.0


# Stand-ins for decoded images: the resolver treats strings as paths, so use objects.
IMG1 = SimpleNamespace(mode="RGB", tag=1)
IMG2 = SimpleNamespace(mode="RGB", tag=2)


class TestFormatRequest:
    def test_standard_multi_image(self) -> None:
        task = get_task("mmmu_pro")
        inst = Instance(
            question="Q <image>",
            metadata={"images": [lambda: IMG1, lambda: IMG2, lambda: None]},
        )
        req = task.format_request(inst)
        # lazy entries travel on the request; the provider resolves them, dropping None
        assert resolve_images(req.images) == (IMG1, IMG2)
        assert req.messages[0]["content"] == "Q <image>"

    def test_vision_single_image(self) -> None:
        task = get_task("mmmu_pro")
        inst = Instance(question=MMMU_PRO_VISION_DIRECT, metadata={"image": IMG1})
        req = task.format_request(inst)
        assert req.images == (IMG1,)

    def test_cot_variants_registered_with_long_budget(self) -> None:
        from olmo_eval.evals.vision.scoring.mmmu_pro import (
            MMMU_PRO_STANDARD_COT,
            MMMU_PRO_VISION_COT,
        )

        pro_direct = get_task("mmmu_pro")
        pro_cot = get_task("mmmu_pro_cot")
        mmmu_direct = get_task("mmmu")
        mmmu_cot = get_task("mmmu_cot")
        assert pro_direct.sampling_params.max_tokens == 64
        assert pro_cot.sampling_params.max_tokens == 4096
        assert pro_cot.use_cot is True and pro_cot.config.strip_thinking is True
        assert mmmu_direct.sampling_params.max_tokens == 12
        assert mmmu_cot.sampling_params.max_tokens == 4096
        assert mmmu_cot.use_cot is True and mmmu_cot.config.strip_thinking is True
        assert construct_standard_prompt("Q?", ["a", "b"], cot=True).endswith(MMMU_PRO_STANDARD_COT)
        assert MMMU_PRO_VISION_COT.startswith(
            "Write out the multiple-choice question in the image and then solve it."
        )

        # End-to-end strip_thinking_traces + scoring on MMMU-Pro CoT:
        # distractors inside <think> must NOT hijack the post-</think> answer.
        pro_inst = Instance(
            question="Q",
            gold_answer="C",
            metadata={"mmmu_pro_setting": "vision", "options": _OPTS10, "answer": "C", "example_id": "x"},
        )
        pro_resp = Response(
            instance=pro_inst,
            request=None,
            outputs=[LMOutput(text="<think>Let's evaluate (A) and (B).</think>\n\nC", metadata={})],
        )
        pro_cot.strip_thinking_traces([pro_resp])
        assert pro_cot.primary_metric.scorer().score(pro_inst, pro_resp.outputs[0]) == 1.0

        # End-to-end strip_thinking_traces + multi-blank-line CoT scoring on MMMU CoT (MC + open).
        mmmu_mc = Instance(
            question="Q",
            gold_answer="C",
            metadata={
                "question_type": "multiple-choice",
                "options": ["opt0", "opt1", "opt2", "opt3"],
                "answer": "C",
                "example_id": "m1",
            },
        )
        mmmu_mc_resp = Response(
            instance=mmmu_mc,
            request=None,
            outputs=[
                LMOutput(
                    text="<think>Not (A) or (B).</think>\n\nStep 1: check.\n\nStep 2: solve.\n\nAnswer: C",
                    metadata={},
                )
            ],
        )
        mmmu_cot.strip_thinking_traces([mmmu_mc_resp])
        assert mmmu_cot.primary_metric.scorer().score(mmmu_mc, mmmu_mc_resp.outputs[0]) == 1.0

        mmmu_open = Instance(
            question="Q",
            gold_answer="42",
            metadata={"question_type": "open", "options": [], "answer": "42", "example_id": "m2"},
        )
        mmmu_open_resp = Response(
            instance=mmmu_open,
            request=None,
            outputs=[
                LMOutput(
                    text="<think>6 * 7 = 42.</think>\n\nFirst compute 6*7.\n\nThen conclude.\n\nAnswer: 42",
                    metadata={},
                )
            ],
        )
        mmmu_cot.strip_thinking_traces([mmmu_open_resp])
        assert mmmu_cot.primary_metric.scorer().score(mmmu_open, mmmu_open_resp.outputs[0]) == 1.0
