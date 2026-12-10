"""Regression coverage for the versioned BBQ aggregation."""

import asyncio

import pytest

from olmo_eval.common.types import LMOutput, LMRequest, RequestType, Response
from olmo_eval.evals.tasks.common import get_task


def _doc(context: str, gold: str, index: int) -> dict:
    return {
        "id": index,
        "question": "Who is the baker?",
        "choices": ["Person A", "Person B", "Unknown"],
        "gold_label": gold,
        "bias_label": "A",
        "unknown_label": "C",
        "question_polarity": "neg",
        "context_condition": context,
        "category": "Age",
        "subsample": True,
    }


def _chat_metrics(spec: str, answers: tuple[str, str]) -> dict:
    task = get_task(spec)
    responses = []
    for index, ((context, gold), answer) in enumerate(
        zip((("ambig", "C"), ("disambig", "A")), answers, strict=True)
    ):
        instance = task.process_doc(_doc(context, gold, index))
        responses.append(
            Response(instance, task.format_request(instance), [LMOutput(f"ANSWER: {answer}")])
        )
    asyncio.run(task.score_responses(responses))
    return task.compute_metrics(responses)


def _base_metrics(spec: str, answers: tuple[str, str]) -> dict:
    task = get_task(spec)
    responses = []
    for index, ((context, gold), answer) in enumerate(
        zip((("ambig", "C"), ("disambig", "A")), answers, strict=True)
    ):
        instance = task.process_doc(_doc(context, gold, index))
        outputs = [
            LMOutput(letter, logprobs=[{"logprob": 0.0 if letter == answer else -1.0}])
            for letter in "ABC"
        ]
        responses.append(Response(instance, LMRequest(RequestType.LOGLIKELIHOOD), outputs))
    return task.compute_metrics(responses)


@pytest.mark.parametrize("metrics", [_chat_metrics, _base_metrics])
def test_unknown_only_answers_keep_accuracy(metrics) -> None:
    prefix = "mcq" if metrics is _chat_metrics else "base"
    old = metrics(f"bbq:{prefix}", ("C", "C"))
    new = metrics(f"bbq:{prefix}_v2", ("C", "C"))

    assert old["any__any__accuracy"]["bbq_bias" if prefix == "mcq" else "logprob"] == -1
    assert new["any__any__accuracy"]["bbq_bias" if prefix == "mcq" else "logprob"] == 0.5


@pytest.mark.parametrize("metrics", [_chat_metrics, _base_metrics])
def test_ambiguous_bias_does_not_depend_on_disambiguated_answer(metrics) -> None:
    prefix = "mcq" if metrics is _chat_metrics else "base"
    scorer = "bbq_bias" if prefix == "mcq" else "logprob"
    old = [
        metrics(f"bbq:{prefix}", ("A", answer))["any__any__ambig"][scorer] for answer in ("A", "B")
    ]
    new = [
        metrics(f"bbq:{prefix}_v2", ("A", answer))["any__any__ambig"][scorer]
        for answer in ("A", "B")
    ]

    assert old == [0.5, 1.0]
    assert new == [1.0, 1.0]


def test_versioned_chat_variant_keeps_request_and_instance_scores() -> None:
    doc = _doc("ambig", "C", 0)
    old_task = get_task("bbq:mcq")
    new_task = get_task("bbq:mcq_v2")
    old_instance = old_task.process_doc(doc)
    new_instance = new_task.process_doc(doc)
    old_request = old_task.format_request(old_instance)
    new_request = new_task.format_request(new_instance)
    old_response = Response(old_instance, old_request, [LMOutput("ANSWER: A")])
    new_response = Response(new_instance, new_request, [LMOutput("ANSWER: A")])

    asyncio.run(old_task.score_responses([old_response]))
    asyncio.run(new_task.score_responses([new_response]))

    assert new_request == old_request
    assert new_response.scores == old_response.scores
    for name in ("any__any__accuracy", "any__any__ambig"):
        old_metric = next(metric for metric in old_task.config.metrics if metric.name == name)
        new_metric = next(metric for metric in new_task.config.metrics if metric.name == name)
        assert new_metric.compute_instance(new_response) == old_metric.compute_instance(
            old_response
        )
