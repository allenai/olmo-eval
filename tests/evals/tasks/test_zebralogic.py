"""Tests for ZebraLogic request formatting and versioned scoring."""

import json

import pytest

from olmo_eval.common.scorers.execution import ScoringIncompleteError
from olmo_eval.common.types import Instance, LMOutput, RequestType, Response
from olmo_eval.evals.tasks.common import get_task


def test_completion_request() -> None:
    task = get_task("zebralogic")
    instance = Instance(question="Solve this puzzle.")

    request = task.format_request(instance)

    assert task.request_type == RequestType.COMPLETION
    assert request.request_type == RequestType.COMPLETION
    assert request.prompt == instance.question
    assert request.messages == ()


def test_chat_request() -> None:
    task = get_task("zebralogic:chat")
    instance = Instance(question="Solve this puzzle.")

    request = task.format_request(instance)

    assert task.request_type == RequestType.CHAT
    assert request.request_type == RequestType.CHAT
    assert request.prompt == ""
    assert request.messages == ({"role": "user", "content": instance.question},)


def _answer(reasoning: str, drink: str = "tea") -> str:
    return json.dumps(
        {"reasoning": reasoning, "solution": {"House 1": {"Name": "Amy", "Drink": drink}}}
    )


async def _scores(spec: str, output: LMOutput) -> tuple[float, ...]:
    task = get_task(spec)
    item = Instance(
        question="Solve this puzzle.",
        metadata={"solution_table": {"House 1": {"Name": "Amy", "Drink": "tea"}}, "total_cells": 2},
    )
    response = Response(item, task.format_request(item), [output])
    task.strip_thinking_traces([response])
    await task.score_responses([response])
    return tuple(response.scores[k] for k in ("parsed", "puzzle_accuracy", "cell_accuracy"))


@pytest.mark.anyio
@pytest.mark.parametrize("legacy", ["zebralogic:chat", "zebralogic:chat:v2"])
@pytest.mark.parametrize("v3_first", [True, False])
async def test_quoted_brace_does_not_change_legacy_scores(legacy, v3_first):
    # Reuse the output in both orders to catch a shared score cache.
    output = LMOutput(_answer("{"), metadata={"prompt_opens_think": False})
    cases = [(legacy, (0, 0, 0)), ("zebralogic:chat:v3", (1, 1, 1))]
    for spec, expected in reversed(cases) if v3_first else cases:
        assert await _scores(spec, output) == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_answer("}"), (1, 1, 1)),
        ("[" + _answer("{") + "]", (1, 1, 1)),
        (json.dumps({"nested": json.loads(_answer("{"))}), (0, 0, 0)),
        (_answer("draft") + "{}", (0, 0, 0)),
        (_answer("draft") + '{"x":{"y":"a},"z":1}' + _answer("{", "milk"), (1, 0, 0.5)),
        (_answer('say "{", then \\}'), (1, 1, 1)),
        ('Length: 10" before the answer: ' + _answer("{"), (1, 1, 1)),
        (_answer("final") + ' ("{}")', (1, 1, 1)),
        (_answer("draft") + ' " ' + _answer("final", "milk"), (1, 0, 0.5)),
        (_answer("draft") + _answer("{", "milk"), (1, 0, 0.5)),
        (_answer("draft", "milk") + _answer("{"), (1, 1, 1)),
        (_answer("draft") + ' "{" ' + _answer("}", "milk"), (1, 0, 0.5)),
        (_answer("draft") + '{"solution":bad}', (0, 0, 0)),
        (_answer("draft") + '{"x":"{",":":0,}', (0, 0, 0)),
        (_answer("draft") + '{"solution":', (1, 1, 1)),
        ("<think>" + _answer("draft"), (0, 0, 0)),
        ("<think>{</think>\n" + _answer("{"), (1, 1, 1)),
    ],
)
async def test_v3_scores_last_complete_object(text, expected):
    output = LMOutput(text, metadata={"prompt_opens_think": False})
    assert await _scores("zebralogic:chat:v3", output) == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("", _answer("final"), (1, 1, 1)),
        (_answer("draft"), _answer("{", "milk"), (1, 0, 0.5)),
        (_answer("draft", "milk"), _answer("}"), (1, 1, 1)),
        (_answer("draft"), "", (0, 0, 0)),
    ],
)
async def test_v3_recovers_after_an_unterminated_string(before, after, expected):
    text = before + '{"x":"oops}' + after
    output = LMOutput(text, metadata={"prompt_opens_think": False})
    assert await _scores("zebralogic:v3", output) == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ('{"note":"}",', ""),
        ('{"note":"}",', ', "invalid":bad}'),
        ('{"note":"}"', "}"),
        (r'{"note":"\}",', "}"),
        ('{"note":"use { here, "end":"}",', "}"),
        ('{"note":"use here, "end":"}",', "}"),
        ('{"note":"use { here, "end":"}",', ""),
    ],
)
async def test_v3_does_not_promote_a_nested_solution_during_recovery(prefix, suffix):
    text = prefix + ' "nested":' + _answer("draft") + suffix
    output = LMOutput(text, metadata={"prompt_opens_think": False})
    assert await _scores("zebralogic:v3", output) == (0, 0, 0)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"solution_table": {"House 1": {"Name": None}}, "total_cells": 1},
        {"solution_table": {"House 1": {"Name": ""}}, "total_cells": 1},
        {"solution_table": {"House 1": {"Name": " \t"}}, "total_cells": 1},
        {"solution_table": {"House 1": {"Name": "Amy"}}, "total_cells": 2},
        {"solution_table": {}, "total_cells": 0},
        {"solution_table": {1: {"Name": "Amy"}}, "total_cells": 1},
    ],
)
@pytest.mark.parametrize("text", [_answer("correct"), "not JSON"])
async def test_v3_invalid_reference_is_not_a_model_error(metadata, text):
    task = get_task("zebralogic:v3")
    item = Instance(question="Solve this puzzle.", metadata=metadata)
    output = LMOutput(text, metadata={"prompt_opens_think": False})
    response = Response(item, task.format_request(item), [output])
    task.strip_thinking_traces([response])
    with pytest.raises(ScoringIncompleteError, match="ZebraLogic"):
        await task.score_responses([response])
    assert not response.scores


@pytest.mark.anyio
@pytest.mark.parametrize("column", [None, 2])
async def test_v3_rejects_reference_keys_that_change_in_json(column):
    task = get_task("zebralogic:chat:v3")
    item = task.process_doc(
        {
            "size": "2*2",
            "puzzle": "Solve this puzzle.",
            "solution": {
                "header": ["House", "Name", column],
                "rows": [["House 1", "Amy", "tea"], ["House 2", "Bob", "milk"]],
            },
        }
    )
    assert item is not None
    # JSON stringifies non-string keys even when the model copies the reference exactly.
    text = json.dumps({"reasoning": "{", "solution": item.metadata["solution_table"]})
    output = LMOutput(text, metadata={"prompt_opens_think": False})
    response = Response(item, task.format_request(item), [output])
    task.strip_thinking_traces([response])
    with pytest.raises(ScoringIncompleteError, match="ZebraLogic"):
        await task.score_responses([response])
    assert not response.scores


@pytest.mark.anyio
async def test_v3_does_not_turn_scorer_failures_into_wrong_answers(monkeypatch):
    from olmo_eval.evals.tasks import zebralogic

    def fail(*args):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(zebralogic, "_score_table", fail)
    output = LMOutput(_answer("correct"), metadata={"prompt_opens_think": False})
    with pytest.raises(RuntimeError, match="scoring failed"):
        await _scores("zebralogic:v3", output)
