"""miniF2F uses the same code extraction rules as HumanEval and MBPP."""

import pytest

from olmo_eval.common.types import LMOutput
from olmo_eval.evals.tasks.common import get_task

CODE = (
    "import Mathlib\n\n"
    "set_option maxRecDepth 65536\n"
    "lemma helper (n : ℕ) : n = n := by rfl\n"
    "theorem example_identity (n : ℕ) (h₀ : 0 ≤ n) : n = n := by\n"
    "  exact helper n\n"
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (f"Use reflexivity.\n```lean4\n{CODE}```\nDone.", CODE),
        (f"```lean4\n{CODE.rstrip()}```", CODE.rstrip()),
        (f"Here is the code: ```lean4\n{CODE}```", CODE),
        (f"```lean4\n{CODE}```\n```lean4\nsecond attempt\n```", CODE),
        (f"```\n{CODE}```", CODE),
        (CODE, CODE),
        ("I cannot prove this.", "I cannot prove this."),
        ("", ""),
        (f"```lean4\n{CODE}", f"```lean4\n{CODE}"),
        (f"<think>Draft:\n```lean4\nwrong\n```\n</think>\n```lean4\n{CODE}```", CODE),
        (f"<think>Only reasoning.\n```lean4\n{CODE}```\n</think>", ""),
        ("```lean4\nby sorry```", "by sorry"),
        ("```lean4\nthis is invalid Lean```", "this is invalid Lean"),
    ],
    ids=[
        "whole-file",
        "inline-closing-fence",
        "inline-opening-fence",
        "first-block",
        "generic-block",
        "raw-code",
        "raw-prose",
        "empty",
        "unclosed-fence",
        "completed-thinking",
        "thinking-only",
        "sorry",
        "syntax-error",
    ],
)
def test_minif2f_matches_existing_code_tasks(response: str, expected: str) -> None:
    output = LMOutput(text=response)
    assert get_task("minif2f").extract_answer(output) == expected
    assert output.text == response

    # Only the language label differs from the existing benchmarks' extraction.
    python_output = LMOutput(text=response.replace("```lean4", "```python"))
    python_expected = expected.replace("```lean4", "```python")
    for name in ("humaneval", "mbpp"):
        assert get_task(name).extract_answer(python_output) == python_expected
