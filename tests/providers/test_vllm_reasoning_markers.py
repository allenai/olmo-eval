"""The vLLM provider's reasoning-marker rewrite (Gemma 4's <|channel> ... <channel|>)."""

from olmo_eval.inference.providers.vllm import rewrite_reasoning_markers

VOCAB = {1: "thought\nstep", 2: " one", 3: "Answer: B", 9: "<eos>"}
OPEN, CLOSE, EOS = 100, 101, 9


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(VOCAB[i] for i in ids if not (skip_special_tokens and i == EOS))


def test_closed_trace_becomes_think_tags():
    text = rewrite_reasoning_markers([OPEN, 1, 2, CLOSE, 3, EOS], FakeTokenizer(), OPEN, CLOSE)
    assert text == "<think>thought\nstep one</think>Answer: B"


def test_unclosed_trace_keeps_only_the_open_tag():
    text = rewrite_reasoning_markers([OPEN, 1, 2], FakeTokenizer(), OPEN, CLOSE)
    assert text == "<think>thought\nstep one"


def test_no_markers_decodes_as_usual():
    assert rewrite_reasoning_markers([3, EOS], FakeTokenizer(), OPEN, CLOSE) == "Answer: B"
