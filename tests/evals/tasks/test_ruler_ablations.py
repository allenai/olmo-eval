"""RULER FWE/VT prompt ablations (scaling-ladders #106, #107)."""

import random
import string
from collections import Counter

import pytest

from olmo_eval.evals.tasks.common.registry import get_task
from olmo_eval.evals.tasks.ruler_ablations import (
    FWE_WORD,
    _rename_block_top3,
    fwe_ablate,
    fwe_variants,
    vt_prompt,
)


def _fwe_doc(n_words: int = 3000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    vocab = ["".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(60)]
    weights = [1 / (r + 1) ** 1.6 for r in range(len(vocab))]
    words = rng.choices(vocab, weights=weights, k=n_words)
    context = " ... ".join(words)
    gold = [w for w, _ in Counter(words).most_common(3)]
    return {"input": f"Read this.\n{context}\nQuestion: top 3? Answer:", "context": context,
            "outputs": gold, "index": seed}


def _top3(words):
    return {w for w, _ in Counter(words).most_common(3)}


@pytest.mark.parametrize("variant", ["tail60", "tail200", "span1", "span2", "span5", "depth0", "depth50", "depth100"])
def test_fwe_rewrite_keeps_length_and_makes_the_gold_the_top_3(variant):
    doc = _fwe_doc()
    out = fwe_ablate(doc, variant, 0)

    assert len(out["context"]) == len(doc["context"])
    assert out["input"] == doc["input"].replace(doc["context"], out["context"])
    words = FWE_WORD.findall(out["context"])
    assert _top3(words) == set(out["outputs"])
    assert fwe_ablate(doc, variant, 0) == out  # deterministic


def test_fwe_tail_swap_puts_the_decoys_on_top_of_the_tail_only():
    doc = _fwe_doc()
    out = fwe_ablate(doc, "tail200", 0)
    words = FWE_WORD.findall(out["context"])

    assert set(out["outputs"]) == set(doc["outputs"])
    assert not set(words[-200:]) & set(out["outputs"])
    assert set(out["decoys"]) <= set(words[-200:])
    assert FWE_WORD.findall(out["context"])[:-200] == FWE_WORD.findall(doc["context"])[:-200]


def test_fwe_span5_hides_the_gold_from_short_windows():
    words = FWE_WORD.findall(fwe_ablate(_fwe_doc(), "span5", 0)["context"])
    gold = _top3(words)

    assert not any(_top3(words[a:a + 300]) == gold for a in range(0, len(words) - 300, 50))


def test_fwe_variants_respect_the_tail_limit():
    assert fwe_variants(4096)[0] == "tail60" and "tail200" not in fwe_variants(4096)
    assert "tail1000" in fwe_variants(65536) and "tail1000" not in fwe_variants(32768)
    assert get_task("ruler_fwe__65536:tail1000").config.task_settings["fwe_ablation"] == "tail1000"


# --- FWE head/tail conflict (swap_<where><K>) ------------------------------------------


@pytest.mark.parametrize("where", ["head", "tail", "both", "mid"])
@pytest.mark.parametrize("k", [60, 200])
def test_fwe_swap_plants_decoys_in_its_blocks_and_keeps_the_gold(where, k):
    doc = _fwe_doc()
    out = fwe_ablate(doc, f"swap_{where}{k}", 0)
    old, new = FWE_WORD.findall(doc["context"]), FWE_WORD.findall(out["context"])
    n = len(new)
    blocks = {"head": (0, k), "tail": (n - k, n), "mid": ((n - k) // 2, (n - k) // 2 + k)}
    used = ["head", "tail"] if where == "both" else [where]

    assert len(out["context"]) == len(doc["context"]) and len(new) == len(old)
    assert out["outputs"] == doc["outputs"] and _top3(new) == set(doc["outputs"])
    assert sorted(out["fwe_decoys"]) == sorted(used)
    edited = set()
    for name in used:
        a, b = blocks[name]
        assert _top3(new[a:b]) == set(out["fwe_decoys"][name])
        assert not set(out["fwe_decoys"][name]) & set(new[:a] + new[b:])  # decoys only in their block
        edited |= set(range(a, b))
    assert all(new[i] == old[i] for i in range(n) if i not in edited)  # nothing else moves
    assert fwe_ablate(doc, f"swap_{where}{k}", 0) == out  # deterministic


def test_fwe_swap_breaks_a_tie_between_the_blocks_3rd_and_4th_word():
    words = ["aaaaaa"] * 5 + ["bbbbbb"] * 4 + ["cccccc"] * 3 + ["dddddd"] * 3 + ["eeeeee"] * 2
    decoys = ["xxxxxx", "yyyyyy", "zzzzzz"]
    _rename_block_top3(words, 0, len(words), decoys)

    assert Counter(words).most_common(3) == [("xxxxxx", 5), ("yyyyyy", 4), ("zzzzzz", 4)]
    assert Counter(words)["dddddd"] == 2


def test_fwe_swap_variants_respect_the_block_limit():
    assert [v for v in fwe_variants(4096) if v.startswith("swap_")] == [
        "swap_head60", "swap_tail60", "swap_both60", "swap_mid60"]
    assert "swap_head200" not in fwe_variants(8192) and "swap_head200" in fwe_variants(16384)
    assert get_task("ruler_fwe__16384:swap_both200").config.task_settings["fwe_ablation"] == "swap_both200"
    with pytest.raises(ValueError, match="too few"):
        fwe_ablate(_fwe_doc(n_words=1000), "swap_head200", 0)


def test_fwe_shuffle_reorders_words_per_instance_and_keeps_counts():
    doc = _fwe_doc()
    out = fwe_ablate(doc, "shuffle", 0)
    old, new = FWE_WORD.findall(doc["context"]), FWE_WORD.findall(out["context"])

    assert len(out["context"]) == len(doc["context"]) and Counter(new) == Counter(old)
    assert new != old and out["outputs"] == doc["outputs"]
    assert out["context"].count("...") == doc["context"].count("...")
    assert fwe_ablate(doc, "shuffle", 0) == out  # deterministic
    other = FWE_WORD.findall(fwe_ablate({**doc, "index": 1}, "shuffle", 1)["context"])
    assert other != new  # another instance, another order
    assert "shuffle" in fwe_variants(4096) and "shuffle" in fwe_variants(131072)


def test_vt_prompt_variants():
    q = "Memorize.\nFILLER\nQuestion: Find all variables? Answer: ... they are: "
    ex = "Memorize. VAR QPE = 64886 Question: Find Answer: According to the chain(s) x, they are:  QPE SEJ"
    redraw = lambda e, shot, n: e.replace("QPE", "AAA" if n is None else "AAAAA").replace("SEJ", f"B{shot}B")

    assert vt_prompt(q, ex, "vt_instr", redraw).endswith(
        "Answer with the variable names, separated by spaces. Question: Find all variables? Answer: ... they are: ")
    fmt = vt_prompt(q, ex, "vt_fmt", redraw)
    assert "Answer: VAR AAA, VAR B0B\n\n" in fmt and fmt.count("they are:") == 1
    late = vt_prompt(q, ex, "vt_late", redraw)
    assert late.index("FILLER") < late.index("VAR AAA") < late.rindex("Question:")
    assert "AAAAA" in vt_prompt(q, ex, "vt_name5", redraw)
    assert vt_prompt(q, ex, "vt_3shot", redraw).count("they are:") == 4


# --- VT tracking ablations (distractor chains, no right-hand sides) ---------------------

import re  # noqa: E402

from olmo_eval.common.types import Instance, LMOutput  # noqa: E402
from olmo_eval.evals.tasks.ruler_ablations import (  # noqa: E402
    VT_DISTRACTOR_CHAINS,
    VT_STATEMENT,
    VTDistractorScorer,
    VTExactSetScorer,
    vt_track,
)

_NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."


def _vt_track_doc(seed: int = 0) -> dict:
    lines = [_NOISE] + [f" {_NOISE}"] * 120
    chain = ["AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE"]
    for k, (pos, name) in enumerate(zip((10, 30, 55, 80, 100), chain, strict=True)):
        stmt = f"VAR {name} = 12345 " if k == 0 else f"VAR {name} = VAR {chain[k - 1]}  "
        lines[pos] = f" {stmt}{_NOISE}"
    context = "\n".join(lines)
    return {"input": f"Memorize.\n\n{context}\n\nQuestion: Find all variables assigned 12345.",
            "context": context, "outputs": chain, "query": "12345", "index": seed}


def _chains(context: str) -> dict[str, str]:
    """Each variable's resolved value, following its chain."""
    rhs = {m.group(1): m.group(2) for m in VT_STATEMENT.finditer(context)}

    def resolve(name: str) -> str:
        r = rhs[name]
        return resolve(r[4:]) if r.startswith("VAR ") else r

    return {name: resolve(name) for name in rhs}


def test_vt_distract_adds_chains_that_resolve_to_their_own_values():
    doc = _vt_track_doc()
    out = vt_track(doc, "vt_distract", 0)
    values = _chains(out["context"])

    assert out["outputs"] == doc["outputs"]
    assert len(out["vt_distractors"]) == VT_DISTRACTOR_CHAINS * 5
    assert {n for n, v in values.items() if v == "12345"} == set(doc["outputs"])
    distractor_values = Counter(values[n] for n in out["vt_distractors"])
    assert len(distractor_values) == VT_DISTRACTOR_CHAINS and set(distractor_values.values()) == {5}
    assert abs(len(out["context"]) - len(doc["context"])) < len(_NOISE) + 2
    assert out["input"] == doc["input"].replace(doc["context"], out["context"])
    assert vt_track(doc, "vt_distract", 0) == out


def test_vt_norhs_leaves_only_the_names():
    out = vt_track(_vt_track_doc(), "vt_norhs", 0)

    assert not VT_STATEMENT.search(out["context"]) and "12345" not in out["context"]
    names = re.findall(r"VAR ([A-Z]+)", out["context"])
    assert names == ["AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE"]
    assert out["vt_distractors"] == []


def test_vt_distract_norhs_has_25_bare_names():
    out = vt_track(_vt_track_doc(), "vt_distract_norhs", 0)

    assert not VT_STATEMENT.search(out["context"])
    assert len(re.findall(r"VAR [A-Z]+", out["context"])) == 5 + len(out["vt_distractors"])


def test_vt_tracking_scorers():
    inst = Instance(
        question="", gold_answer=["AAAAA", "BBBBB"], metadata={"vt_distractors": ["XXXXX", "YYYYY"]}
    )

    def scores(text):
        out = LMOutput(text=text)
        return VTDistractorScorer().score(inst, out), VTExactSetScorer().score(inst, out)

    assert scores("AAAAA BBBBB") == (0.0, 1.0)
    assert scores("AAAAA BBBBB XXXXX") == (0.5, 0.0)
    assert scores("AAAAA") == (0.0, 0.0)


def test_vt_tracking_variants_build_on_v3():
    for variant in ("vt_distract", "vt_norhs", "vt_distract_norhs"):
        task = get_task(f"ruler_vt__4096:{variant}")
        v3 = get_task("ruler_vt__4096:v3")
        assert task.config.task_settings == {**v3.config.task_settings, "vt_track": variant}
        metrics = [m.name for m in task.config.metrics]
        assert metrics == ["recall", "vt_distractor_recall", "vt_exact_set"]
        assert task.config.sampling_params == v3.config.sampling_params
    with pytest.raises(KeyError):
        get_task("ruler_niah_s_1__4096:vt_distract")


def _cwe_example(seed: int = 0) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    vocab = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))) for _ in range(40)]
    vocab = list(dict.fromkeys(vocab))[:40]
    common, rare = vocab[:10], vocab[10:]
    words = common * 10 + rare * 3
    rng.shuffle(words)
    body = "Below is a numbered list of words.\n" + " ".join(f"{i}. {w}" for i, w in enumerate(words, 1))
    answer = " ".join(f"{i}. {w}" for i, w in enumerate(common, 1))
    return (body + "\nQuestion: What are the 10 most common words in the above list? Answer: The top 10 "
            "words that appear most often in the list are:" + answer), common


def test_cwe_swap_example_swaps_answer_with_rare_words():
    from olmo_eval.evals.tasks.ruler_ablations import (
        CWE_ITEM,
        cwe_swap_example,
        example_answer_words,
    )

    example, common = _cwe_example()
    assert example_answer_words(example, "cwe") == common
    swapped = cwe_swap_example(example, seed=3)
    new = example_answer_words(swapped, "cwe")
    assert not set(new) & set(common)
    counts = Counter(m.group(2) for m in CWE_ITEM.finditer(swapped.rpartition("\nQuestion:")[0]))
    assert {w for w, c in counts.items() if c == 10} == set(new)
    assert all(counts[w] == 3 for w in common)
    assert sorted(counts.values()) == sorted(Counter(m.group(2) for m in CWE_ITEM.finditer(
        example.rpartition("\nQuestion:")[0])).values())
    assert cwe_swap_example(example, seed=3) == swapped


def test_example_copy_scorer_ignores_gold_words():
    from olmo_eval.common.types import Instance, LMOutput
    from olmo_eval.evals.tasks.ruler_ablations import ExampleCopyScorer

    inst = Instance(question="q", gold_answer=["AAA", "BBB"], metadata={"example_answers": ["AAA", "CCC", "DDD"]})
    score = lambda text: ExampleCopyScorer().score(inst, LMOutput(text=text))
    assert score("CCC DDD") == 1.0
    assert score("AAA ccc") == 0.5
    assert score("AAA BBB") == 0.0


def test_copy_variants_pair_two_examples():
    for typ, a, b in (("vt", "v3_copy", "v3_copy_alt"), ("cwe", "copy", "copy_alt")):
        ta, tb = get_task(f"ruler_{typ}__4096:{a}"), get_task(f"ruler_{typ}__4096:{b}")
        assert [m.name for m in ta.config.metrics] == ["recall", "example_copy"]
        assert ta.config.sampling_params == tb.config.sampling_params
    v3 = get_task("ruler_vt__4096:v3")
    assert get_task("ruler_vt__4096:v3_copy").config.task_settings == v3.config.task_settings
    assert get_task("ruler_vt__4096:v3_copy").config.sampling_params == v3.config.sampling_params
    with pytest.raises(KeyError):
        get_task("ruler_niah_s_1__4096:copy_alt")


def _vt_doc() -> dict:
    names = ["AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE"]
    noise = " The grass is green. The sky is blue."
    lines = [noise] * 3
    for k, n in enumerate(names):
        rhs = "12345 " if k == 0 else f"VAR {names[k - 1]}  "
        lines.append(f" VAR {n} = {rhs}" + noise.lstrip())
        lines.append(noise)
    context = "\n".join(lines)
    tail = ("\n\nQuestion: Find all variables that are assigned the value 12345 in the text above. "
            "Answer: According to the chain(s) of variable assignment in the text above, 5 variables "
            "are assgined the value 12345, they are: ")
    return {"input": "Memorize.\n\n" + context + tail, "context": context, "outputs": names,
            "query": "12345", "index": 7}


@pytest.mark.parametrize("variant,gold,decoys", [
    ("vt_split135", ["AAAAA", "CCCCC", "EEEEE"], ["BBBBB", "DDDDD"]),
    ("vt_split123", ["AAAAA", "BBBBB", "CCCCC"], ["DDDDD", "EEEEE"]),
])
def test_vt_split_rewires_two_chains(variant, gold, decoys):
    import re

    from olmo_eval.evals.tasks.ruler_ablations import vt_track

    out = vt_track(_vt_doc(), variant, 7)
    assert out["outputs"] == gold and out["vt_distractors"] == decoys
    stm = dict(re.findall(r"VAR ([A-Z]+) = (VAR [A-Z]+|\d+)", out["context"]))
    assert stm[gold[0]] == "12345" and stm[decoys[0]].isdigit() and stm[decoys[0]] != "12345"
    assert [stm[n] for n in gold[1:]] == [f"VAR {n}" for n in gold[:-1]]
    assert [stm[n] for n in decoys[1:]] == [f"VAR {n}" for n in decoys[:-1]]
    assert "3 variables are assgined the value 12345" in out["input"]
    assert out["input"].count(out["context"]) == 1
