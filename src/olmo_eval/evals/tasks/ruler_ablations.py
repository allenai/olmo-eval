"""Prompt ablations for RULER FWE and VT (scaling-ladders #106 and #107).

FWE (``fwe_ablation`` task setting): the coded words of an instance are reassigned in place,
so the prompt keeps its length, its ``...`` separators and its wording.

- ``tail<K>``: in the last K words, each gold word becomes a decoy word. The tail's top 3 are
  then the decoys, while the whole text's top 3 stay the gold.
- ``span<m>``: the text is split into 10 segments. Each segment has 3 words of its own,
  ``c_local`` times each, and every segment has the 3 gold words ``c_gold`` times each, so
  a window must cover at least m segments for the gold to win.
- ``depth<d>``: the gold words are dense in one block (10% of the words) at depth d%, and
  3 decoy words are spread over the rest, below the gold in total.
- ``swap_<where><K>`` (head/tail conflict): in a block of K words, the block's own 3 most
  frequent words are renamed to 3 fresh decoys, so a reader of only that block answers the
  decoys while the whole text's top 3 stay the gold. ``where`` is ``head`` (the first K words,
  decoys A), ``tail`` (the last K, decoys B), ``both`` (A at the start and B at the end) or
  ``mid`` (a block in the middle, decoys C: a control, since neither a global counter nor an
  end reader should be moved by it). Unlike ``tail<K>``, which renames the gold words, this
  renames whatever the block's top 3 are, so it also works where a block's top 3 is not the gold.
- ``shuffle``: the coded words are put in a new random order, seeded per instance; counts,
  gold and the ``...`` separators stay. Upstream RULER shuffles every list with the fixed seed
  42, so all instances at a length share one order (which ranks sit at the head and the tail),
  and only the strings differ; this variant gives each instance its own order.

Every rewrite is deterministic in the instance index and checked: the gold must be the strict
top 3 of the whole text, or the instance raises.

VT (``vt_ablation`` task setting) varies what precedes the question; see ``vt_prompt``.
VT (``vt_track`` task setting) adds distractor chains and/or removes the assignments'
right-hand sides, to tell tracking from listing every variable; see ``vt_track``.

VT and CWE worked-example copying (``:v3_copy``/``:v3_copy_alt``, ``:copy``/``:copy_alt``):
each instance runs after two different worked examples, and ``example_copy`` scores how much
of the shown example's answer the output repeats; see ``ExampleCopyScorer``.

QA (``drop_gold`` task setting, ``:nogold``): the instance's gold documents are removed and
the remaining documents renumbered 1..n; see ``qa_drop_gold``. A model that still answers
found the answer elsewhere: in another document that happens to contain it, or in its weights.
"""

from __future__ import annotations

import functools
import hashlib
import json
import random
import re
import string
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from olmo_eval.common.scorers.base import Scorer
from olmo_eval.common.types import Instance, LMOutput

FWE_WORD = re.compile(r"\b[a-z]{6}\b")
#: FWE ablations: tail-swap sizes (words), required spans (segments of 10), gold-block depths (%).
FWE_TAIL_K = (60, 200, 1000)
FWE_SPAN_M = (1, 2, 5)
FWE_DEPTH = (0, 25, 50, 75, 100)
FWE_SEGMENTS = 10
FWE_BLOCK = 0.10
#: Fewest coded words per FWE length in allenai/RULER. A tail swap needs K <= a sixth of it:
#: the top word is ~40% of the text, so K swapped words give a decoy ~0.4 K, which must stay
#: below the 3rd gold word (~10% of the rest).
FWE_MIN_WORDS = {4096: 624, 8192: 1172, 16384: 2584, 32768: 4824, 65536: 9721, 131072: 19553}
#: Head/tail conflict: block sizes (words) and where the blocks go. A block may be at most a
#: tenth of the fewest coded words at the length (``both`` edits two blocks), which keeps the
#: gold the strict top 3 with room to spare; the rewrite checks it per instance anyway.
FWE_SWAP_K = (60, 200)
FWE_SWAP_WHERE = ("head", "tail", "both", "mid")
FWE_SWAP_FRACTION = 10


def fwe_variants(length: int) -> list[str]:
    """The FWE ablation variants valid at a nominal length."""
    tails = [f"tail{k}" for k in FWE_TAIL_K if 6 * k <= FWE_MIN_WORDS[length]]
    swaps = [f"swap_{where}{k}" for k in FWE_SWAP_K if FWE_SWAP_FRACTION * k <= FWE_MIN_WORDS[length]
             for where in FWE_SWAP_WHERE]
    return [*tails, *(f"span{m}" for m in FWE_SPAN_M), *(f"depth{d}" for d in FWE_DEPTH), *swaps, "shuffle"]


def _fresh_words(rng: random.Random, n: int, taken: set[str]) -> list[str]:
    out = []
    while len(out) < n:
        w = "".join(rng.choices(string.ascii_lowercase, k=6))
        if w not in taken:
            taken.add(w)
            out.append(w)
    return out


def _top3_strict(words: Sequence[str]) -> set[str] | None:
    """The 3 most frequent words, or None when the 3rd ties the 4th."""
    top = Counter(words).most_common(4)
    if len(top) < 3 or (len(top) == 4 and top[2][1] == top[3][1]):
        return None
    return {w for w, _ in top[:3]}


def _filler(rng: random.Random, n: int, cap: int, taken: set[str]) -> list[str]:
    """n filler words, each used at most ``cap`` times (cap >= 1)."""
    pool = _fresh_words(rng, -(-n // cap), taken)
    seq = [pool[i % len(pool)] for i in range(n)]
    rng.shuffle(seq)
    return seq


def fwe_rewrite(context: str, gold: Sequence[str], variant: str, seed: Any) -> tuple[str, list[str], list[str]]:
    """Rewrite an FWE context; return (context, gold, decoys)."""
    spans = [m.span() for m in FWE_WORD.finditer(context)]
    old = [context[a:b] for a, b in spans]
    n = len(old)
    rng = random.Random(f"ruler-fwe-{variant}-{seed}")
    taken = set(old)
    kind, param = re.fullmatch(r"(tail|span|depth)(\d+)", variant).groups()
    param = int(param)
    if kind == "tail":
        decoys = _fresh_words(rng, 3, taken)
        swap = dict(zip(gold, decoys))
        new = old[: n - param] + [swap.get(w, w) for w in old[n - param :]]
        new_gold = list(gold)
        local = set(decoys)
    elif kind == "span":
        new_gold = _fresh_words(rng, 3, taken)
        bounds = [round(i * n / FWE_SEGMENTS) for i in range(FWE_SEGMENTS + 1)]
        seg = min(b - a for a, b in zip(bounds, bounds[1:]))
        c_gold = max(2, round(0.03 * seg))
        # local words win inside m-1 segments and lose inside m: (m-1) c_gold < c_local < m c_gold
        c_local = max(1, (param - 1) * c_gold + c_gold // 2) if param > 1 else max(1, c_gold // 2)
        assert 3 * (c_gold + c_local) <= seg, f"{variant}: segments of {seg} words are too short"
        new, decoys = [], []
        for a, b in zip(bounds, bounds[1:]):
            loc = _fresh_words(rng, 3, taken)
            decoys = loc  # the last segment's words: what a reader of only the tail answers
            body = [w for w in new_gold for _ in range(c_gold)] + [w for w in loc for _ in range(c_local)]
            cap = max(1, min(c_gold, c_local) - 1) if min(c_gold, c_local) > 1 else 1
            body += _filler(rng, (b - a) - len(body), cap, taken)
            rng.shuffle(body)
            new += body
        local = set(decoys)
    else:  # depth
        new_gold = _fresh_words(rng, 3, taken)
        decoys = _fresh_words(rng, 3, taken)
        blk = max(30, round(FWE_BLOCK * n))
        start = round((n - blk) * param / 100)
        g = blk // 4  # each gold word fills a quarter of the block
        d = max(1, (4 * g) // 5)  # each decoy: 80% of a gold word's count, outside the block
        block = [w for w in new_gold for _ in range(g)]
        block += _filler(rng, blk - len(block), 1, taken)
        rng.shuffle(block)
        rest = [w for w in decoys for _ in range(d)]
        rest += _filler(rng, (n - blk) - len(rest), max(1, d // 4), taken)
        rng.shuffle(rest)
        new = rest[:start] + block + rest[start:]
        local = set(decoys)
    assert len(new) == n
    if _top3_strict(new) != set(new_gold):
        raise ValueError(f"FWE {variant} (seed {seed}): the gold is not the strict top 3")
    # span1 and depth100 are controls: there the last segment holds the gold by design
    if variant not in ("span1", "depth100") and kind != "tail" and _top3_strict(new[-60:]) == set(new_gold):
        raise ValueError(f"FWE {variant} (seed {seed}): the last 60 words still give the gold")
    out, pos = [], 0
    for (a, b), w in zip(spans, new):
        out += [context[pos:a], w]
        pos = b
    out.append(context[pos:])
    return "".join(out), list(new_gold), sorted(local)


def _rename_block_top3(words: list[str], a: int, b: int, decoys: Sequence[str]) -> None:
    """In place: rename the 3 most frequent words of ``words[a:b]`` to ``decoys``, in that block
    only, so the block's strict top 3 are the decoys. Ranks tie-break by first appearance; if
    the block's 3rd and 4th words tie, one occurrence of the 4th also becomes the 3rd decoy."""
    block = words[a:b]
    count = Counter(block)
    first: dict[str, int] = {}
    for i, w in enumerate(block):
        first.setdefault(w, i)
    ranked = sorted(count, key=lambda w: (-count[w], first[w]))
    rename = dict(zip(ranked[:3], decoys))
    new = [rename.get(w, w) for w in block]
    if len(ranked) > 3 and count[ranked[2]] == count[ranked[3]]:
        new[new.index(ranked[3])] = decoys[2]
    words[a:b] = new


def fwe_swap(context: str, gold: Sequence[str], variant: str, seed: Any) -> tuple[str, dict[str, list[str]]]:
    """Head/tail conflict rewrite (``swap_<where><K>``); return (context, decoys by block)."""
    spans = [m.span() for m in FWE_WORD.finditer(context)]
    old = [context[a:b] for a, b in spans]
    n = len(old)
    where, k = re.fullmatch(r"swap_(head|tail|both|mid)(\d+)", variant).groups()
    k = int(k)
    if FWE_SWAP_FRACTION * k > n:
        raise ValueError(f"FWE {variant} (seed {seed}): {n} words is too few for a {k}-word block")
    rng = random.Random(f"ruler-fwe-{variant}-{seed}")
    taken = set(old)
    sets = dict(zip(("head", "tail", "mid"), (_fresh_words(rng, 3, taken) for _ in range(3))))
    blocks = {"head": (0, k), "tail": (n - k, n), "mid": ((n - k) // 2, (n - k) // 2 + k)}
    used = {"head": ["head"], "tail": ["tail"], "both": ["head", "tail"], "mid": ["mid"]}[where]
    new = list(old)
    for name in used:
        _rename_block_top3(new, *blocks[name], sets[name])
    assert len(new) == n
    if _top3_strict(new) != set(gold):
        raise ValueError(f"FWE {variant} (seed {seed}): the gold is not the strict top 3")
    for name in used:
        a, b = blocks[name]
        if _top3_strict(new[a:b]) != set(sets[name]):
            raise ValueError(f"FWE {variant} (seed {seed}): the {name} block's top 3 are not its decoys")
    out, pos = [], 0
    for (a, b), w in zip(spans, new):
        out += [context[pos:a], w]
        pos = b
    out.append(context[pos:])
    return "".join(out), {name: sets[name] for name in used}


def fwe_shuffle(context: str, gold: Sequence[str], seed: Any) -> str:
    """The context with its coded words in a new order seeded by the instance (``shuffle``)."""
    spans = [m.span() for m in FWE_WORD.finditer(context)]
    new = [context[a:b] for a, b in spans]
    random.Random(f"ruler-fwe-shuffle-{seed}").shuffle(new)
    if _top3_strict(new) != set(gold):
        raise ValueError(f"FWE shuffle (seed {seed}): the gold is not the strict top 3")
    out, pos = [], 0
    for (a, b), w in zip(spans, new):
        out += [context[pos:a], w]
        pos = b
    out.append(context[pos:])
    return "".join(out)


def fwe_ablate(doc: dict[str, Any], variant: str, index: int) -> dict[str, Any]:
    """An FWE data row with its context rewritten by ``variant``."""
    seed = doc.get("index", index)
    gold = list(doc.get("outputs") or doc.get("answer") or [])
    if variant == "shuffle":
        ctx, new_gold, decoys, extra = fwe_shuffle(doc["context"], gold, seed), gold, [], {}
    elif variant.startswith("swap_"):
        ctx, by_block = fwe_swap(doc["context"], gold, variant, seed)
        new_gold, decoys = gold, sorted(w for ws in by_block.values() for w in ws)
        extra = {"fwe_decoys": by_block}
    else:
        ctx, new_gold, decoys = fwe_rewrite(doc["context"], gold, variant, seed)
        extra = {}
    return {
        **doc,
        "input": doc["input"].replace(doc["context"], ctx, 1),
        "context": ctx,
        "outputs": new_gold,
        "answer": new_gold,
        "decoys": decoys,
        **extra,
    }


#: VT ablations (#107). All use the data row's example re-drawn per instance, as `:v3` does.
VT_VARIANTS = ("vt_fmt", "vt_late", "vt_name5", "vt_instr", "vt_3shot")
VT_EXAMPLE_ANSWER = re.compile(r"Answer: According to the chain\(s\).*?they are:\s*(.+?)\s*$", re.S)
VT_FORMAT_INSTRUCTION = "Answer with the variable names, separated by spaces."


def vt_prompt(question: str, example: str, variant: str, redraw) -> str:
    """The VT prompt for an ablation; ``redraw(example, seed_suffix, name_len)`` re-draws it.

    - ``vt_fmt``: one example whose answer has another format ("Answer: VAR QPE, VAR SEJ, ..."),
      so it never contains the real answer prefix "... they are:".
    - ``vt_late``: one example placed right before the question instead of at the start.
    - ``vt_name5``: one example with 5-letter names, like the real variables.
    - ``vt_instr``: no example; a format instruction before the question.
    - ``vt_3shot``: three examples, each re-drawn.
    """
    if variant == "vt_instr":
        q = question.rfind("Question:")
        return question[:q] + VT_FORMAT_INSTRUCTION + " " + question[q:]
    if variant == "vt_3shot":
        shots = [redraw(example, j, None) for j in range(3)]
        return "\n\n".join(shots) + "\n\n" + question
    ex = redraw(example, 0, 5 if variant == "vt_name5" else None)
    if variant == "vt_fmt":
        m = VT_EXAMPLE_ANSWER.search(ex)
        if m is None:
            raise ValueError("VT example in an unexpected shape")
        names = m.group(1).split()
        ex = ex[: m.start()] + "Answer: " + ", ".join(f"VAR {n}" for n in names)
    if variant == "vt_late":
        q = question.rfind("Question:")
        return question[:q] + ex + "\n\n" + question[q:]
    return ex + "\n\n" + question


#: VT tracking ablations, on top of `:v3`: does the model follow the chain, or list every
#: variable it saw? RULER's VT haystack holds only the gold chain's names, and VT scores
#: recall, so listing every ``VAR`` name scores full marks without tracking anything.
#: - ``vt_distract``: VT_DISTRACTOR_CHAINS more chains of the same length, each with its own
#:   names and value, interleaved with the gold chain (upstream RULER's ``num_chains``).
#: - ``vt_norhs``: every assignment loses its right-hand side (``VAR X = 12345`` becomes
#:   ``VAR X``), so the query value appears nowhere and the task cannot be solved.
#: - ``vt_distract_norhs``: both.
#: - ``vt_split135``: the instance's own 5 variables rewired into two chains, interleaved in
#:   the text: statements 1, 3, 5 (in order of appearance) form the queried chain from the
#:   query value, and 2, 4 a second chain from a new value. The gold is the 3 names of the
#:   first, the second's 2 are the ``vt_distractors``, and the answer prefix says 3 variables.
#:   Naming every variable, or the 5 statements after the value, no longer gets the exact set.
#: - ``vt_split123``: the same with the queried chain at statements 1, 2, 3 and the other at
#:   4, 5, a contrast where reading the first statements after the value is right.
VT_TRACK_VARIANTS = ("vt_distract", "vt_norhs", "vt_distract_norhs", "vt_split135", "vt_split123")
VT_DISTRACTOR_CHAINS = 4
VT_STATEMENT = re.compile(r"VAR ([A-Z]+) = (VAR [A-Z]+|\d+)")


def vt_track(doc: dict[str, Any], variant: str, index: int) -> dict[str, Any]:
    """A VT data row with its haystack rewritten by ``variant`` (see VT_TRACK_VARIANTS).

    Distractor statements go at the start of noise lines, as the data's own statements do,
    each chain in order down the text at random lines drawn from the instance index. Noise
    lines are removed until as many characters are gone as were added, so the text keeps
    about its nominal length. The gold answer is unchanged; the row gains ``vt_distractors``.
    """
    if variant not in VT_TRACK_VARIANTS:
        raise ValueError(f"unknown VT tracking variant {variant!r}")
    seed = doc.get("index", index)
    ctx = doc["context"]
    lines = ctx.split("\n")
    gold_lines = [k for k, line in enumerate(lines) if VT_STATEMENT.search(line)]
    statements = [VT_STATEMENT.search(lines[k]) for k in gold_lines]
    if len(gold_lines) < 2 or len(statements) != len({m.group(1) for m in statements}):
        raise ValueError(f"VT row {seed}: not one chain of distinct variables")
    hops = len(gold_lines)
    distractors: list[str] = []
    if variant in ("vt_split135", "vt_split123"):
        return _vt_split(doc, variant, seed, lines, gold_lines, statements)
    if variant in ("vt_distract", "vt_distract_norhs"):
        rng = random.Random(f"ruler-vt-track-{seed}")
        taken = {m.group(1) for m in statements} | {"VAR"}
        values = {str(doc.get("query", ""))}
        width = len(statements[0].group(1))
        noise = [k for k in range(1, len(lines)) if k not in gold_lines]
        slots = rng.sample(noise, VT_DISTRACTOR_CHAINS * hops)
        added = 0
        for c in range(VT_DISTRACTOR_CHAINS):
            names = []
            for _ in range(hops):
                while (n := "".join(rng.choices(string.ascii_uppercase, k=width))) in taken:
                    pass
                taken.add(n)
                names.append(n)
            while (value := str(rng.randint(10000, 99999))) in values:
                pass
            values.add(value)
            distractors += names
            rhs = [value] + [f"VAR {n}" for n in names[:-1]]
            chain_slots = sorted(slots[c * hops : (c + 1) * hops])
            for k, name, r in zip(chain_slots, names, rhs, strict=True):
                # The data writes "VAR X = 12345 " and "VAR Y = VAR X  " before the noise.
                stmt = f"VAR {name} = {r} " + ("" if r.isdigit() else " ")
                body = lines[k].lstrip(" ")
                lines[k] = lines[k][: len(lines[k]) - len(body)] + stmt + body
                added += len(stmt)
        used = set(gold_lines) | set(slots)
        spare = [k for k in range(1, len(lines)) if k not in used]
        rng.shuffle(spare)
        drop = set()
        for k in spare:
            if added <= 0:
                break
            drop.add(k)
            added -= len(lines[k]) + 1
        lines = [line for k, line in enumerate(lines) if k not in drop]
    new_ctx = "\n".join(lines)
    if variant in ("vt_norhs", "vt_distract_norhs"):
        new_ctx = VT_STATEMENT.sub(lambda m: f"VAR {m.group(1)}", new_ctx)
    if doc["input"].count(ctx) != 1:
        raise ValueError(f"VT row {seed}: the context is not in the input exactly once")
    return {
        **doc,
        "input": doc["input"].replace(ctx, new_ctx, 1),
        "context": new_ctx,
        "vt_distractors": distractors,
    }


def _vt_split(doc, variant, seed, lines, gold_lines, statements) -> dict[str, Any]:
    """``vt_split135`` / ``vt_split123``: the 5 chain statements rewired into two chains, see
    VT_TRACK_VARIANTS. Only right-hand sides and the answer prefix's count change."""
    ctx = doc["context"]
    names = [m.group(1) for m in statements]  # in order of appearance = chain order
    if [m.group(2) for m in statements[1:]] != [f"VAR {n}" for n in names[:-1]]:
        raise ValueError(f"VT row {seed}: the chain is not in order down the text")
    if len(names) != 5:
        raise ValueError(f"VT row {seed}: {len(names)} chain statements, not 5")
    pos_a = [0, 2, 4] if variant == "vt_split135" else [0, 1, 2]
    pos_b = [k for k in range(len(names)) if k not in pos_a]
    query = str(doc.get("query", ""))
    if statements[0].group(2) != query:
        raise ValueError(f"VT row {seed}: the chain does not start at the query value")
    rng = random.Random(f"ruler-vt-split-{seed}")
    while (value := str(rng.randint(10000, 99999))) == query or value in ctx:
        pass
    for chain, root in ((pos_a, query), (pos_b, value)):
        for j, k in enumerate(chain):
            rhs = root if j == 0 else f"VAR {names[chain[j - 1]]}"
            m = statements[k]
            line = lines[gold_lines[k]]
            # The data writes "VAR X = 12345 " and "VAR Y = VAR X  " before the noise.
            rest = line[m.end() :].lstrip(" ")
            stmt = f"VAR {names[k]} = {rhs} " + ("" if rhs.isdigit() else " ")
            lines[gold_lines[k]] = line[: m.start()] + stmt + rest
    new_ctx = "\n".join(lines)
    gold = [names[k] for k in pos_a]
    if doc["input"].count(ctx) != 1:
        raise ValueError(f"VT row {seed}: the context is not in the input exactly once")
    new_input = doc["input"].replace(ctx, new_ctx, 1)
    head, tail = new_input[: len(new_input) - 400], new_input[len(new_input) - 400 :]
    count = re.compile(rf"\b{len(names)} variables are ass(?:gi|ig)ned the value {re.escape(query)}\b")
    if len(count.findall(tail)) != 1:
        raise ValueError(f"VT row {seed}: no single answer prefix with the variable count")
    tail = count.sub(lambda m: m.group(0).replace(f"{len(names)} variables", f"{len(gold)} variables", 1), tail)
    return {
        **doc,
        "input": head + tail,
        "context": new_ctx,
        "outputs": gold,
        "answer": gold,
        "num_v": len(gold),
        "vt_distractors": [names[k] for k in pos_b],
    }


@dataclass(frozen=True, slots=True)
class VTDistractorScorer(Scorer):
    """Fraction of an instance's distractor variables named in the answer (0 without any)."""

    name: str = "vt_distractor_recall"

    def score(self, instance: Instance, output: LMOutput) -> float:
        names = (instance.metadata or {}).get("vt_distractors") or []
        if not names or output.text is None:
            return 0.0
        text = output.text.lower()
        return sum(n.lower() in text for n in names) / len(names)


@dataclass(frozen=True, slots=True)
class VTExactSetScorer(Scorer):
    """1 when the answer names every gold variable and no distractor, else 0."""

    name: str = "vt_exact_set"

    def score(self, instance: Instance, output: LMOutput) -> float:
        if output.text is None or not instance.gold_answer:
            return 0.0
        text = output.text.lower()
        gold = instance.gold_answer
        gold = gold if isinstance(gold, list) else [gold]
        names = (instance.metadata or {}).get("vt_distractors") or []
        all_gold = all(str(g).lower() in text for g in gold)
        return float(all_gold and not any(n.lower() in text for n in names))


# Worked-example copying (VT ``:v3_copy``/``:v3_copy_alt``, CWE ``:copy``/``:copy_alt``). The
# same instance is asked twice, after worked example A and after a different example B. A
# model that solves the instance gives the same answer both times; one that copies the
# example's answer changes its answer with the example. ``example_copy`` scores how much of
# the shown example's answer the output repeats.

#: A CWE numbered-list item: ``12. word`` (a word may have spaces or hyphens, never digits).
CWE_ITEM = re.compile(r"(\d+)\. ([^\d\n]+?)(?= \d+\. |\n|$)")


def example_answer_words(example: str, task_type: str) -> list[str]:
    """The answer of a VT or CWE worked example: the names after ``they are:`` (VT) or the
    numbered words after ``are:`` (CWE). Raises ``ValueError`` when there is none."""
    head, sep, tail = example.rpartition("are:")
    words = tail.split() if task_type == "vt" else [m.group(2).strip() for m in CWE_ITEM.finditer(tail)]
    if not sep or not words:
        raise ValueError(f"no answer in the {task_type} worked example: {example[-200:]!r}")
    return words


def cwe_swap_example(example: str, seed: Any) -> str:
    """CWE example B: worked example A with its 10 answer words and 10 of its rare words
    swapped, in the list and in the answer, so its words are the same real words but its
    answer is 10 words A listed as rare. Checked: B's 10 most frequent words, strictly, are
    its answer, and none of A's answer words."""
    body, sep, answer = example.rpartition("\nQuestion:")
    if not sep:
        raise ValueError(f"not a CWE worked example: {example[:200]!r}")
    old = example_answer_words(example, "cwe")
    counts = Counter(m.group(2).strip() for m in CWE_ITEM.finditer(body))
    if len(old) != 10 or {w for w, _ in counts.most_common(10)} != set(old):
        raise ValueError(f"CWE example (seed {seed}): its answer is not its top 10")
    rare = sorted(w for w in counts if w not in old)
    new = random.Random(f"ruler-cwe-example-{seed}").sample(rare, len(old))
    swap = {**dict(zip(old, new)), **dict(zip(new, old))}

    def rename(text: str) -> str:
        return CWE_ITEM.sub(lambda m: f"{m.group(1)}. {swap.get(m.group(2).strip(), m.group(2))}", text)

    out = rename(body) + sep + answer.rpartition("are:")[0] + "are:" + rename(answer.rpartition("are:")[2])
    after = Counter(m.group(2).strip() for m in CWE_ITEM.finditer(out.rpartition("\nQuestion:")[0]))
    top = after.most_common(11)
    if {w for w, _ in top[:10]} != set(new) or top[9][1] <= top[10][1]:
        raise ValueError(f"CWE example (seed {seed}): the swapped answer is not the strict top 10")
    if example_answer_words(out, "cwe") != new:
        raise ValueError(f"CWE example (seed {seed}): the swapped answer was not rewritten")
    return out


@dataclass(frozen=True, slots=True)
class ExampleCopyScorer(Scorer):
    """Fraction of the shown worked example's answer words (those that are not also gold
    answers) that the output names; 0 when the instance has none."""

    name: str = "example_copy"

    def score(self, instance: Instance, output: LMOutput) -> float:
        gold = instance.gold_answer if isinstance(instance.gold_answer, list) else [instance.gold_answer]
        gold_lc = {str(g).lower() for g in gold}
        words = [w for w in (instance.metadata or {}).get("example_answers") or [] if w.lower() not in gold_lc]
        if not words or output.text is None:
            return 0.0
        text = output.text.lower()
        return sum(w.lower() in text for w in words) / len(words)


#: Gold documents of each RULER QA instance (scripts/internal/build_ruler_qa_gold_docs.py).
QA_GOLD_DOCS = Path(__file__).with_name("ruler_qa_gold_docs.json")
QA_DOCUMENT = re.compile(r"Document (\d+):\n")


@functools.cache
def _qa_gold_index() -> dict[str, Any]:
    return json.loads(QA_GOLD_DOCS.read_text())


def _qa_normalize(s: str) -> str:
    """The QA scorer's normalization (ruler._normalize_answer), for the leak check."""
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_drop_gold(doc: dict[str, Any], task_type: str, length: int, index: int) -> dict[str, Any]:
    """A QA data row without its gold documents, the rest renumbered 1..n.

    The row gains ``dropped_gold_docs`` (the removed documents' original numbers) and
    ``answer_in_remaining_docs`` (whether a gold answer, normalized as the scorer does, is
    still a substring of a remaining document).
    """
    from olmo_eval.data.ruler_loader import RULER_DATA_REVISION

    index_data = _qa_gold_index()
    if index_data["ruler_data_revision"] != RULER_DATA_REVISION:
        raise ValueError(
            "ruler_qa_gold_docs.json was built for another allenai/ruler_data revision"
        )
    key = f"{task_type}/{length}/{doc.get('index', index)}"
    entry = index_data["gold"].get(key)
    if entry is None:
        raise ValueError(f"{key}: no gold documents recorded")
    if hashlib.sha1(str(doc.get("question", "")).encode()).hexdigest()[:12] != entry["question"]:
        raise ValueError(f"{key}: the row's question is not the one the gold index was built from")
    context = doc["context"]
    parts = QA_DOCUMENT.split(context)
    head, numbers, texts = parts[0], [int(n) for n in parts[1::2]], parts[2::2]
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError(f"{key}: documents are not numbered 1..n")
    gold = set(entry["docs"])
    if not gold or not gold <= set(numbers):
        raise ValueError(f"{key}: gold documents {sorted(gold)} not among 1..{len(numbers)}")
    # Each document keeps its text; the separators after them keep their positions, so the
    # last document still ends the context without one.
    seps = [t[len(t.rstrip()) :] for t in texts]
    kept = [t.rstrip() for n, t in zip(numbers, texts, strict=True) if n not in gold]
    if not kept:
        raise ValueError(f"{key}: no documents left once the gold ones are removed")
    seps = seps[: len(kept) - 1] + seps[-1:]
    new_context = head + "".join(
        f"Document {i}:\n{t}{sep}" for i, (t, sep) in enumerate(zip(kept, seps, strict=True), 1)
    )
    if doc["input"].count(context) != 1:
        raise ValueError(f"{key}: the context does not occur exactly once in the input")
    answers = [_qa_normalize(str(a)) for a in (doc.get("outputs") or doc.get("answer") or [])]
    leak = any(a and a in _qa_normalize(t) for a in answers for t in kept)
    return {
        **doc,
        "input": doc["input"].replace(context, new_context, 1),
        "context": new_context,
        "dropped_gold_docs": sorted(gold),
        "answer_in_remaining_docs": leak,
    }
