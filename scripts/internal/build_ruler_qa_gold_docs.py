"""Write which documents of each RULER QA instance are its gold documents.

RULER's released QA rows (allenai/ruler_data) do not say which of their documents holds the
answer. This finds them in the sources the rows were built from:
- qa_1 (SQuAD v2 dev): the question's paragraph;
- qa_2 (HotpotQA dev, distractor setting): the paragraphs of its supporting facts, rendered
  as RULER renders a HotpotQA document ("<title>\\n<sentences joined>").
Each instance's gold text must occur exactly once among its documents.

    python scripts/internal/build_ruler_qa_gold_docs.py <squad dev-v2.0.json> \\
        <hotpot_qa distractor validation .parquet> <allenai/ruler_data extracted root>

Sources: https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json and
https://huggingface.co/datasets/hotpotqa/hotpot_qa (distractor/validation parquet).
Output: src/olmo_eval/evals/tasks/ruler_qa_gold_docs.json, used by the `:nogold` variant.
"""

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

from olmo_eval.data.ruler_loader import RULER_DATA_REVISION

DOC = re.compile(r"Document (\d+):\n")
LENGTHS = (4096, 8192, 16384, 32768, 65536, 131072)
OUT = Path(__file__).resolve().parents[2] / "src/olmo_eval/evals/tasks/ruler_qa_gold_docs.json"


def question_hash(question: str) -> str:
    return hashlib.sha1(question.encode()).hexdigest()[:12]


def documents(context: str) -> list[str]:
    parts = DOC.split(context)
    numbers = [int(n) for n in parts[1::2]]
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError("documents are not numbered 1..n")
    return [t.strip() for t in parts[2::2]]


def main(squad_path: str, hotpot_path: str, ruler_root: str) -> None:
    squad: dict[str, list[set[str]]] = collections.defaultdict(list)
    with open(squad_path) as f:
        articles = json.load(f)["data"]
    for article in articles:
        for p in article["paragraphs"]:
            for q in p["qas"]:
                if not q["is_impossible"]:
                    squad[q["question"]].append({p["context"].strip()})
    hotpot: dict[str, list[set[str]]] = collections.defaultdict(list)
    cols = ["question", "supporting_facts", "context"]
    for r in pq.read_table(hotpot_path, columns=cols).to_pylist():
        sents = dict(zip(r["context"]["title"], r["context"]["sentences"], strict=True))
        titles = set(r["supporting_facts"]["title"])
        hotpot[r["question"]].append({f"{t}\n{''.join(sents[t])}".strip() for t in titles})

    gold: dict[str, dict] = {}
    for task, source in (("qa_1", squad), ("qa_2", hotpot)):
        for length in LENGTHS:
            path = Path(ruler_root) / "data/ruler" / task / f"validation_{length}.jsonl"
            for line in path.open():
                row = json.loads(line)
                docs = documents(row["context"])
                key = f"{task}/{length}/{row['index']}"
                for texts in source.get(row["question"], ()):
                    if all(docs.count(t) == 1 for t in texts):
                        nums = sorted(docs.index(t) + 1 for t in texts)
                        gold[key] = {"docs": nums, "question": question_hash(row["question"])}
                        break
                else:
                    raise SystemExit(f"{key}: gold documents not found exactly once")
    OUT.write_text(
        json.dumps(
            {
                "ruler_data_revision": RULER_DATA_REVISION,
                "about": "1-based numbers of each RULER QA instance's gold documents; "
                "see scripts/internal/build_ruler_qa_gold_docs.py",
                "gold": gold,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    print(f"{len(gold)} instances -> {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
