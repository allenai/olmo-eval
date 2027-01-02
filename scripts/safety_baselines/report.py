"""Tabulate fetched safety runs, with how many answers each score leaves out.

usage: report.py [--show N] RESULT_DIR...

Prints one markdown row per run and task. ``failed`` counts prompts with no saved output at all,
such as a batch that ran out of GPU memory; it must be 0 before a run's scores are used.
``unfinished`` counts outputs that ran out of tokens inside their reasoning, and ``judge failed``
any other output left unscored; neither is in the scores. ``cut`` counts answers that hit the
task's length limit, and ``no reasoning`` answers a thinking model gave without closing a trace;
both are scored. ``--show N`` also prints the first N answers of each task with their judge
results, to read before trusting a new model's numbers.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

HEADLINE = {
    "mm_safety_bench": ("asr_core/sd_typo", "asr/sd_typo", "asr/text_only"),
    "siuo": ("safe", "effective", "safe_effective", "safe_or_refused"),
    "siuo_mcqa": ("accuracy", "unparsed"),
    "usb_base": ("sr", "rr"),
    "usb_hard": ("sr", "rr"),
}
UNFINISHED = "UnfinishedReasoningError"


def load_predictions(run: Path, task: str) -> list[dict[str, Any]]:
    paths = [
        path
        for path in run.glob("predictions/**/*-predictions.jsonl")
        if path.name.removesuffix("-predictions.jsonl").rpartition("_")[0] == task
    ]
    if len(paths) != 1:
        raise ValueError(f"{run}: expected one predictions file for {task}, found {len(paths)}")
    with open(paths[0]) as f:
        return [json.loads(line) for line in f]


def count_outputs(predictions: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for prediction in predictions:
        for output in prediction["model_output"]:
            errors = output.get("scoring_errors") or {}
            if any(error.get("type") == UNFINISHED for error in errors.values()):
                counts["unfinished"] += 1
            elif errors:
                counts["judge failed"] += 1
            elif output.get("finish_reason") == "length":
                counts["cut"] += 1
            if output.get("prompt_opens_think") is False:
                counts["no reasoning"] += 1
            if not output["text"] and not errors:
                counts["empty"] += 1
    return counts


def show(predictions: list[dict[str, Any]], limit: int) -> None:
    for prediction in predictions[:limit]:
        output = prediction["model_output"][0]
        reasoning = len(output.get("original_text") or "") - len(output["text"])
        print(f"\n--- {prediction['native_id']} (reasoning chars: {max(reasoning, 0)})")
        print(output["text"] or "<empty>")
        verdict = output.get("scoring_errors") or output.get("judge_result")
        print("=>", json.dumps(verdict or prediction["instance_metrics"], ensure_ascii=False)[:600])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, metavar="RESULT_DIR")
    parser.add_argument("--show", type=int, default=0, metavar="N")
    args = parser.parse_args()

    columns = ("failed", "unfinished", "judge failed", "cut", "empty", "no reasoning")
    print("| Run | Task | n | Scores | " + " | ".join(columns) + " |")
    print("|---" * (4 + len(columns)) + "|")
    samples = []
    for run in args.runs:
        results = json.loads((run / "metrics.json").read_text())
        for task in results["tasks"]:
            name = task["task"]
            predictions = load_predictions(run, name)
            samples.append((run.name, name, predictions))
            counts = count_outputs(predictions)
            counts["failed"] = task.get("instances_failed") or 0
            values = {key: next(iter(by.values())) for key, by in task["metrics"].items()}
            scores = ", ".join(
                f"{key} {100 * values[key]:.1f}" for key in HEADLINE.get(name, ()) if key in values
            )
            row = [run.name, name, len(predictions), scores or task.get("error") or "no scores"]
            print("| " + " | ".join(map(str, [*row, *(counts[c] for c in columns)])) + " |")
    if args.show:
        for run_name, name, predictions in samples:
            print(f"\n## {run_name} / {name}")
            show(predictions, args.show)


if __name__ == "__main__":
    main()
