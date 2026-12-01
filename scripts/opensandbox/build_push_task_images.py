#!/usr/bin/env python3
"""Build and push prebuilt task images from a Terminal-Bench dataset on Linux."""

import argparse
import os
import subprocess
from pathlib import Path

from olmo_eval.evals.external.benchmarks.terminal_bench.eval import TERMINAL_BENCH_DATASET
from olmo_eval.evals.external.benchmarks.terminal_bench.loader import TerminalBenchLoader
from olmo_eval.evals.external.benchmarks.terminal_bench.tblite import TBLITE_DATASET
from olmo_eval.harness.sandbox.image import _remote_image_exists
from olmo_eval.harness.sandbox.opensandbox_image import task_image

_DATASETS = {dataset.name: dataset for dataset in (TBLITE_DATASET, TERMINAL_BENCH_DATASET)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=TBLITE_DATASET.name, choices=sorted(_DATASETS))
    parser.add_argument("--repo-path", type=Path)
    parser.add_argument("--repo-ref")
    parser.add_argument("--runtime", default="podman", choices=("podman", "docker"))
    parser.add_argument("--registry", default=os.environ.get("OLMO_OPENSANDBOX_TASK_REGISTRY"))
    parser.add_argument("task_ids", nargs="+")
    args = parser.parse_args()
    if not args.registry:
        parser.error("Set OLMO_OPENSANDBOX_TASK_REGISTRY or pass --registry")

    dataset = _DATASETS[args.dataset]
    loader = TerminalBenchLoader(
        repo_url=dataset.repo_url, default_ref=dataset.repo_ref, dataset_version=dataset.version
    )
    repo = args.repo_path or loader.ensure_repo(Path(dataset.cache_dir), args.repo_ref)
    tasks = loader.load_tasks(repo, args.task_ids)
    missing = set(args.task_ids) - {task.task_id for task in tasks}
    if missing:
        parser.error(f"Could not load tasks: {', '.join(sorted(missing))}")

    for task in tasks:
        if not task.needs_build:
            print(f"{task.task_id}: already has a registry base image", flush=True)
            continue
        assert task.build_context is not None
        context = Path(task.build_context).resolve()
        image, dockerfile = task_image(context, registry=args.registry)
        if _remote_image_exists(args.runtime, image):
            print(f"{task.task_id}: {image} already present", flush=True)
            continue
        print(f"{task.task_id}: building {image}", flush=True)
        subprocess.run(
            [args.runtime, "build", "--platform=linux/amd64", "-t", image, "-f", "-", str(context)],
            input=dockerfile,
            text=True,
            check=True,
        )
        subprocess.run([args.runtime, "push", image], check=True)


if __name__ == "__main__":
    main()
