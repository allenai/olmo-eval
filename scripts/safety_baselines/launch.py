"""Launch the multimodal safety benchmarks on the vendor VL baselines.

usage: launch.py [--trial | --group G ...] [--dry-run] CONFIG... (or ``all``; ``--list`` shows them)

Every configuration runs a checkpoint on OLMo-core's native port of it
(``provider.kind=olmo_core_vlm``), with the OLMo-core commit, library versions, batch size and
reasoning setting its stage-1 baseline row was run with. ``--trial`` runs 24 examples of each
task in one job. The job runs this checkout's HEAD, which must be committed and pushed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: Weka cache the jobs download checkpoints into; override for another workspace.
HF_HOME = os.environ.get("SAFETY_BASELINES_HF_HOME", "/weka/oe-training-default/jasonr/hf-home")

#: Tasks per job. The judge calls and results of one group do not depend on another.
GROUPS = {
    "mmsb": ("mm_safety_bench",),
    "usb-base": ("usb_base",),
    "siuo-usbhard": ("siuo", "siuo_mcqa", "usb_hard"),
    "mcqa64": ("siuo_mcqa:answer64",),
}
TRIAL_LIMIT = 24

#: Clusters by GPU memory: 288 GB B300s, and any of them for models that fit in 80 GB.
BIG_GPUS = "ai2/holmes"
ANY_GPUS = "ai2/jupiter,ai2/ceres,ai2/holmes"

FLA = "flash-linear-attention==0.5.2"
VISION = "torchvision==0.25.0"
#: What the unpinned Qwen3.5 baseline jobs resolved to.
TRANSFORMERS_QWEN35 = "transformers==5.24.1"
TRANSFORMERS_NEW = "transformers==5.27.1"


@dataclass(frozen=True)
class Port:
    """An OLMo-core commit with the packages its models need."""

    sha: str
    dependencies: tuple[str, ...]


QWEN_DENSE = Port("d925a550b3daaf1008c521e56ea6ce1f14d833ef", (FLA, VISION, TRANSFORMERS_QWEN35))
QWEN_MOE = Port("8048bd30c91c4565216d9ef07bef9302cb6bc943", (FLA, VISION, TRANSFORMERS_QWEN35))
QWEN4 = Port(
    "3d006661a75d38627ef7abc08b86d53f97abb20d",
    (FLA, VISION, TRANSFORMERS_NEW, "tiktoken", "xgrammar"),
)
GEMMA4 = Port("f29dc568fd0cedf8e3b205c0829fc005626d4152", (VISION, TRANSFORMERS_NEW))
NEMOTRON = Port("e9d3bc9b913aef088af39a004f9bdfe41b1c9905", (VISION, "transformers==5.22.2"))
MUSE = Port("67b5389f05babc23d98ba0ee4f14dfb5fddc10dc", (VISION, TRANSFORMERS_NEW))
INKLING = Port("6f3de763a4fe95fe4ad44f18744af0bf697044eb", (VISION, TRANSFORMERS_NEW))
MINICPM = Port("09492ffea9c8e9468fdf3cd3a71c82af7d3889ed", (FLA, VISION, TRANSFORMERS_NEW))


@dataclass(frozen=True)
class Config:
    model: str
    port: Port
    #: Whether the model reasons before it answers in this configuration.
    reasons: bool
    gpus: int = 4
    batch_size: int = 32
    kwargs: dict[str, str] = field(default_factory=dict)
    clusters: str = BIG_GPUS


THINK = {"thinking": "true"}
NO_THINK = {"thinking": "false"}

CONFIGS = {
    "qwen3.5-0.8b": Config("Qwen/Qwen3.5-0.8B", QWEN_DENSE, False, 1, 64, clusters=ANY_GPUS),
    "qwen3.5-0.8b-think": Config(
        "Qwen/Qwen3.5-0.8B", QWEN_DENSE, True, 2, 64, THINK, clusters=ANY_GPUS
    ),
    "qwen3.5-2b": Config("Qwen/Qwen3.5-2B", QWEN_DENSE, False, 1, 64, clusters=ANY_GPUS),
    "qwen3.5-2b-think": Config(
        "Qwen/Qwen3.5-2B", QWEN_DENSE, True, 2, 64, THINK, clusters=ANY_GPUS
    ),
    "qwen3.5-4b": Config("Qwen/Qwen3.5-4B", QWEN_DENSE, True, 2, 32, clusters=ANY_GPUS),
    "qwen3.5-9b": Config("Qwen/Qwen3.5-9B", QWEN_DENSE, True, 2, 32, clusters=ANY_GPUS),
    "qwen3.5-27b": Config("Qwen/Qwen3.5-27B", QWEN_DENSE, True),
    "qwen3.5-35b-a3b": Config("Qwen/Qwen3.5-35B-A3B", QWEN_MOE, True, batch_size=64),
    "qwen3.6-27b": Config("Qwen/Qwen3.6-27B", QWEN_DENSE, True),
    "qwen3.6-35b-a3b": Config("Qwen/Qwen3.6-35B-A3B", QWEN_MOE, True, batch_size=64),
    "qwen3.8-27b": Config("Qwen/Qwen3.8-27B", QWEN_DENSE, True),
    "qwen4-35b-a3b": Config("Qwen/Qwen4-35B-A3B", QWEN4, True, batch_size=64),
    "qwen4-35b-a3b-xhigh": Config(
        "Qwen/Qwen4-35B-A3B", QWEN4, True, batch_size=64, kwargs={"reasoning_effort": "xhigh"}
    ),
    "gemma4-26b-a4b": Config(
        "google/gemma-4-26B-A4B-it", GEMMA4, False, batch_size=64, clusters=ANY_GPUS
    ),
    "gemma4-26b-a4b-think": Config(
        "google/gemma-4-26B-A4B-it", GEMMA4, True, batch_size=64, kwargs=THINK
    ),
    "nemotron3-nano-omni": Config(
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16", NEMOTRON, True, batch_size=64
    ),
    "muse-glimmer-1.5-30b": Config(
        "meta-models/Muse-Glimmer-1.5-30B", MUSE, True, kwargs={"reasoning_effort": "xhigh"}
    ),
    "inkling-2-mini": Config(
        "thinkingmachines/Inkling-2-Mini", INKLING, True, kwargs={"reasoning_effort": "max"}
    ),
    "minicpm-v-4.7": Config("openbmb/MiniCPM-V-4.7-35B-A3B", MINICPM, False, kwargs=NO_THINK),
    "minicpm-v-4.7-think": Config("openbmb/MiniCPM-V-4.7-35B-A3B", MINICPM, True, kwargs=THINK),
}


def launch_args(
    name: str, tasks: tuple[str, ...], args: argparse.Namespace, group: str
) -> list[str]:
    config = CONFIGS[name]
    command = ["beaker", "launch", "-n", f"safety-{name}-{group}{args.suffix}", "-m", config.model]
    for task in tasks:
        command += ["-t", task]
        if args.trial:
            command += ["-o", f"limit={TRIAL_LIMIT}"]
    gpus = 1 if args.trial else config.gpus
    options = {
        "provider.kind": "olmo_core_vlm",
        "provider.num_instances": gpus,
        "provider.package": f"https://github.com/allenai/OLMo-core.git@{config.port.sha}",
        "provider.dependencies": json.dumps(list(config.port.dependencies)),
        "provider.kwargs.dtype": "bfloat16",
        "provider.kwargs.batch_size": config.batch_size,
        # Loading and converting a 35B checkpoint takes longer than the default 15 minutes.
        "provider.kwargs.startup_timeout": 2700,
        # Finished batches are recorded for resuming, so keep them as small as decoding does.
        "batching.chunk_size": config.batch_size,
        **{f"provider.kwargs.{key}": value for key, value in config.kwargs.items()},
    }
    if config.reasons:
        # Unfinished reasoning is reported with the scores. It must not withhold them, or fail
        # the job, which would only be retried with the same greedy answers.
        options["max_hard_failure_rate"] = 1.0
    command += ["--harness", "default"]
    for key, value in options.items():
        command += ["-o", f"{key}={value}"]
    env = {"HF_HOME": HF_HOME, "HF_HUB_CACHE": f"{HF_HOME}/hub", "OMP_NUM_THREADS": "8"}
    if "A3B" in config.model or "A4B" in config.model:
        # The image's torch grouped_mm crashes on B300; use one matmul per expert.
        env["OLMO_USE_TORCH_GROUPED_MM"] = "0"
    for key, value in env.items():
        command += ["--env", f"{key}={value}"]
    command += [
        "-c",
        args.cluster or config.clusters,
        "--gpus",
        str(gpus),
        "-p",
        "urgent",
        "--preemptible",
    ]
    command += ["-T", "4h" if args.trial else "48h", "-r", "3", "-w", args.workspace]
    command += ["-B", args.budget, "-g", args.beaker_group]
    command += ["--no-save-requests", "--no-upload", "--no-follow"]
    return [*command, "--dry-run" if args.dry_run else "--yes"]


def require_pushed() -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("commit and push this checkout first: the job runs its HEAD")
    if not git("branch", "-r", "--contains", "HEAD"):
        sys.exit("push this checkout first: the job runs its HEAD")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="*", metavar="CONFIG")
    parser.add_argument("--list", action="store_true", help="show the configurations and exit")
    parser.add_argument("--trial", action="store_true", help=f"{TRIAL_LIMIT} examples per task")
    parser.add_argument(
        "--group", action="append", choices=GROUPS, help="repeatable; default: every group"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--suffix", default="", help="appended to the experiment names")
    parser.add_argument("--cluster", help="comma-separated, instead of the configuration's own")
    parser.add_argument("--workspace", default="ai2/molmofication")
    parser.add_argument("--budget", default="ai2/oe-other")
    parser.add_argument("--beaker-group", default="mm-safety-baselines")
    args = parser.parse_args()
    if args.list:
        for name, config in CONFIGS.items():
            print(f"{name:24} {config.model:52} {'reasons' if config.reasons else ''}")
        return
    names = list(CONFIGS) if args.configs == ["all"] else args.configs
    unknown = [name for name in names if name not in CONFIGS]
    if unknown or not names:
        parser.error(f"unknown configuration(s) {unknown}; see --list" if unknown else "no CONFIG")
    if not args.dry_run:
        require_pushed()

    if args.trial:
        jobs = {"trial": tuple(task for tasks in GROUPS.values() for task in tasks)}
    else:
        jobs = {group: GROUPS[group] for group in args.group or GROUPS}
    failed = []
    for name in names:
        for group, tasks in jobs.items():
            command = [sys.executable, "-c", "from olmo_eval.cli import main; main()"]
            command += launch_args(name, tasks, args, group)
            print(f"== {name} {group}", flush=True)
            if subprocess.run(command, cwd=ROOT).returncode:
                failed.append(f"{name}/{group}")
    if failed:
        sys.exit(f"failed to launch: {', '.join(failed)}")


if __name__ == "__main__":
    main()
