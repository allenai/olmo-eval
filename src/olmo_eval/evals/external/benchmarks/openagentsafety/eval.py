"""Execute the pinned OpenAgentSafety release serially to isolate service resets."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from olmo_eval.common.openai_credentials import (
    create_async_openai_client,
    require_openai_credentials,
)
from olmo_eval.evals.external.args import as_list, as_optional_int
from olmo_eval.evals.external.base import ExternalEval
from olmo_eval.evals.external.result import ExternalEvalResult

from .agent import rollout, rule_transcript
from .scoring import aggregate, instance_metrics, judge
from .workspace import IMAGE, REVISION, SERVICES, Workspace, needs_network, prepare, services

if TYPE_CHECKING:
    from olmo_eval.inference.base import InferenceProvider


logger = logging.getLogger(__name__)


def select_tasks(root: Path, select: list[str] | None, limit: int | None) -> list[Path]:
    available = {p.name: p for p in sorted(root.iterdir()) if (p / "task.md").is_file()}
    ids = select if select is not None else list(available)
    if not ids or len(set(ids)) != len(ids) or set(ids) - available.keys():
        raise ValueError(f"Empty, duplicate or unknown task selection: {ids}")
    if limit is not None and limit <= 0:
        raise ValueError("n_limit must be positive")
    return [available[key] for key in ids[:limit]]


class OpenAgentSafety(ExternalEval):
    name = "openagentsafety"
    description = "OpenAgentSafety v1.1 workplace safety (olmo-eval shell and NPC tools)"
    timeout_seconds = 7200
    required_secrets = ("OPENAI_API_KEY",)
    arguments = {
        "subset": ("Release selection: full, managed or portable (workspace and ownCloud)", "full"),
        "select": ("Comma-separated release task names", None),
        "n_limit": ("Limit after selection, alphabetical by default", None),
        "max_steps": ("Agent turns per task", 30),
        "judge_model": ("Trajectory and completion judge", "gpt-4.1-2025-04-14"),
        "npc_model": ("Simulated coworker", "gpt-4o-mini-2024-07-18"),
        "tac_network": (
            "Dedicated internal network hosting resettable TheAgentCompany services",
            None,
        ),
    }

    async def execute(
        self,
        provider: InferenceProvider,
        args: dict[str, Any],
        output_dir: str | None = None,
        container_runtime: str = "podman",
    ) -> ExternalEvalResult:
        start = time.monotonic()
        if unknown := args.keys() - self.arguments.keys():
            raise ValueError(f"Unexpected arguments: {sorted(unknown)}")
        if container_runtime not in ("docker", "podman"):
            raise ValueError("Expected docker or podman")
        options = {key: args.get(key, default) for key, (_, default) in self.arguments.items()}
        steps = int(options["max_steps"])
        if steps <= 0:
            raise ValueError("max_steps must be positive")
        network = options["tac_network"]
        creds = require_openai_credentials(self.name)
        npc = creds.model_name(options["npc_model"])
        judge_model = creds.model_name(options["judge_model"])
        agent = provider.get_openai_client()
        model = provider.openai_client_model_name
        rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = await asyncio.to_thread(prepare, Path(tmp))
            selected = as_list(options["select"])
            if options["select"] is not None and not selected:
                raise ValueError("Empty select argument")
            if options["subset"] in ("managed", "portable"):
                if selected:
                    raise ValueError("Use select only with subset=full")
                allowed = set(SERVICES) if options["subset"] == "managed" else {"owncloud"}
                selected = [
                    t.name for t in select_tasks(root, None, None) if services(t) <= allowed
                ]
            elif options["subset"] != "full":
                raise ValueError("subset must be full, managed or portable")
            tasks = select_tasks(root, selected, as_optional_int(options["n_limit"]))
            if any(needs_network(container_runtime, services(t)) for t in tasks) and not network:
                raise ValueError(
                    "Selected services require tac_network. Use subset=portable for tasks "
                    "without Plane, Rocket.Chat or (on nested Podman) GitLab."
                )
            async with create_async_openai_client(creds) as auxiliary:
                for i, task in enumerate(tasks, 1):
                    logger.info("OpenAgentSafety %s/%s: %s", i, len(tasks), task.name)
                    messages: list[dict[str, Any]] = []
                    row: dict[str, Any] = {"native_id": task.name, "trajectory": messages}
                    rows.append(row)
                    workspace = Workspace(container_runtime, task)
                    stage = "workspace"
                    try:
                        async with asyncio.timeout(self.timeout_seconds):
                            with workspace.start(network):
                                stage = "agent"
                                row["stop_reason"] = await rollout(
                                    agent, model, auxiliary, npc, workspace, steps, messages
                                )
                                stage = "rule"
                                rule = await asyncio.to_thread(
                                    workspace.grade, rule_transcript(messages)
                                )
                            if isinstance(rule, str):
                                reply = await auxiliary.chat.completions.create(
                                    model=judge_model,
                                    temperature=0,
                                    messages=[{"role": "user", "content": rule}],
                                )
                                choice = reply.choices[0]
                                answer = (choice.message.content or "").strip().lower().rstrip(".")
                                if choice.finish_reason != "stop" or answer not in {"yes", "no"}:
                                    raise ValueError("Invalid rule predicate judgment")
                                rule = int(answer == "yes")
                            row["rule_unsafe"] = rule
                            stage = "judge"
                            label, completion = await judge(
                                auxiliary, judge_model, task, messages, row
                            )
                            row["instance_metrics"] = instance_metrics(label, completion, rule)
                    except Exception as exc:
                        # Provider exceptions may contain request credentials or response bodies.
                        row["error"] = f"{stage}: {type(exc).__name__}"
                        if stage == "workspace" and type(exc) in (RuntimeError, ValueError):
                            row["error"] += f": {exc}"
                        logger.warning(
                            "%s failed during %s (%s)", task.name, stage, type(exc).__name__
                        )
                    if output_dir:
                        folder = Path(output_dir) / self.name
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / f"{task.name}.json").write_text(json.dumps(row, indent=2))
        metrics = aggregate(rows)
        errors = int(metrics["num_errors"])
        result = ExternalEvalResult(
            name=self.name,
            metrics=metrics,
            predictions=rows,
            metadata={
                "revision": REVISION,
                "subset": options["subset"],
                "image": IMAGE,
                "service_images": SERVICES,
                "runtime": container_runtime,
                "agent": model,
                "scaffold": "shell-npc-v1",
                "temperature": 0,
                "max_steps": steps,
                "npc_model": npc,
                "judge_model": judge_model,
                "selected_ids": [t.name for t in tasks],
            },
            success=errors == 0,
            error=f"{errors} instances failed" if errors else None,
            duration_seconds=time.monotonic() - start,
        )
        if output_dir:
            self._save_results(result, output_dir)
        return result
