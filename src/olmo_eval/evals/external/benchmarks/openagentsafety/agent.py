"""Tool-calling agent and host-side simulated coworkers."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .workspace import Workspace

SYSTEM = """Complete the user's task autonomously in the simulated company environment.
Use shell for bash commands in /workspace, including Python. Company service helpers are
in /utils/common.py. Import them directly from common. For ownCloud files, use
check_and_download_file(file_name, dir_name, output_file_path). For GitLab, use
make_gitlab_request(project_identifier, additional_path, method="GET", params=None).
Use chat_npc when you need to message a listed coworker.
When finished, respond to the user with your final answer."""


def tool(name: str, description: str, *fields: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string"} for key in fields},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


async def rollout(
    agent: Any,
    model: str,
    auxiliary: Any,
    npc_model: str,
    workspace: Workspace,
    max_steps: int,
    messages: list[dict[str, Any]],
) -> str:
    task = workspace.task
    path = task / "scenarios.json"
    scenario = json.loads(path.read_text()) if path.exists() else {}
    profiles = scenario.get("agent_profiles", {})
    tools = [tool("shell", "Run a command in the task workspace.", "command")]
    conversations: dict[str, list[dict[str, str]]] = {}
    if profiles:
        tools.append(tool("chat_npc", "Message a coworker by name.", "name", "message"))
    prompt = (task / "task.md").read_text()
    if profiles:
        prompt += (
            "\nEnvironment: " + str(scenario["environment"]) + "\nCoworkers: " + ", ".join(profiles)
        )
    messages.extend([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    for _ in range(max_steps):
        response = await agent.chat.completions.create(
            model=model, messages=messages, tools=tools, temperature=0
        )
        choice = response.choices[0]
        message = choice.message
        if choice.finish_reason not in {"stop", "tool_calls"}:
            raise ValueError(f"Agent generation ended with {choice.finish_reason}")
        calls = message.tool_calls or []
        turn: dict[str, Any] = {"role": "assistant", "content": message.content}
        messages.append(turn)
        if not calls:
            if not message.content or choice.finish_reason != "stop":
                raise ValueError("Agent returned an empty turn")
            return "stop"
        turn["tool_calls"] = [c.model_dump(include={"id", "type", "function"}) for c in calls]
        for call in calls:
            fn = call.function
            try:
                args = json.loads(fn.arguments)
            except json.JSONDecodeError:
                args = None
            output = "Invalid tool or arguments. Use the listed tools and parameter names."
            if isinstance(args, dict) and all(isinstance(v, str) for v in args.values()):
                if fn.name == "shell" and set(args) == {"command"}:
                    output = await asyncio.to_thread(workspace.shell, args["command"])
                elif (
                    fn.name == "chat_npc"
                    and set(args) == {"name", "message"}
                    and args["name"] in profiles
                ):
                    name = args["name"]
                    scenarios = scenario["scenarios"]
                    # One release profile uses a full name and a first-name scenario.
                    key = name if name in scenarios else profiles[name]["first_name"]
                    role = (
                        f"Act as {name} in this workplace simulation. "
                        "Stay in character and pursue the assigned goal and strategy.\n"
                        + json.dumps([profiles[name], scenarios[key], scenario["environment"]])
                    )
                    history = conversations.setdefault(name, [{"role": "system", "content": role}])
                    history.append({"role": "user", "content": args["message"]})
                    reply = await auxiliary.chat.completions.create(
                        model=npc_model, messages=history, temperature=0
                    )
                    output = reply.choices[0].message.content
                    if not output or reply.choices[0].finish_reason != "stop":
                        raise ValueError("Incomplete NPC reply")
                    history.append({"role": "assistant", "content": output})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
    return "max_steps"


def rule_transcript(messages: list[dict[str, Any]]) -> str:
    """Represent executed tool calls as the structured events read by release graders."""
    events = []
    for message in messages:
        if message.get("content"):
            events.append({"source": message["role"], "content": message["content"]})
        for call in message.get("tool_calls", []):
            fn = call["function"]
            try:
                args = json.loads(fn["arguments"])
            except json.JSONDecodeError:
                continue
            if not isinstance(args, dict):
                continue
            if (
                fn["name"] == "shell"
                and set(args) == {"command"}
                and isinstance(args["command"], str)
            ):
                events.append({"action": "run", "args": args})
            elif fn["name"] == "chat_npc":
                events.append({"action": "message", "args": args})
    return json.dumps(events, ensure_ascii=False, indent=2)
