"""Inference provider utilities."""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, cast

from olmo_eval.common.types import LMOutput, LMRequest
from olmo_eval.inference.dispatch import dispatch_concurrent_results
from olmo_eval.inference.errors import REQUEST_ERROR_KEY

_MAX_REQUEST_ERROR_CHARS = 500


async def dispatch_requests(
    requests: list[LMRequest],
    process_fn: Callable[[LMRequest], Awaitable[list[LMOutput]]],
    max_in_flight: int = 256,
    max_retries: int = 0,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[list[LMOutput]]:
    """Dispatch inference requests, recording failed requests as marked outputs."""
    results = await dispatch_concurrent_results(
        requests, process_fn, max_in_flight, max_retries, on_progress
    )
    outputs = []
    for result in results:
        if result.error is not None:
            error = result.error
            message = str(error)
            if len(message) > _MAX_REQUEST_ERROR_CHARS:
                message = message[:_MAX_REQUEST_ERROR_CHARS] + "…"
            outputs.append(
                [
                    LMOutput(
                        text="", metadata={REQUEST_ERROR_KEY: f"{type(error).__name__}: {message}"}
                    )
                ]
            )
        else:
            outputs.append(result.result if result.result is not None else [])
    return outputs


def run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run async code from a sync context, handling nested event loops.

    Unlike asyncio.run(), this helper detects when there's already a running
    event loop (e.g., in Jupyter notebooks or async applications) and runs
    the coroutine in a dedicated thread to avoid RuntimeError.

    Args:
        coro: The coroutine to run.

    Returns:
        The result of the coroutine.
    """
    try:
        asyncio.get_running_loop()
        # Already in an async context - run in a thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            return cast(T, executor.submit(asyncio.run, coro).result())
    except RuntimeError:
        # No running loop - use asyncio.run directly
        return asyncio.run(coro)


def patch_openai_agents_for_vllm() -> None:
    """Patch openai-agents SDK for vLLM compatibility.

    - Omit ``strict`` from tool schemas when ``strict_json_schema`` is False
      (https://github.com/vllm-project/vllm/issues/27746).
    - Map ``message.reasoning`` (used by vLLM 0.19+) to ``reasoning_content``
      when converting completions to SDK items.
    - Mirror replayed ``reasoning_content`` onto ``reasoning`` in outgoing
      assistant messages so vLLM preserves prior-turn thinking blocks.

    Call this once before creating any agents that will talk to vLLM.
    Safe to call multiple times (idempotent).
    """
    from agents import FunctionTool
    from agents.models.chatcmpl_converter import Converter

    # Check if already patched
    if getattr(Converter, "_vllm_patched", False):
        return

    _original_tool_to_openai = Converter.tool_to_openai
    _original_message_to_output_items = Converter.message_to_output_items
    _original_items_to_messages = Converter.items_to_messages

    @classmethod
    def _patched_tool_to_openai(cls, tool):
        result = _original_tool_to_openai(tool)
        # Remove 'strict' field if False (vLLM doesn't support it)
        if isinstance(tool, FunctionTool) and not tool.strict_json_schema:
            result.get("function", {}).pop("strict", None)
        return result

    @classmethod
    def _patched_message_to_output_items(cls, message, *args, **kwargs):
        if not getattr(message, "reasoning_content", None):
            reasoning = getattr(message, "reasoning", None)
            if reasoning:
                message = cast(Any, _ReasoningMessageProxy(message, reasoning))
        return _original_message_to_output_items(message, *args, **kwargs)

    @classmethod
    def _patched_items_to_messages(cls, items, *args, **kwargs):
        messages = _original_items_to_messages(items, *args, **kwargs)
        for raw_msg in messages:
            if not isinstance(raw_msg, dict):
                continue
            msg: dict[str, Any] = cast(dict[str, Any], raw_msg)
            if (
                msg.get("role") == "assistant"
                and msg.get("reasoning_content")
                and "reasoning" not in msg
            ):
                msg["reasoning"] = msg["reasoning_content"]
        return messages

    # ty rejects replacing methods on a third-party class; the replacements keep
    # the original signatures, so patch through an untyped view of the class.
    patchable_converter: Any = Converter
    patchable_converter.tool_to_openai = _patched_tool_to_openai
    patchable_converter.message_to_output_items = _patched_message_to_output_items
    patchable_converter.items_to_messages = _patched_items_to_messages
    patchable_converter._vllm_patched = True


class _ReasoningMessageProxy:
    """Expose ``reasoning`` as ``reasoning_content`` without mutating the message."""

    def __init__(self, message: Any, reasoning_content: str) -> None:
        self._message = message
        self.reasoning_content = reasoning_content

    def __getattr__(self, name: str) -> Any:
        return getattr(self._message, name)
