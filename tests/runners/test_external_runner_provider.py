"""The external runner creates an in-process provider off its running event loop."""

from __future__ import annotations

import asyncio
import threading
from typing import Any
from unittest import mock

from olmo_eval.inference.providers.config import ProviderConfig
from olmo_eval.runners.external.runner import ExternalEvalRunner


class _NoChildWatcherPolicy(asyncio.AbstractEventLoopPolicy):
    def get_event_loop(self) -> Any:
        raise NotImplementedError

    def set_event_loop(self, loop: Any) -> None:
        raise NotImplementedError

    def new_event_loop(self) -> Any:
        raise NotImplementedError


def test_in_process_provider_is_created_off_the_running_loop(tmp_path: Any) -> None:
    seen: dict[str, Any] = {}

    def create_provider(self: ProviderConfig) -> Any:
        # SGLang's Engine binds the current loop and later runs it on its own thread,
        # which fails if that loop is the runner's, already running.
        loop = asyncio.get_event_loop()
        seen["running"] = loop.is_running()
        seen["thread"] = threading.current_thread()
        # As SGLang's engine does: a process-wide policy without a child watcher.
        asyncio.set_event_loop_policy(_NoChildWatcherPolicy())
        return mock.MagicMock()

    eval_instance = mock.MagicMock()
    eval_instance.execute_with_provider = mock.AsyncMock(
        side_effect=lambda **_: mock.MagicMock(success=True, metrics={})
    )
    runner = ExternalEvalRunner(
        provider_config=ProviderConfig(kind="sglang", model="m"),
        external_eval_names=["scicode"],
        output_dir=str(tmp_path),
    )
    with (
        mock.patch.object(ProviderConfig, "create_provider", create_provider),
        mock.patch(
            "olmo_eval.runners.external.runner.get_external_eval", return_value=eval_instance
        ),
        mock.patch.object(ExternalEvalRunner, "_save_results"),
    ):
        runner.run()

    assert seen["running"] is False
    assert isinstance(asyncio.get_event_loop_policy(), asyncio.DefaultEventLoopPolicy)
    assert seen["thread"] is not threading.main_thread()
