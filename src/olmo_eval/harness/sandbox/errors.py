"""Sandbox infrastructure exception types."""

import logging
import os
from collections.abc import Awaitable, Callable


class SandboxInfrastructureError(RuntimeError):
    """A sandbox operation could not be completed because infrastructure failed."""


class SandboxTransportError(SandboxInfrastructureError):
    """A logical sandbox request exhausted all transport retries."""


async def retry_sandbox_trial[T](
    operation: Callable[[], Awaitable[T]], trial: str, logger: logging.Logger
) -> T:
    """Retry a trial from scratch when its sandbox state has been lost."""
    retries = int(os.environ.get("OLMO_TRIAL_INFRA_RETRIES", "1"))
    for attempt in range(max(0, retries)):
        try:
            return await operation()
        except SandboxInfrastructureError as exc:
            logger.warning(
                "Retrying %s after sandbox failure (%s/%s): %s", trial, attempt + 1, retries, exc
            )
    return await operation()
