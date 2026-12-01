"""Sandbox infrastructure exception types."""

import logging
import os
from collections.abc import Awaitable, Callable
from contextvars import ContextVar


class SandboxInfrastructureError(RuntimeError):
    """A sandbox operation could not be completed because infrastructure failed."""


class SandboxTransportError(SandboxInfrastructureError):
    """A logical sandbox request exhausted all transport retries."""


class SandboxRuntimeError(RuntimeError):
    """The command runtime stopped responding inside a live sandbox."""


class OpenSandboxGatewayError(RuntimeError):
    """A gateway request failed before SWE-ReX returned a command result."""


class OpenSandboxGatewayTimeout(OpenSandboxGatewayError, TimeoutError):
    """A gateway request exceeded its HTTP deadline."""


opensandbox_request_id: ContextVar[str | None] = ContextVar("opensandbox_request_id", default=None)


def sandbox_trial_retries() -> int:
    try:
        return max(0, int(os.environ.get("OLMO_TRIAL_INFRA_RETRIES", "1")))
    except ValueError:
        raise ValueError("OLMO_TRIAL_INFRA_RETRIES must be an integer") from None


async def retry_sandbox_trial[T](
    operation: Callable[[], Awaitable[T]], trial: str, logger: logging.Logger, retries: int
) -> T:
    """Retry a trial from scratch when its sandbox state has been lost."""
    for attempt in range(retries):
        try:
            return await operation()
        except SandboxInfrastructureError as exc:
            logger.warning(
                "Retrying %s after sandbox failure (%s/%s): %s", trial, attempt + 1, retries, exc
            )
    return await operation()
