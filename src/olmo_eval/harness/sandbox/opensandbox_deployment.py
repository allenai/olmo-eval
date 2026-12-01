"""OpenSandbox-backed SWE-ReX deployments."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import logging
import os
import shlex
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Any, TypedDict
from urllib.parse import urlsplit

import aiohttp
from opensandbox import Sandbox, SandboxManager, SandboxManagerSync
from opensandbox.config import ConnectionConfig, ConnectionConfigSync
from opensandbox.exceptions import SandboxException
from opensandbox.models import SandboxEndpoint, SandboxFilter, SandboxInfo, SandboxState
from opensandbox.models.execd import RunCommandOpts
from pydantic import BaseModel
from swerex.runtime.abstract import UploadRequest, UploadResponse
from swerex.runtime.remote import RemoteRuntime

from .config import SandboxConfig, opensandbox_app_name
from .errors import SandboxInfrastructureError
from .opensandbox_image import DEFAULT_IMAGE_PREFIX, mirror_image, registry_layer

logger = logging.getLogger(__name__)

APP_TAG = "olmo_eval_app"
CREATE_TAG = "olmo_eval_create_id"
DEFAULT_DOMAIN = "sandbox-standard.oe-rl-sandbox.apps.allenai.org"
_LIVE_STATES = [
    SandboxState.PENDING,
    SandboxState.RUNNING,
    SandboxState.PAUSING,
    SandboxState.PAUSED,
    SandboxState.STOPPING,
]
_PORT = 32123
_POLL_INTERVAL = 1.0


class _ConnectionOptions(TypedDict):
    domain: str
    protocol: str
    api_key: str


def _connection_options() -> _ConnectionOptions:
    address = os.environ.get("OLMO_OPENSANDBOX_DOMAIN") or DEFAULT_DOMAIN
    parsed = urlsplit(address if "://" in address else f"https://{address}")
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.strip("/")
    ):
        raise SandboxInfrastructureError(
            "OLMO_OPENSANDBOX_DOMAIN must be a hostname or HTTP origin"
        )
    api_key = os.environ.get("OPEN_SANDBOX_API_KEY")
    if not api_key:
        raise SandboxInfrastructureError("OPEN_SANDBOX_API_KEY is required for OpenSandbox")
    return {"domain": parsed.netloc, "protocol": parsed.scheme, "api_key": api_key}


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        raise SandboxInfrastructureError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise SandboxInfrastructureError(f"{name} must be positive")
    return value


def max_live() -> int:
    return _positive_int("OLMO_OPENSANDBOX_MAX_LIVE", 64)


@dataclass
class _Reservation:
    metadata: dict[str, str]
    sandbox_id: str | None = None
    expires: float = float("inf")


_lock = threading.Lock()
_pool_start_lock = threading.Lock()
_live: dict[str, _Reservation] = {}
_creating = 0


@asynccontextmanager
async def serialize_pool_start() -> AsyncIterator[None]:
    """Avoid two multi-instance pools each waiting for slots held by the other."""
    while not _pool_start_lock.acquire(blocking=False):
        await asyncio.sleep(0.1)
    try:
        yield
    finally:
        _pool_start_lock.release()


async def _reserve(metadata: dict[str, str]) -> _Reservation:
    """Reserve create and live capacity across event loops in this process."""
    global _creating
    concurrency = _positive_int("OLMO_OPENSANDBOX_CREATE_CONCURRENCY", 8)
    limit = max_live()
    while True:
        with _lock:
            for create_id, reservation in list(_live.items()):
                if reservation.expires <= time.monotonic():
                    del _live[create_id]
            if _creating < concurrency and len(_live) < limit:
                reservation = _Reservation(metadata)
                _live[metadata[CREATE_TAG]] = reservation
                _creating += 1
                return reservation
        await asyncio.sleep(0.1)


def _status(error: Exception) -> int | None:
    return getattr(error, "status_code", None)


async def _kill(kill: Callable[[], Awaitable[None]], sandbox_id: str) -> bool:
    for attempt in (1, 2):
        try:
            async with asyncio.timeout(10):
                await kill()
            return True
        except (SandboxException, TimeoutError) as exc:
            if _status(exc) == 404:
                return True
            logger.warning(
                "OpenSandbox kill attempt %s/2 failed for %s (%s, status=%s)",
                attempt,
                sandbox_id,
                type(exc).__name__,
                _status(exc),
            )
    return False


async def _matching_sandboxes(
    manager: SandboxManager, metadata: dict[str, str], *, live_only: bool = False
) -> list[SandboxInfo]:
    infos = []
    page_number = 1
    while True:
        page = await manager.list_sandbox_infos(
            SandboxFilter(
                metadata=metadata,
                states=_LIVE_STATES if live_only else None,
                page=page_number,
                page_size=100,
            )
        )
        infos.extend(
            info
            for info in page.sandbox_infos
            if all((info.metadata or {}).get(key) == value for key, value in metadata.items())
            and (not live_only or info.status.state in _LIVE_STATES)
        )
        if not page.pagination.has_next_page:
            return infos
        page_number += 1


async def janitor(app: str) -> int:
    """Kill live sandboxes with exactly this app tag and return the count."""
    if not app.strip():
        raise ValueError("An explicit OpenSandbox app name is required")
    async with await SandboxManager.create(ConnectionConfig(**_connection_options())) as manager:
        infos = await _matching_sandboxes(manager, {APP_TAG: app}, live_only=True)
        failed = []
        for info in infos:
            if not await _kill(partial(manager.kill_sandbox, info.id), info.id):
                failed.append(info.id)
        if failed:
            raise SandboxInfrastructureError(
                f"OpenSandbox janitor could not kill: {', '.join(failed)}"
            )
        return len(infos)


@atexit.register
def _reap() -> None:
    if not _live:
        return
    try:
        config = ConnectionConfigSync(**_connection_options(), request_timeout=timedelta(seconds=5))
        with SandboxManagerSync.create(config) as manager:
            for reservation in list(_live.values()):
                ids = {reservation.sandbox_id} if reservation.sandbox_id else set()
                # Include duplicates and sandboxes whose create response never arrived.
                try:
                    page = manager.list_sandbox_infos(
                        SandboxFilter(
                            metadata=reservation.metadata, states=_LIVE_STATES, page_size=100
                        )
                    )
                    ids.update(
                        info.id
                        for info in page.sandbox_infos
                        if all(
                            (info.metadata or {}).get(key) == value
                            for key, value in reservation.metadata.items()
                        )
                    )
                except SandboxException:
                    logger.warning("OpenSandbox reaper could not list %s", reservation.metadata)
                for sandbox_id in ids:
                    for attempt in (1, 2):
                        try:
                            manager.kill_sandbox(sandbox_id)
                            break
                        except SandboxException as exc:
                            if _status(exc) == 404:
                                break
                            logger.warning(
                                "OpenSandbox reaper kill attempt %s/2 failed for %s",
                                attempt,
                                sandbox_id,
                            )
    except Exception as exc:
        logger.warning("OpenSandbox reaper failed (%s)", type(exc).__name__)


class GatewayRuntime(RemoteRuntime):
    """Send SWE-ReX requests through the OpenSandbox endpoint's header route."""

    def __init__(
        self,
        endpoint: SandboxEndpoint,
        protocol: str,
        sandbox_id: str,
        auth_token: str,
        timeout: float,
    ) -> None:
        host = endpoint.endpoint
        if "://" not in host:
            host = f"{protocol}://{host}"
        super().__init__(host=host.rstrip("/"), auth_token=auth_token, timeout=timeout)
        self._routing_headers = endpoint.headers
        self._sandbox_id = sandbox_id

    @property
    def _headers(self) -> dict[str, str]:
        return {**super()._headers, **self._routing_headers}

    def _unreachable(self, detail: str) -> SandboxInfrastructureError:
        return SandboxInfrastructureError(
            f"OpenSandbox {self._sandbox_id} gateway failed ({detail})"
        )

    async def _handle_response_errors(self, response: aiohttp.ClientResponse) -> None:
        if response.status >= 400 and response.status != 511:
            raise self._unreachable(f"HTTP {response.status}")
        await super()._handle_response_errors(response)

    async def _request(
        self, endpoint: str, payload: BaseModel | None, output_class: Any, num_retries: int = 0
    ) -> Any:
        try:
            async with asyncio.timeout(self._config.timeout):
                return await super()._request(endpoint, payload, output_class, num_retries)
        except (aiohttp.ClientError, ConnectionError, TimeoutError, json.JSONDecodeError) as exc:
            if hasattr(exc, "extra_info"):
                raise  # A shell exception transported by SWE-ReX.
            raise self._unreachable(type(exc).__name__) from exc

    async def upload(self, request: UploadRequest) -> UploadResponse:
        try:
            async with asyncio.timeout(self._config.timeout):
                return await super().upload(request)
        except (aiohttp.ClientError, ConnectionError, TimeoutError) as exc:
            raise self._unreachable(type(exc).__name__) from exc


class OpenSandboxDeployment:
    def __init__(self, config: SandboxConfig, resources: dict[str, Any] | None) -> None:
        self.config = config
        resources = resources or {}
        self.resources = {
            "cpu": str(resources.get("cpu", 4)),
            "memory": f"{resources.get('memory', 16384)}Mi",
        }
        self.ready_timeout = _positive_int("OLMO_OPENSANDBOX_READY_TIMEOUT_S", 600)
        self.connection = ConnectionConfig(
            **_connection_options(), request_timeout=timedelta(seconds=self.ready_timeout + 10)
        )
        self.sandbox: Sandbox | None = None
        self.runtime: GatewayRuntime | None = None
        self._reservation: _Reservation | None = None
        self._ambiguous_create = False

    async def start(self) -> None:
        global _creating
        image = mirror_image(
            self.config.image, os.environ.get("OLMO_OPENSANDBOX_IMAGE_PREFIX", DEFAULT_IMAGE_PREFIX)
        )
        metadata = {APP_TAG: opensandbox_app_name(), CREATE_TAG: uuid.uuid4().hex}
        lifetime = timedelta(seconds=self.config.deployment_timeout)
        if lifetime.total_seconds() <= 0:
            raise SandboxInfrastructureError("OpenSandbox deployment_timeout must be positive")
        logger.info(
            "Starting OpenSandbox image=%s app=%s create_id=%s",
            image,
            metadata[APP_TAG],
            metadata[CREATE_TAG],
        )

        try:
            self._reservation = await _reserve(metadata)
            try:
                # Save the sandbox handle even if the caller cancels during create.
                creating = asyncio.create_task(self._create(image, metadata, lifetime))
                try:
                    self.sandbox = await asyncio.shield(creating)
                except asyncio.CancelledError:
                    with contextlib.suppress(Exception):
                        self.sandbox = await creating
                    raise
                finally:
                    with _lock:
                        if self.sandbox is not None:
                            self._reservation.sandbox_id = self.sandbox.id
                        self._reservation.expires = time.monotonic() + lifetime.total_seconds()
            finally:
                with _lock:
                    _creating -= 1

            async with asyncio.timeout(self.ready_timeout):
                assert self.sandbox is not None
                await self._start_runtime(self.sandbox)
        except BaseException as exc:
            await self.stop()
            if isinstance(exc, (SandboxException, TimeoutError)):
                detail = f"{type(exc).__name__}, status={_status(exc)}"
                raise SandboxInfrastructureError(
                    f"OpenSandbox startup failed for {image} "
                    f"(create_id={metadata[CREATE_TAG]}, {detail})"
                ) from None
            raise

    async def _create(self, image: str, metadata: dict[str, str], lifetime: timedelta) -> Sandbox:
        try:
            return await Sandbox.create(
                image,
                timeout=lifetime,
                ready_timeout=timedelta(seconds=self.ready_timeout),
                env=dict(self.config.environment),
                metadata=metadata,
                resource=self.resources,
                connection_config=self.connection,
            )
        except SandboxException as exc:
            if _status(exc) != 504 and "HTTP 504" not in str(exc):
                raise
            self._ambiguous_create = True
        return await self._adopt(metadata)

    async def _adopt(self, metadata: dict[str, str]) -> Sandbox:
        create_id = metadata[CREATE_TAG]
        logger.warning("OpenSandbox create returned HTTP 504, polling for create_id=%s", create_id)
        # Keep control-plane calls short so a slow list doesn't consume the entire poll budget.
        connection = self.connection.model_copy(update={"request_timeout": timedelta(seconds=10)})
        async with await SandboxManager.create(connection) as manager:
            last_seen: list[SandboxInfo] = []
            try:
                async with asyncio.timeout(self.ready_timeout):
                    while True:
                        try:
                            infos = await _matching_sandboxes(manager, metadata)
                        except SandboxException as exc:
                            logger.warning(
                                "OpenSandbox adoption list failed (status=%s)", _status(exc)
                            )
                        else:
                            last_seen = infos or last_seen
                            running = next(
                                (
                                    info
                                    for info in infos
                                    if info.status.state == SandboxState.RUNNING
                                ),
                                None,
                            )
                            if running is not None:
                                duplicates_reaped = True
                                for info in infos:
                                    if (
                                        info.id == running.id
                                        or info.status.state not in _LIVE_STATES
                                    ):
                                        continue
                                    if not await _kill(
                                        partial(manager.kill_sandbox, info.id), info.id
                                    ):
                                        duplicates_reaped = False
                                sandbox = await Sandbox.connect(
                                    running.id, connection_config=self.connection
                                )
                                self._ambiguous_create = not duplicates_reaped
                                logger.info(
                                    "Adopted OpenSandbox %s (create_id=%s)", sandbox.id, create_id
                                )
                                return sandbox
                        await asyncio.sleep(_POLL_INTERVAL)
            except TimeoutError:
                if not last_seen:
                    logger.error("No OpenSandbox record appeared for create_id=%s", create_id)
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(5):
                        for info in last_seen:
                            logger.error(
                                "OpenSandbox %s state=%s reason=%s message=%s",
                                info.id,
                                info.status.state,
                                info.status.reason,
                                info.status.message,
                            )
                            with contextlib.suppress(SandboxException):
                                events = await manager.get_diagnostic_events(info.id, "all")
                                if events.content:
                                    logger.error(
                                        "OpenSandbox %s events: %.2000s", info.id, events.content
                                    )
                            if info.status.state in _LIVE_STATES:
                                await _kill(partial(manager.kill_sandbox, info.id), info.id)
                raise SandboxInfrastructureError(
                    f"OpenSandbox create_id={create_id} did not become Running in "
                    f"{self.ready_timeout}s after HTTP 504 (app={metadata[APP_TAG]})"
                ) from None

    async def _start_runtime(self, sandbox: Sandbox) -> None:
        environment = ""
        uid = None
        if not self.config.pristine_image:
            uid = 0
            install, environment = registry_layer(self.config.image, self.config.dockerfile_extra)
            started = time.monotonic()
            result = await sandbox.commands.run(
                f"bash -c {shlex.quote(install)}",
                opts=RunCommandOpts(timeout=timedelta(seconds=self.ready_timeout), uid=0, gid=0),
            )
            logger.info(
                "OpenSandbox %s SWE-ReX layer install took %.1fs",
                sandbox.id,
                time.monotonic() - started,
            )
            if result.exit_code != 0:
                stderr = "\n".join(line.text for line in result.logs.stderr)
                raise SandboxInfrastructureError(
                    f"OpenSandbox {sandbox.id} SWE-ReX install exited {result.exit_code}: "
                    f"{stderr[-2000:]}"
                )

        auth_token = uuid.uuid4().hex
        launch = (
            f"{environment}\n"
            f"exec swerex-remote --host 0.0.0.0 --port {_PORT} --auth-token {auth_token}"
        )
        launch_result = await sandbox.commands.run(
            f"bash -c {shlex.quote(launch)}",
            opts=RunCommandOpts(
                background=True, working_directory=self.config.working_dir, uid=uid, gid=uid
            ),
        )
        if launch_result.error is not None or launch_result.exit_code not in (None, 0):
            raise SandboxInfrastructureError(f"OpenSandbox {sandbox.id} could not launch SWE-ReX")
        endpoint = await sandbox.get_endpoint(_PORT)
        self.runtime = GatewayRuntime(
            endpoint, self.connection.protocol, sandbox.id, auth_token, self.config.runtime_timeout
        )
        while not await self.runtime.is_alive(timeout=5):
            await asyncio.sleep(0.5)
        logger.info("OpenSandbox %s ready (app=%s)", sandbox.id, opensandbox_app_name())

    async def is_alive(self, *, timeout: float = 5.0) -> bool:
        return self.runtime is not None and bool(await self.runtime.is_alive(timeout=timeout))

    async def stop(self) -> None:
        reservation, self._reservation = self._reservation, None
        reaped = not self._ambiguous_create
        if self.sandbox is not None:
            sandbox, self.sandbox = self.sandbox, None
            self.runtime = None
            try:
                reaped = await _kill(sandbox.kill, sandbox.id) and reaped
            finally:
                with contextlib.suppress(SandboxException):
                    await sandbox.close()
        if reaped and reservation is not None:
            with _lock:
                _live.pop(reservation.metadata[CREATE_TAG], None)
