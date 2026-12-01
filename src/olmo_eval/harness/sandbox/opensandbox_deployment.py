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
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from typing import Any, TypedDict
from urllib.parse import urlsplit

import aiohttp
from opensandbox import Sandbox, SandboxManager, SandboxManagerSync
from opensandbox.adapters.factory import AdapterFactory
from opensandbox.config import ConnectionConfig, ConnectionConfigSync
from opensandbox.exceptions import SandboxException
from opensandbox.models import (
    SandboxEndpoint,
    SandboxFilter,
    SandboxImageSpec,
    SandboxInfo,
    SandboxState,
)
from opensandbox.models.execd import RunCommandOpts
from pydantic import BaseModel
from swerex.runtime.abstract import BashAction, Command, UploadRequest, UploadResponse
from swerex.runtime.remote import RemoteRuntime

from .config import SandboxConfig, env_modal_sandbox_kwargs, opensandbox_app_name
from .errors import (
    OpenSandboxGatewayError,
    OpenSandboxGatewayTimeout,
    SandboxInfrastructureError,
    opensandbox_request_id,
)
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
_ADOPTION_GRACE = 2.0
_CONTROL_TIMEOUT = 10
_COMMAND_MARGIN = 10


class _ConnectionOptions(TypedDict):
    domain: str
    protocol: str
    api_key: str


def _domain() -> str:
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
    return f"{parsed.scheme}://{parsed.netloc}"


def _connection_options(domain: str | None = None) -> _ConnectionOptions:
    parsed = urlsplit(domain or _domain())
    api_key = os.environ.get("OPEN_SANDBOX_API_KEY", "")
    if not api_key.strip():
        raise SandboxInfrastructureError("OPEN_SANDBOX_API_KEY is required for OpenSandbox")
    return {"domain": parsed.netloc, "protocol": parsed.scheme, "api_key": api_key}


@dataclass(frozen=True)
class OpenSandboxSettings:
    cpu: str
    memory: str
    domain: str
    app_name: str
    lifetime_seconds: float


def opensandbox_settings(config: SandboxConfig) -> OpenSandboxSettings:
    resources = config.modal_sandbox_kwargs or env_modal_sandbox_kwargs() or {}
    if config.deployment_timeout <= 0:
        raise SandboxInfrastructureError("OpenSandbox deployment_timeout must be positive")
    return OpenSandboxSettings(
        cpu=str(resources.get("cpu", 4)),
        memory=f"{resources.get('memory', 16384)}Mi",
        domain=_domain(),
        app_name=opensandbox_app_name(),
        lifetime_seconds=config.deployment_timeout,
    )


async def preflight(domain: str) -> None:
    """Verify that the run can reach and list sandboxes on the control plane."""
    connection = ConnectionConfig(
        **_connection_options(domain), request_timeout=timedelta(seconds=_CONTROL_TIMEOUT)
    )
    try:
        async with asyncio.timeout(_CONTROL_TIMEOUT):
            async with await SandboxManager.create(connection) as manager:
                await manager.list_sandbox_infos(SandboxFilter(page=1, page_size=1))
    except (SandboxException, TimeoutError, ConnectionError) as exc:
        raise SandboxInfrastructureError(
            f"OpenSandbox preflight could not list sandboxes at {domain} "
            f"({type(exc).__name__}, status={_status(exc)})"
        ) from None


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
    sandbox_ids: set[str] = field(default_factory=set)
    ambiguous: bool = False
    cleanup_pending: bool = False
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
    wait_seconds = _positive_int("OLMO_OPENSANDBOX_RESERVE_TIMEOUT_S", 600)
    deadline = None
    while True:
        now = time.monotonic()
        with _lock:
            for create_id, reservation in list(_live.items()):
                if reservation.expires <= now:
                    del _live[create_id]
            if _creating < concurrency and len(_live) < limit:
                reservation = _Reservation(metadata)
                _live[metadata[CREATE_TAG]] = reservation
                _creating += 1
                return reservation
            # Time out only when every held slot is stuck in cleanup; slots held by
            # live trials of this process free up when those trials finish.
            blocked_by_cleanup = len(_live) >= limit and all(
                reservation.cleanup_pending for reservation in _live.values()
            )
        if not blocked_by_cleanup:
            deadline = None
        elif deadline is None:
            deadline = now + wait_seconds
        elif now >= deadline:
            break
        await asyncio.sleep(0.1)
    raise SandboxInfrastructureError(
        f"Timed out after {wait_seconds}s waiting for an OpenSandbox slot "
        "held by unresolved cleanup "
        f"(live limit {limit}, concurrent create limit {concurrency})"
    )


def _status(error: Exception) -> int | None:
    return getattr(error, "status_code", None)


async def _finish_on_cancel[T](operation: Awaitable[T]) -> T:
    """Drain a lifecycle operation even if the caller is cancelled repeatedly."""
    task = asyncio.ensure_future(operation)
    cancellation = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancellation = exc
        except Exception:
            if cancellation is None:
                raise
    if cancellation is not None:
        with contextlib.suppress(Exception, asyncio.CancelledError):
            task.result()
        raise cancellation
    return task.result()


async def _kill(kill: Callable[[], Awaitable[None]], sandbox_id: str) -> bool:
    for attempt in (1, 2):
        try:
            async with asyncio.timeout(_CONTROL_TIMEOUT):
                await kill()
            return True
        except (SandboxException, TimeoutError, ConnectionError) as exc:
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
                ids = set(reservation.sandbox_ids)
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

    def _unreachable(self, detail: str) -> OpenSandboxGatewayError:
        return OpenSandboxGatewayError(f"OpenSandbox {self._sandbox_id} gateway failed ({detail})")

    def _request_error(self, exc: Exception) -> OpenSandboxGatewayError:
        error = self._unreachable(type(exc).__name__)
        return OpenSandboxGatewayTimeout(str(error)) if isinstance(exc, TimeoutError) else error

    async def _handle_response_errors(self, response: aiohttp.ClientResponse) -> None:
        if response.status >= 400 and response.status != 511:
            raise self._unreachable(f"HTTP {response.status}")
        try:
            await super()._handle_response_errors(response)
        except (KeyError, TypeError, ValueError) as exc:
            if hasattr(exc, "extra_info"):
                raise
            raise self._unreachable(f"invalid HTTP {response.status} error response") from exc

    async def _request(
        self, endpoint: str, payload: BaseModel | None, output_class: Any, num_retries: int = 0
    ) -> Any:
        # Reuse SWE-ReX's request ID across the executor's transport retries.
        request_id = opensandbox_request_id.get() or str(uuid.uuid4())
        headers = {**self._headers, "X-Request-ID": request_id}
        timeout = self._config.timeout
        if isinstance(payload, (BashAction, Command)) and payload.timeout is not None:
            timeout = payload.timeout + _COMMAND_MARGIN
        try:
            async with (
                aiohttp.ClientSession(
                    connector=aiohttp.TCPConnector(force_close=True),
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as session,
                session.post(
                    f"{self._api_url}/{endpoint}",
                    json=payload.model_dump() if payload else None,
                    headers=headers,
                ) as response,
            ):
                await self._handle_response_errors(response)
                return output_class(**await response.json())
        except (aiohttp.ClientError, ConnectionError, TimeoutError, json.JSONDecodeError) as exc:
            if hasattr(exc, "extra_info"):
                raise  # A shell exception transported by SWE-ReX.
            raise self._request_error(exc) from exc

    async def upload(self, request: UploadRequest) -> UploadResponse:
        try:
            async with asyncio.timeout(self._config.timeout):
                return await super().upload(request)
        except (aiohttp.ClientError, ConnectionError, TimeoutError) as exc:
            raise self._request_error(exc) from exc


class OpenSandboxDeployment:
    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self.settings = opensandbox_settings(config)
        self.ready_timeout = _positive_int("OLMO_OPENSANDBOX_READY_TIMEOUT_S", 600)
        self.connection = ConnectionConfig(
            **_connection_options(self.settings.domain),
            request_timeout=timedelta(seconds=self.ready_timeout + _CONTROL_TIMEOUT),
        )
        self.sandbox: Sandbox | None = None
        self.runtime: GatewayRuntime | None = None
        self.create_seconds = 0.0
        self.layer_install_seconds = 0.0
        self._reservation: _Reservation | None = None

    async def start(self) -> None:
        image = mirror_image(
            self.config.image, os.environ.get("OLMO_OPENSANDBOX_IMAGE_PREFIX", DEFAULT_IMAGE_PREFIX)
        )
        metadata = {APP_TAG: self.settings.app_name, CREATE_TAG: uuid.uuid4().hex}
        lifetime = timedelta(seconds=self.settings.lifetime_seconds)
        logger.info(
            "Starting OpenSandbox image=%s create_id=%s",
            image,
            metadata[CREATE_TAG],
        )

        try:
            self._reservation = await _reserve(metadata)
            await _finish_on_cancel(self._create_reserved(image, self._reservation, lifetime))

            async with asyncio.timeout(self.ready_timeout):
                assert self.sandbox is not None
                await self._start_runtime(self.sandbox)
        except BaseException as exc:
            await self.stop()
            if isinstance(exc, (SandboxException, TimeoutError, ConnectionError)):
                detail = f"{type(exc).__name__}, status={_status(exc)}"
                raise SandboxInfrastructureError(
                    f"OpenSandbox startup failed for {image} "
                    f"(create_id={metadata[CREATE_TAG]}, {detail})"
                ) from None
            raise

    async def _create_reserved(
        self, image: str, reservation: _Reservation, lifetime: timedelta
    ) -> None:
        global _creating
        started = time.monotonic()
        try:
            try:
                sandbox_id = await self._create_sandbox(image, reservation.metadata, lifetime)
            except Exception as exc:
                status = _status(exc)
                if (
                    status is not None
                    and 400 <= status < 500
                    and status != 408
                    and str(exc).startswith("Create sandbox failed:")
                ):
                    raise
                reservation.ambiguous = True
                logger.warning(
                    "OpenSandbox create had an ambiguous outcome (%s, status=%s), "
                    "reconciling create_id=%s",
                    type(exc).__name__,
                    status,
                    reservation.metadata[CREATE_TAG],
                )
                await self._adopt(reservation)
            else:
                reservation.sandbox_ids.add(sandbox_id)
                try:
                    self.sandbox = await Sandbox.connect(
                        sandbox_id,
                        connection_config=self.connection,
                        connect_timeout=timedelta(seconds=self.ready_timeout),
                    )
                except Exception as exc:
                    if await self._cleanup_failed_create(sandbox_id):
                        reservation.sandbox_ids.discard(sandbox_id)
                    raise SandboxInfrastructureError(
                        f"OpenSandbox startup failed for {image} (sandbox_id={sandbox_id}, "
                        f"{type(exc).__name__}, status={_status(exc)})"
                    ) from None
            assert self.sandbox is not None
            reservation.sandbox_ids.add(self.sandbox.id)
        finally:
            self.create_seconds = time.monotonic() - started
            with _lock:
                reservation.expires = time.monotonic() + lifetime.total_seconds()
                _creating -= 1

    async def _create_sandbox(
        self, image: str, metadata: dict[str, str], lifetime: timedelta
    ) -> str:
        # Sandbox.create bundles the POST and readiness checks, losing the ID if
        # initialization fails. Record the POST's ID before connecting to execd.
        connection = self.connection.with_transport_if_missing()
        try:
            service = AdapterFactory(connection).create_sandbox_service()
            response = await service.create_sandbox(
                spec=SandboxImageSpec(image=image),
                entrypoint=["tail", "-f", "/dev/null"],
                env=dict(self.config.environment),
                metadata=metadata,
                timeout=lifetime,
                resource={"cpu": self.settings.cpu, "memory": self.settings.memory},
                network_policy=None,
                extensions={},
                volumes=None,
            )
            return response.id
        finally:
            try:
                await connection.close_transport_if_owned()
            except Exception as exc:
                logger.warning(
                    "OpenSandbox create transport could not close (%s)", type(exc).__name__
                )

    async def _cleanup_failed_create(self, sandbox_id: str) -> bool:
        connection = self.connection.model_copy(
            update={"request_timeout": timedelta(seconds=_CONTROL_TIMEOUT)}
        )
        try:
            async with await SandboxManager.create(connection) as manager:
                # An accepted kill is enough, as in _stop: pod shutdown takes
                # longer than a control timeout and the server finishes it.
                if await _kill(partial(manager.kill_sandbox, sandbox_id), sandbox_id):
                    return True
        except (SandboxException, TimeoutError, ConnectionError) as exc:
            if _status(exc) == 404:
                return True
            logger.warning(
                "OpenSandbox could not confirm cleanup for %s (status=%s)", sandbox_id, _status(exc)
            )
        return False

    async def _adopt(self, reservation: _Reservation) -> None:
        metadata = reservation.metadata
        create_id = metadata[CREATE_TAG]
        connection = self.connection.model_copy(
            update={"request_timeout": timedelta(seconds=_CONTROL_TIMEOUT)}
        )
        async with await SandboxManager.create(connection) as manager:
            observed: dict[str, SandboxInfo] = {}
            needs_final_list = True
            adopted = None
            try:
                async with asyncio.timeout(self.ready_timeout):
                    while True:
                        needs_final_list = True
                        try:
                            infos = await _matching_sandboxes(manager, metadata)
                        except (SandboxException, TimeoutError, ConnectionError) as exc:
                            logger.warning(
                                "OpenSandbox adoption list failed (status=%s)", _status(exc)
                            )
                        else:
                            needs_final_list = not infos
                            for info in infos:
                                observed[info.id] = info
                                if info.status.state == SandboxState.TERMINATED:
                                    reservation.sandbox_ids.discard(info.id)
                                else:
                                    reservation.sandbox_ids.add(info.id)
                            running = next(
                                (
                                    info
                                    for info in infos
                                    if info.status.state == SandboxState.RUNNING
                                ),
                                None,
                            )
                            if running is not None:
                                try:
                                    adopted = await Sandbox.connect(
                                        running.id, connection_config=self.connection
                                    )
                                except Exception as exc:
                                    logger.warning(
                                        "OpenSandbox connect failed for %s (create_id=%s)",
                                        running.id,
                                        create_id,
                                    )
                                    raise SandboxInfrastructureError(
                                        f"Could not connect to OpenSandbox {running.id} "
                                        f"(create_id={create_id}, status={_status(exc)})"
                                    ) from None
                                logger.info(
                                    "Adopted OpenSandbox %s (create_id=%s)", adopted.id, create_id
                                )
                                self.sandbox = adopted
                                return
                        await asyncio.sleep(_POLL_INTERVAL)
            except TimeoutError:
                if not observed:
                    logger.error("No OpenSandbox record appeared for create_id=%s", create_id)
                for info in observed.values():
                    logger.error(
                        "OpenSandbox %s state=%s reason=%s message=%s",
                        info.id,
                        info.status.state,
                        info.status.reason,
                        info.status.message,
                    )
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(5):
                        for info in observed.values():
                            with contextlib.suppress(SandboxException):
                                events = await manager.get_diagnostic_events(info.id, "all")
                                if events.content:
                                    logger.error(
                                        "OpenSandbox %s events: %.2000s", info.id, events.content
                                    )
                raise SandboxInfrastructureError(
                    f"OpenSandbox create_id={create_id} did not become Running in "
                    f"{self.ready_timeout}s after ambiguous create (app={metadata[APP_TAG]})"
                ) from None
            finally:
                if adopted is None and needs_final_list:
                    # The create may register after the final poll. Recheck before
                    # releasing its reservation and retain the tag if listing fails.
                    await asyncio.sleep(_ADOPTION_GRACE)
                    try:
                        async with asyncio.timeout(_CONTROL_TIMEOUT):
                            late = await _matching_sandboxes(manager, metadata)
                    except (SandboxException, TimeoutError, ConnectionError) as exc:
                        logger.warning(
                            "OpenSandbox final adoption list failed (status=%s)", _status(exc)
                        )
                    else:
                        reservation.sandbox_ids.update(
                            info.id for info in late if info.status.state != SandboxState.TERMINATED
                        )
                        reservation.ambiguous = False
                else:
                    reservation.ambiguous = False
                # Keep records from every poll, including pods omitted by later lists.
                for sandbox_id in sorted(reservation.sandbox_ids):
                    if adopted is not None and sandbox_id == adopted.id:
                        continue
                    if await _kill(partial(manager.kill_sandbox, sandbox_id), sandbox_id):
                        reservation.sandbox_ids.discard(sandbox_id)

    async def _start_runtime(self, sandbox: Sandbox) -> None:
        environment = ""
        uid = None
        if not self.config.pristine_image:
            uid = 0
            install, environment = registry_layer(self.config.image, self.config.dockerfile_extra)
            started = time.monotonic()
            try:
                result = await sandbox.commands.run(
                    f"bash -c {shlex.quote(install)}",
                    opts=RunCommandOpts(
                        timeout=timedelta(seconds=self.ready_timeout), uid=0, gid=0
                    ),
                )
            finally:
                self.layer_install_seconds = time.monotonic() - started
            logger.info(
                "OpenSandbox %s SWE-ReX layer install took %.1fs",
                sandbox.id,
                self.layer_install_seconds,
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
        logger.info("OpenSandbox %s ready", sandbox.id)

    async def is_alive(self, *, timeout: float = 5.0) -> bool:
        return self.runtime is not None and bool(await self.runtime.is_alive(timeout=timeout))

    async def check_pod(self) -> bool:
        """Raise on a known lost pod, or return whether it is confirmed Running."""
        sandbox = self.sandbox
        if sandbox is None:
            raise SandboxInfrastructureError("OpenSandbox pod is gone")
        try:
            async with asyncio.timeout(_CONTROL_TIMEOUT):
                info = await sandbox.get_info()
        except (SandboxException, TimeoutError, ConnectionError) as exc:
            if _status(exc) == 404:
                raise SandboxInfrastructureError(
                    f"OpenSandbox pod {sandbox.id} is gone (404)"
                ) from None
            logger.warning(
                "OpenSandbox could not check pod %s (status=%s)", sandbox.id, _status(exc)
            )
            return False
        state = info.status.state
        if state != SandboxState.RUNNING:
            raise SandboxInfrastructureError(f"OpenSandbox pod {sandbox.id} is {state}")
        return True

    async def runtime_has_exited(self) -> bool:
        """Verify SWE-ReX process absence through execd, independently of its port."""
        sandbox = self.sandbox
        if sandbox is None:
            return False
        try:
            async with asyncio.timeout(_CONTROL_TIMEOUT):
                result = await sandbox.commands.run(
                    # /proc scan rather than pgrep: procps is missing from some task images.
                    # The [s] keeps this probe's own command line from matching.
                    "[ -r /proc/1/cmdline ] || exit 2; found=0; for f in /proc/[0-9]*/cmdline; do "
                    "tr '\\0' ' ' < \"$f\" 2>/dev/null | grep -Eq '(^|/)[s]werex-remote( |$)' "
                    '&& { found=1; break; }; done; [ "$found" = 0 ] && echo absent; true',
                    opts=RunCommandOpts(
                        timeout=timedelta(seconds=5), uid=None if self.config.pristine_image else 0
                    ),
                )
        except Exception as exc:
            logger.warning(
                "OpenSandbox execd probe failed for %s (%s)", sandbox.id, type(exc).__name__
            )
            return False
        return (
            result.exit_code == 0
            and result.error is None
            and not result.logs.stderr
            and [line.text.strip() for line in result.logs.stdout] == ["absent"]
        )

    async def stop(self) -> None:
        await _finish_on_cancel(self._stop())

    async def _stop(self) -> None:
        reservation, self._reservation = self._reservation, None
        if self.sandbox is not None:
            sandbox, self.sandbox = self.sandbox, None
            self.runtime = None
            try:
                if await _kill(sandbox.kill, sandbox.id) and reservation is not None:
                    reservation.sandbox_ids.discard(sandbox.id)
            finally:
                with contextlib.suppress(SandboxException):
                    await sandbox.close()
        if reservation is not None:
            with _lock:
                if reservation.ambiguous or reservation.sandbox_ids:
                    reservation.cleanup_pending = True
                else:
                    _live.pop(reservation.metadata[CREATE_TAG], None)
