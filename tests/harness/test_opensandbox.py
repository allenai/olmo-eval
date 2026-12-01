"""OpenSandbox lifecycle and image tests with mocked SDK calls."""

import asyncio
import json
import os
import runpy
import shlex
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from opensandbox.exceptions import SandboxApiException, SandboxReadyTimeoutException
from opensandbox.models import SandboxEndpoint, SandboxState
from opensandbox.models.execd import Execution, ExecutionError, ExecutionLogs, OutputMessage

from olmo_eval.harness.sandbox import SandboxConfig, SandboxExecutor, SandboxInfrastructureError
from olmo_eval.harness.sandbox import executor as executor_module
from olmo_eval.harness.sandbox import opensandbox_deployment as osb
from olmo_eval.harness.sandbox.config import SandboxMode, opensandbox_app_name
from olmo_eval.harness.sandbox.errors import (
    OpenSandboxGatewayError,
    SandboxRuntimeError,
    SandboxTransportError,
)
from olmo_eval.harness.sandbox.image import build_swerex_dockerfile
from olmo_eval.harness.sandbox.opensandbox_image import mirror_image, registry_layer

CONFIG = SandboxConfig(
    image="ghcr.io/org/base:tag", mode=SandboxMode.OPENSANDBOX, working_dir="/testbed"
)


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("OPEN_SANDBOX_API_KEY", "fake-key")
    monkeypatch.setenv("OLMO_OPENSANDBOX_DOMAIN", "testing.invalid")
    monkeypatch.setenv("OLMO_OPENSANDBOX_APP_NAME", "olmo-eval-test")
    monkeypatch.setenv("OLMO_OPENSANDBOX_MAX_LIVE", "64")
    monkeypatch.setenv("OLMO_OPENSANDBOX_CREATE_CONCURRENCY", "8")
    monkeypatch.delenv("OLMO_MODAL_SANDBOX_KWARGS", raising=False)
    monkeypatch.setattr(osb, "_live", {})
    monkeypatch.setattr(osb, "_creating", 0)
    monkeypatch.setattr(osb, "_POLL_INTERVAL", 0)
    monkeypatch.setattr(osb, "_ADOPTION_GRACE", 0)
    monkeypatch.setattr(osb.GatewayRuntime, "is_alive", AsyncMock(return_value=True))
    monkeypatch.setattr(executor_module, "_exponential_backoff", lambda *_: 0)


def fake_sandbox(sandbox_id, state=SandboxState.RUNNING):
    return SimpleNamespace(
        id=sandbox_id,
        kill=AsyncMock(),
        get_info=AsyncMock(return_value=fake_info(sandbox_id, state, {})),
        close=AsyncMock(),
        commands=SimpleNamespace(run=AsyncMock(return_value=Execution(exit_code=0))),
        get_endpoint=AsyncMock(
            return_value=SandboxEndpoint(
                endpoint="gateway.invalid",
                headers={"X-OpenSandbox-Route": sandbox_id},
            )
        ),
    )


def fake_info(sandbox_id, state, metadata):
    return SimpleNamespace(
        id=sandbox_id,
        metadata=metadata,
        status=SimpleNamespace(state=state, reason=None, message=None),
    )


def fake_page(infos, more=False):
    return SimpleNamespace(sandbox_infos=infos, pagination=SimpleNamespace(has_next_page=more))


def fake_manager(monkeypatch):
    manager = MagicMock()
    manager.__aenter__.return_value = manager
    manager.kill_sandbox = AsyncMock()
    manager.list_sandbox_infos = AsyncMock()
    monkeypatch.setattr(osb.SandboxManager, "create", AsyncMock(return_value=manager))
    return manager


def mock_create(monkeypatch, create):
    sandboxes = {}

    async def post(**kwargs):
        sandbox = await create(**kwargs)
        sandboxes[sandbox.id] = sandbox
        return SimpleNamespace(id=sandbox.id)

    service = SimpleNamespace(create_sandbox=post)
    monkeypatch.setattr(osb.AdapterFactory, "create_sandbox_service", lambda _: service)
    monkeypatch.setattr(
        osb.Sandbox, "connect", AsyncMock(side_effect=lambda sandbox_id, **_: sandboxes[sandbox_id])
    )


@pytest.mark.parametrize(
    "failure",
    [
        SandboxApiException("gateway timeout", status_code=504),
        SandboxApiException("unavailable", status_code=503),
        SandboxApiException("Create sandbox failed: HTTP 408", status_code=408),
        TimeoutError("response timed out"),
        ConnectionResetError("disconnected after send"),
    ],
)
def test_adopts_running_sandbox_after_ambiguous_create_and_kills_duplicates(monkeypatch, failure):
    sandbox = fake_sandbox("running")
    manager = fake_manager(monkeypatch)
    create = AsyncMock(side_effect=failure)
    connect = AsyncMock(return_value=sandbox)
    mock_create(monkeypatch, create)
    monkeypatch.setattr(osb.Sandbox, "connect", connect)

    async def list_infos(filters):
        assert filters.metadata == create.call_args.kwargs["metadata"]
        infos = [fake_info("pending", SandboxState.PENDING, filters.metadata)]
        if manager.list_sandbox_infos.await_count > 1:
            infos.insert(0, fake_info("running", SandboxState.RUNNING, filters.metadata))
            infos.append(fake_info("other-app", SandboxState.RUNNING, {}))
            infos = [info for info in infos if info.id != "pending"]
        return fake_page(infos)

    manager.list_sandbox_infos.side_effect = list_infos
    sandbox.kill.side_effect = [
        SandboxApiException("transient kill failure", status_code=503),
        None,
    ]

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            assert executor.is_running
            assert sandbox.commands.run.await_count == 2
            install, launch = sandbox.commands.run.await_args_list
            assert shlex.split(install.args[0]) == ["bash", "-c", registry_layer(CONFIG.image)[0]]
            assert install.kwargs["opts"].uid == 0
            assert launch.kwargs["opts"].background is True
            assert registry_layer(CONFIG.image)[1] in shlex.split(launch.args[0])[2]

    asyncio.run(exercise())
    connect.assert_awaited_once()
    assert connect.call_args.args == ("running",)
    assert create.call_args.kwargs["metadata"][osb.APP_TAG] == "olmo-eval-test"
    assert create.call_args.kwargs["timeout"] == timedelta(seconds=CONFIG.deployment_timeout)
    assert create.call_args.kwargs["entrypoint"] == ["tail", "-f", "/dev/null"]
    assert create.call_args.kwargs["resource"] == {"cpu": "4", "memory": "16384Mi"}
    assert connect.call_args.kwargs["connection_config"].protocol == "https"
    manager.kill_sandbox.assert_awaited_once_with("pending")
    assert sandbox.kill.await_count == 2
    sandbox.close.assert_awaited_once()
    assert not osb._live


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("python:3.12-slim", "mirror/library/python:3.12-slim"),
        ("team/sandbox:tag", "mirror/team/sandbox:tag"),
        ("ghcr.io/team/sandbox:tag", "ghcr.io/team/sandbox:tag"),
        ("us-docker.pkg.dev/team/repo/image:tag", "us-docker.pkg.dev/team/repo/image:tag"),
        ("localhost:5000/team/image", "localhost:5000/team/image"),
    ],
)
def test_mirror(source, expected):
    assert mirror_image(source, "mirror/") == expected
    assert mirror_image(source, "") == source


def test_layer_commands_and_environment_match_default_dockerfile():
    extra = ("RUN echo extra",)
    dockerfile = build_swerex_dockerfile("ubuntu:22.04", extra).replace("\\\n", "")
    install, environment = registry_layer("ubuntu:22.04", extra)
    assert [line[4:] for line in dockerfile.splitlines() if line.startswith("RUN ")] == [
        step.removeprefix("(\n").removesuffix("\n)")
        for step in install.split(" &&\n")
        if step.startswith("(\n") and not step.startswith("(\ncurl -fsSL")
    ]
    assert "UV_UNMANAGED_INSTALL=/usr/local/bin" in install
    assert "https://astral.sh/uv/0.11.7/install.sh" in install
    assert environment.splitlines() == [
        f"export {line[4:]}" for line in dockerfile.splitlines() if line.startswith("ENV ")
    ]
    assert environment == 'export VIRTUAL_ENV="/root/venv"\nexport PATH="/root/venv/bin:$PATH"'


def test_creation_throttle_and_live_cap_block_then_release(monkeypatch):
    monkeypatch.setenv("OLMO_OPENSANDBOX_CREATE_CONCURRENCY", "1")
    monkeypatch.setenv("OLMO_OPENSANDBOX_MAX_LIVE", "2")
    config = replace(CONFIG, pristine_image=True)

    async def exercise():
        entered = asyncio.Queue()
        release_first = asyncio.Event()

        async def create(*args, **kwargs):
            sandbox = fake_sandbox(kwargs["metadata"][osb.CREATE_TAG])
            await entered.put(sandbox)
            if create_mock.await_count == 1:
                await release_first.wait()
            return sandbox

        create_mock = AsyncMock(side_effect=create)
        mock_create(monkeypatch, create_mock)
        first, second, third = (SandboxExecutor(config) for _ in range(3))
        try:
            start_first = asyncio.create_task(first.start())
            await asyncio.wait_for(entered.get(), 2)
            start_second = asyncio.create_task(second.start())
            start_third = asyncio.create_task(third.start())
            await asyncio.sleep(0.15)
            assert create_mock.await_count == 1
            release_first.set()
            await asyncio.wait_for(start_first, 2)
            # Either waiter can enter next, but there are only two live slots.
            second_sandbox = await asyncio.wait_for(entered.get(), 2)
            await asyncio.sleep(0.15)
            assert create_mock.await_count == 2
            assert second_sandbox.commands.run.await_count == 1
            assert sum(task.done() for task in (start_second, start_third)) == 1
            await first.stop()
            await asyncio.wait_for(asyncio.gather(start_second, start_third), 2)
            assert create_mock.await_count == 3
        finally:
            await asyncio.gather(first.stop(), second.stop(), third.stop())

    asyncio.run(exercise())


@pytest.mark.parametrize("stream", [None, True, False])
def test_gateway_death_surfaces_as_infrastructure_error(monkeypatch, stream):
    sandbox = fake_sandbox("gone", SandboxState.TERMINATED)
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    response = MagicMock(status=404)
    session = MagicMock()
    session.__aenter__.return_value = session
    session.post.return_value.__aenter__.return_value = response
    if stream is None:
        created = MagicMock(status=200, json=AsyncMock(return_value={"session_type": "bash"}))
        create_response = MagicMock()
        create_response.__aenter__.return_value = created
        session.post.side_effect = [create_response, session.post.return_value]
    monkeypatch.setattr(aiohttp, "ClientSession", MagicMock(return_value=session))

    async def exercise():
        async with SandboxExecutor(replace(CONFIG, pristine_image=True)) as executor:
            with pytest.raises(SandboxInfrastructureError, match="pod gone is Terminated"):
                if stream is None:
                    await executor.execute_in_session("pwd")
                else:
                    await executor.execute_command("pwd", stream=stream)

    asyncio.run(exercise())
    url = session.post.call_args.args[0]
    assert url.startswith("https://gateway.invalid/")
    assert url.endswith("/run_in_session" if stream is None else "/execute")
    headers = session.post.call_args.kwargs["headers"]
    assert headers["X-OpenSandbox-Route"] == "gone"
    assert headers["X-API-Key"] != "fake-key"
    sandbox.kill.assert_awaited_once()
    sandbox.get_info.assert_awaited_once()


def test_janitor_checks_exact_app_tag_state_and_all_pages(monkeypatch):
    manager = fake_manager(monkeypatch)
    ours = {osb.APP_TAG: "olmo-eval-test"}
    manager.list_sandbox_infos.side_effect = [
        fake_page(
            [
                fake_info("first", SandboxState.RUNNING, ours),
                fake_info("finished", SandboxState.TERMINATED, ours),
                fake_info("rl", SandboxState.RUNNING, {"open_instruct_app": "olmo-eval-test"}),
            ],
            more=True,
        ),
        fake_page(
            [
                fake_info("next", SandboxState.PENDING, ours),
                fake_info("other-run", SandboxState.RUNNING, {osb.APP_TAG: "olmo-eval-test-other"}),
            ]
        ),
    ]

    assert asyncio.run(osb.janitor("olmo-eval-test")) == 2
    filters = [call.args[0] for call in manager.list_sandbox_infos.await_args_list]
    assert [f.page for f in filters] == [1, 2]
    assert all(f.metadata == ours for f in filters)
    assert [call.args[0] for call in manager.kill_sandbox.await_args_list] == ["first", "next"]


@pytest.fixture
def swe_fixture(monkeypatch):
    swe = pytest.importorskip("olmo_eval.evals.external.benchmarks.swe_bench.eval")
    instance = swe.SWEBenchInstance.from_row(
        {
            "instance_id": "owner__repo-1",
            "repo": "owner/repo",
            "base_commit": "abc",
            "problem_statement": "Fix the task fixture",
            "image": "ghcr.io/org/swe-bench-fixture:0",
            "eval_script": "true",
            "log_parser": "parse_log_pytest",
            "eval_type": "pass_and_fail",
            "version": "1.0",
            "FAIL_TO_PASS": [],
            "PASS_TO_PASS": [],
            "patch": "gold",
        }
    )
    monkeypatch.setenv("OLMO_TRIAL_INFRA_RETRIES", "1")
    monkeypatch.setattr(swe, "load_instances", MagicMock(return_value=[instance]))
    return swe, instance


def test_swe_bench_retries_grader_infrastructure_errors(monkeypatch, swe_fixture):
    swe, instance = swe_fixture
    manager = fake_manager(monkeypatch)
    manager.list_sandbox_infos.return_value = fake_page([])
    monkeypatch.setattr(
        swe,
        "grade_in_sandbox",
        AsyncMock(
            side_effect=[
                SandboxInfrastructureError("lost grader"),
                swe.GradeResult(resolved=True, patch_applied=True, tests_ran=True),
            ]
        ),
    )
    sandboxes = [fake_sandbox("first"), fake_sandbox("retry")]
    create = AsyncMock(side_effect=sandboxes)
    mock_create(monkeypatch, create)
    monkeypatch.setattr(
        "olmo_eval.harness.sandbox.image.get_swerex_image",
        MagicMock(side_effect=AssertionError("local image build")),
    )

    result = asyncio.run(
        swe.SWEBenchVerifiedExternalEval().execute(
            SimpleNamespace(model_name="mock"),
            {"sandbox_mode": "opensandbox", "image_source": "dataset", "oracle": True},
        )
    )
    assert [call.kwargs["spec"].image for call in create.await_args_list] == [
        instance.image,
        instance.image,
    ]
    assert all(sb.commands.run.await_count == 2 for sb in sandboxes)
    assert all(sb.kill.await_count == 1 for sb in sandboxes)
    assert result.success
    assert result.metrics["resolve_rate"] == 1.0
    assert result.metadata["sandbox_mode"] == "opensandbox"
    manager.list_sandbox_infos.assert_awaited_once()


def test_timed_out_adoption_logs_diagnostics_and_kills_pending_sandbox(monkeypatch, caplog):
    monkeypatch.setenv("OLMO_OPENSANDBOX_READY_TIMEOUT_S", "1")
    monkeypatch.setattr(osb, "_POLL_INTERVAL", 0.1)
    manager = fake_manager(monkeypatch)
    create = AsyncMock(side_effect=SandboxApiException("gateway timeout", status_code=504))
    mock_create(monkeypatch, create)
    manager.list_sandbox_infos.side_effect = lambda filters: fake_page(
        [fake_info("stuck", SandboxState.PENDING, filters.metadata)]
    )
    manager.get_diagnostic_events = AsyncMock(
        return_value=SimpleNamespace(content="No nodes matched the pod resources")
    )

    with pytest.raises(SandboxInfrastructureError, match="did not become Running in 1s"):
        asyncio.run(SandboxExecutor(CONFIG).start())

    manager.get_diagnostic_events.assert_awaited_once_with("stuck", "all")
    assert "No nodes matched the pod resources" in caplog.text
    assert "fake-key" not in caplog.text
    manager.kill_sandbox.assert_awaited_once_with("stuck")
    assert not osb._live


@pytest.mark.parametrize("final_outcome", ["late", "empty", "unreachable"])
def test_adoption_rechecks_after_grace_before_releasing_slot(monkeypatch, final_outcome):
    monkeypatch.setenv("OLMO_OPENSANDBOX_READY_TIMEOUT_S", "1")
    monkeypatch.setattr(osb, "_POLL_INTERVAL", 0.1)
    monkeypatch.setattr(osb, "_ADOPTION_GRACE", 0.01)
    manager = fake_manager(monkeypatch)
    mock_create(monkeypatch, AsyncMock(side_effect=TimeoutError()))
    sleep = asyncio.sleep
    grace_elapsed = False

    async def track_grace(delay):
        nonlocal grace_elapsed
        await sleep(delay)
        if delay == osb._ADOPTION_GRACE:
            grace_elapsed = True

    def list_infos(filters):
        if grace_elapsed and final_outcome == "unreachable":
            raise SandboxApiException("list unavailable", status_code=503)
        if grace_elapsed and final_outcome == "late":
            return fake_page([fake_info("late", SandboxState.RUNNING, filters.metadata)])
        return fake_page([])

    monkeypatch.setattr(asyncio, "sleep", track_grace)
    manager.list_sandbox_infos.side_effect = list_infos
    with pytest.raises(SandboxInfrastructureError, match="did not become Running"):
        asyncio.run(SandboxExecutor(CONFIG).start())

    assert grace_elapsed
    assert manager.list_sandbox_infos.await_count > 1
    osb.Sandbox.connect.assert_not_awaited()
    if final_outcome == "late":
        manager.kill_sandbox.assert_awaited_once_with("late")
    else:
        manager.kill_sandbox.assert_not_awaited()
    if final_outcome == "unreachable":
        (reservation,) = osb._live.values()
        assert reservation.ambiguous and reservation.cleanup_pending
    else:
        assert not osb._live


def test_reaper_cleans_failed_stop_by_create_tag(monkeypatch):
    sandbox = fake_sandbox("leftover")
    sandbox.kill.side_effect = SandboxApiException("cannot kill", status_code=503)
    create = AsyncMock(return_value=sandbox)
    mock_create(monkeypatch, create)

    async def exercise():
        async with SandboxExecutor(replace(CONFIG, pristine_image=True)):
            pass

    asyncio.run(exercise())
    assert sandbox.kill.await_count == 2
    assert len(osb._live) == 1
    metadata = create.call_args.kwargs["metadata"]
    manager = MagicMock()
    manager.__enter__.return_value = manager
    manager.list_sandbox_infos.return_value = fake_page(
        [
            fake_info("leftover", SandboxState.RUNNING, metadata),
            fake_info("duplicate", SandboxState.RUNNING, metadata),
            fake_info("other", SandboxState.RUNNING, {osb.APP_TAG: metadata[osb.APP_TAG]}),
        ]
    )
    monkeypatch.setattr(osb.SandboxManagerSync, "create", MagicMock(return_value=manager))

    osb._reap()
    assert {call.args[0] for call in manager.kill_sandbox.call_args_list} == {
        "leftover",
        "duplicate",
    }


def test_beaker_external_eval_installs_opensandbox_without_local_container_setup(monkeypatch):
    from olmo_eval.cli.beaker.job_assembler import assemble_external_eval_job

    mirror = MagicMock(side_effect=AssertionError("local registry mirror is unnecessary"))
    monkeypatch.setattr("olmo_eval.launch.beaker.mirror.get_registry_mirror_url", mirror)
    job = assemble_external_eval_job(
        name="test",
        model="test-model",
        external_evals=["swe_bench_verified"],
        cluster="h100",
        num_gpus=1,
        workspace="ai2/test",
        beaker_image="test-image",
        eval_args={"sandbox_mode": "opensandbox"},
    )
    assert "opensandbox" in job.extras
    assert 'sandbox_mode="opensandbox"' in job.command
    assert not job.enable_sandbox
    assert not job.setup_registry_mirror
    assert "BEAKER_ALLOW_SUBCONTAINERS" not in job.env_vars
    mirror.assert_not_called()
    assert job.command[4:6] == ["olmo-eval", "run-external"]
    monkeypatch.delenv("OLMO_OPENSANDBOX_APP_NAME")
    monkeypatch.setenv("BEAKER_JOB_ID", "fixture-job")
    wrapped = subprocess.run(
        [
            *job.command[:4],
            sys.executable,
            "-c",
            'import os; print(os.environ["OLMO_OPENSANDBOX_APP_NAME"])',
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **job.env_vars},
    )
    assert wrapped.stdout.strip() == "olmo-eval-fixture-job"


def fake_gateway(monkeypatch, replies):
    client = MagicMock()
    client.__aenter__.return_value = client
    responses = []
    for reply in replies:
        if isinstance(reply, Exception):
            responses.append(reply)
            continue
        status, body = reply
        context = MagicMock()
        context.__aenter__.return_value = MagicMock(
            status=status, json=AsyncMock(return_value=body)
        )
        responses.append(context)
    client.post.side_effect = responses
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(aiohttp, "ClientSession", factory)
    return client, factory


def test_dead_rex_on_running_pod_is_a_scored_failure(monkeypatch):
    sandbox = fake_sandbox("running")
    sandbox.commands.run.side_effect = [
        Execution(exit_code=0),
        Execution(exit_code=0),
        Execution(
            exit_code=0, logs=ExecutionLogs(stdout=[OutputMessage(text="absent", timestamp=0)])
        ),
    ]
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    alive = AsyncMock(side_effect=[True, False, False, False, False])
    monkeypatch.setattr(osb.GatewayRuntime, "is_alive", alive)
    client, _ = fake_gateway(monkeypatch, [(504, {})] * 4)

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            with pytest.raises(SandboxRuntimeError, match="SWE-ReX stopped responding"):
                await executor.execute_command("pwd")
            assert not executor.is_running

    asyncio.run(exercise())
    assert client.post.call_count == 4
    assert sandbox.get_info.await_count >= 1
    assert alive.await_count == 5
    assert sandbox.commands.run.await_count == 3
    assert "pgrep" in sandbox.commands.run.await_args.args[0]


@pytest.mark.parametrize(
    "probe",
    [
        SandboxApiException("execd unreachable", status_code=503),
        TimeoutError(),
        Execution(exit_code=0),
        Execution(exit_code=1, error=ExecutionError(name="probe failed", value="1", timestamp=0)),
        Execution(
            exit_code=0, logs=ExecutionLogs(stderr=[OutputMessage(text="error", timestamp=0)])
        ),
    ],
)
def test_gateway_outage_on_running_pod_is_infrastructure(monkeypatch, probe):
    sandbox = fake_sandbox("running")
    sandbox.commands.run.side_effect = [Execution(exit_code=0), Execution(exit_code=0), probe]
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    monkeypatch.setattr(
        osb.GatewayRuntime, "is_alive", AsyncMock(side_effect=[True, False, False, False, False])
    )
    fake_gateway(monkeypatch, [(503, {})] * 4)

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            with pytest.raises(SandboxTransportError):
                await executor.execute_command("pwd")
            assert not executor.is_running

    asyncio.run(exercise())
    assert sandbox.commands.run.await_count == 3


def test_gateway_timeout_on_stale_running_pod_is_infrastructure(monkeypatch):
    sandbox = fake_sandbox("stale-running")
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    monkeypatch.setattr(
        osb.GatewayRuntime, "is_alive", AsyncMock(side_effect=[True, False, False, False, False])
    )
    fake_gateway(monkeypatch, [TimeoutError()] * 4)

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            with pytest.raises(SandboxTransportError) as raised:
                await executor.execute_command("pwd")
            assert isinstance(raised.value.__cause__, OpenSandboxGatewayError)
            assert isinstance(raised.value.__cause__, TimeoutError)
            assert not executor.is_running

    asyncio.run(exercise())
    assert sandbox.commands.run.await_count == 2


@pytest.mark.parametrize(
    "failure",
    [(404, {}), (511, {}), aiohttp.ClientConnectionError("disconnect"), TimeoutError()],
)
def test_gateway_failure_is_retryable_on_a_running_pod(monkeypatch, failure):
    sandbox = fake_sandbox("running")
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    client, _ = fake_gateway(monkeypatch, [failure, (200, {"stdout": "ok", "exit_code": 0})])

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            result = await executor.execute_command("pwd")
            assert result.success and result.output == "ok"
            assert executor.is_running

    asyncio.run(exercise())
    requests = client.post.call_args_list
    assert sandbox.get_info.await_count == 1
    assert len(requests) == 2
    assert (
        requests[0].kwargs["headers"]["X-Request-ID"]
        == requests[1].kwargs["headers"]["X-Request-ID"]
    )


def test_control_plane_404_is_trial_infrastructure(monkeypatch):
    sandbox = fake_sandbox("missing")
    sandbox.get_info.side_effect = SandboxApiException("missing", status_code=404)
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    client, _ = fake_gateway(monkeypatch, [(504, {})])

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            with pytest.raises(SandboxInfrastructureError, match=r"pod missing is gone \(404\)"):
                await executor.execute_command("pwd")
            assert not executor.is_running

    asyncio.run(exercise())
    assert client.post.call_count == 1


def test_grader_polls_again_after_exhausted_transient_transport_retries(monkeypatch):
    from olmo_eval.evals.external.benchmarks.swe_bench import grader

    sandbox = fake_sandbox("grader")
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    monkeypatch.setattr(grader, "EVAL_POLL_INTERVAL", 0)
    client, _ = fake_gateway(
        monkeypatch,
        [(200, {}), (200, {"exit_code": 0})]
        + [(503, {})] * 4
        + [(200, {"stdout": "0\n", "exit_code": 0})],
    )

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            assert await grader.run_eval_script(executor, "true", 5)
            assert executor.is_running

    asyncio.run(exercise())
    requests = client.post.call_args_list[2:]
    ids = [req.kwargs["headers"]["X-Request-ID"] for req in requests]
    assert len(set(ids[:4])) == 1
    assert ids[-1] != ids[0]


@pytest.mark.parametrize("which", ["staging", "launch", "execute", "write"])
def test_client_deadline_is_infrastructure(monkeypatch, which):
    sandbox = fake_sandbox("running")
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    real_wait_for = asyncio.wait_for

    async def expire_at_timeout(awaitable, timeout):
        if which == "launch" and timeout == 31.0:
            return await real_wait_for(awaitable, timeout)
        return await real_wait_for(awaitable, 0)

    monkeypatch.setattr(asyncio, "wait_for", expire_at_timeout)
    fake_gateway(monkeypatch, [(200, {"exit_code": 0})])

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            with pytest.raises(SandboxTransportError):
                if which == "write":
                    await executor.write_files({"/tmp/input": "data"})
                else:
                    await executor.execute_command("true", stream=which in {"staging", "launch"})

    asyncio.run(exercise())
    assert sandbox.get_info.await_count >= 1


def test_command_timeout_from_rex_remains_a_command_result(monkeypatch):
    sandbox = fake_sandbox("running")
    mock_create(monkeypatch, AsyncMock(return_value=sandbox))
    fake_gateway(
        monkeypatch,
        [
            (
                511,
                {
                    "swerexception": {
                        "class_path": "swerex.exceptions.CommandTimeoutError",
                        "message": "timeout from shell",
                    }
                },
            )
        ],
    )

    async def exercise():
        async with SandboxExecutor(CONFIG) as executor:
            result = await executor.execute_command("sleep 150", timeout=120)
            assert not result.success and result.error == "timeout"

    asyncio.run(exercise())
    sandbox.get_info.assert_not_called()


def test_failed_adoption_connect_reaps_running_pod(monkeypatch, caplog):
    manager = fake_manager(monkeypatch)
    manager.list_sandbox_infos.side_effect = lambda filters: fake_page(
        [fake_info("running", SandboxState.RUNNING, filters.metadata)]
    )
    mock_create(monkeypatch, AsyncMock(side_effect=ConnectionResetError()))
    monkeypatch.setattr(osb.Sandbox, "connect", AsyncMock(side_effect=TimeoutError()))
    with pytest.raises(
        SandboxInfrastructureError, match="Could not connect to OpenSandbox running"
    ):
        asyncio.run(SandboxExecutor(CONFIG).start())
    manager.kill_sandbox.assert_awaited_once_with("running")
    assert "OpenSandbox connect failed for running" in caplog.text
    assert not osb._live


def test_create_rejection_does_not_poll_for_a_pod(monkeypatch):
    manager = fake_manager(monkeypatch)
    create = AsyncMock(
        side_effect=SandboxApiException("Create sandbox failed: denied", status_code=403)
    )
    mock_create(monkeypatch, create)
    with pytest.raises(SandboxInfrastructureError, match="status=403"):
        asyncio.run(SandboxExecutor(CONFIG).start())
    manager.list_sandbox_infos.assert_not_awaited()
    assert not osb._live


@pytest.mark.parametrize(
    "failure",
    [
        SandboxReadyTimeoutException("execd readiness timeout"),
        SandboxApiException("Get endpoint for sandbox created failed", status_code=404),
    ],
)
def test_post_create_failure_kills_known_id_and_confirms_termination(monkeypatch, failure):
    manager = fake_manager(monkeypatch)
    mock_create(monkeypatch, AsyncMock(return_value=fake_sandbox("created")))
    monkeypatch.setattr(osb.Sandbox, "connect", AsyncMock(side_effect=failure))
    manager.get_sandbox_info = AsyncMock(
        side_effect=[
            fake_info("created", SandboxState.STOPPING, {}),
            SandboxApiException("gone", status_code=404),
        ]
    )

    with pytest.raises(SandboxInfrastructureError, match="sandbox_id=created"):
        asyncio.run(SandboxExecutor(CONFIG).start())

    manager.list_sandbox_infos.assert_not_awaited()
    manager.kill_sandbox.assert_awaited_once_with("created")
    assert [call.args for call in manager.get_sandbox_info.await_args_list] == [("created",)] * 2
    assert not osb._live and osb._creating == 0


def test_failed_confirmation_keeps_known_id_for_reaper(monkeypatch):
    manager = fake_manager(monkeypatch)
    mock_create(monkeypatch, AsyncMock(return_value=fake_sandbox("unconfirmed")))
    monkeypatch.setattr(osb.Sandbox, "connect", AsyncMock(side_effect=TimeoutError()))
    manager.get_sandbox_info = AsyncMock(
        side_effect=SandboxApiException("unavailable", status_code=503)
    )

    with pytest.raises(SandboxInfrastructureError, match="sandbox_id=unconfirmed"):
        asyncio.run(SandboxExecutor(CONFIG).start())

    manager.list_sandbox_infos.assert_not_awaited()
    manager.kill_sandbox.assert_awaited_once_with("unconfirmed")
    (reservation,) = osb._live.values()
    assert reservation.sandbox_ids == {"unconfirmed"}
    assert reservation.cleanup_pending and osb._creating == 0


def test_second_create_cancellation_cannot_orphan_a_pod(monkeypatch):
    sandbox = fake_sandbox("created")

    async def exercise():
        creating, finish_create = asyncio.Event(), asyncio.Event()

        async def create(*args, **kwargs):
            creating.set()
            await finish_create.wait()
            return sandbox

        mock_create(monkeypatch, create)
        starting = asyncio.create_task(SandboxExecutor(CONFIG).start())
        await creating.wait()
        starting.cancel()
        await asyncio.sleep(0)
        starting.cancel()
        await asyncio.sleep(0)
        finish_create.set()
        with pytest.raises(asyncio.CancelledError):
            await starting

    asyncio.run(exercise())
    sandbox.kill.assert_awaited_once()
    assert not osb._live and osb._creating == 0


def test_reservation_waits_for_live_trial_past_timeout(monkeypatch):
    monkeypatch.setenv("OLMO_OPENSANDBOX_MAX_LIVE", "1")
    monkeypatch.setenv("OLMO_OPENSANDBOX_RESERVE_TIMEOUT_S", "1")
    create = AsyncMock(side_effect=[fake_sandbox("first"), fake_sandbox("second")])
    mock_create(monkeypatch, create)

    async def exercise():
        second = SandboxExecutor(CONFIG)
        async with SandboxExecutor(CONFIG):
            waiting = asyncio.create_task(second.start())
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(waiting), 1.2)
            create.assert_awaited_once()
        try:
            await asyncio.wait_for(waiting, 2)
            assert second.is_running
        finally:
            await second.stop()

    asyncio.run(exercise())
    assert create.await_count == 2
    assert not osb._live


def test_reservation_times_out_when_unresolved_cleanup_holds_the_slot(monkeypatch):
    monkeypatch.setenv("OLMO_OPENSANDBOX_MAX_LIVE", "1")
    monkeypatch.setenv("OLMO_OPENSANDBOX_RESERVE_TIMEOUT_S", "1")
    sandbox = fake_sandbox("unclean")
    sandbox.kill.side_effect = SandboxApiException("unavailable", status_code=503)
    create = AsyncMock(return_value=sandbox)
    mock_create(monkeypatch, create)

    async def exercise():
        async with SandboxExecutor(CONFIG):
            pass
        with pytest.raises(SandboxInfrastructureError, match="slot held by unresolved cleanup"):
            await asyncio.wait_for(SandboxExecutor(CONFIG).start(), 2)

    asyncio.run(exercise())
    create.assert_awaited_once()


@pytest.mark.parametrize("concurrency", [0, 3])
def test_run_validates_max_concurrency_before_preflight(monkeypatch, swe_fixture, concurrency):
    swe, _ = swe_fixture
    monkeypatch.setenv("OLMO_OPENSANDBOX_MAX_LIVE", "2")
    manager = fake_manager(monkeypatch)

    with pytest.raises(ValueError, match=r"max_concurrency.*OLMO_OPENSANDBOX_MAX_LIVE \(2\)"):
        asyncio.run(
            swe.SWEBenchVerifiedExternalEval().execute(
                SimpleNamespace(model_name="mock"),
                {"sandbox_mode": "opensandbox", "max_concurrency": concurrency},
            )
        )

    manager.list_sandbox_infos.assert_not_awaited()
    swe.load_instances.assert_not_called()


@pytest.mark.parametrize("invalid", ["", "two", "1.5"])
def test_trial_retries_validated_before_preflight_or_scheduling(monkeypatch, swe_fixture, invalid):
    swe, _ = swe_fixture
    monkeypatch.setenv("OLMO_TRIAL_INFRA_RETRIES", invalid)
    manager = fake_manager(monkeypatch)
    with pytest.raises(ValueError, match="OLMO_TRIAL_INFRA_RETRIES must be an integer"):
        asyncio.run(
            swe.SWEBenchVerifiedExternalEval().execute(
                SimpleNamespace(model_name="mock"), {"sandbox_mode": "opensandbox"}
            )
        )
    swe.load_instances.assert_not_called()
    manager.list_sandbox_infos.assert_not_awaited()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (None, "OPEN_SANDBOX_API_KEY is required"),
        (SandboxApiException("denied", status_code=403), "status=403"),
        (ConnectionError("domain unreachable"), "could not list sandboxes"),
    ],
)
def test_preflight_aborts_before_loading_swe_instances(monkeypatch, swe_fixture, failure, message):
    swe, _ = swe_fixture
    manager = fake_manager(monkeypatch)
    manager.list_sandbox_infos.side_effect = failure
    if failure is None:
        monkeypatch.delenv("OPEN_SANDBOX_API_KEY")
    with pytest.raises(SandboxInfrastructureError, match=message):
        asyncio.run(
            swe.SWEBenchVerifiedExternalEval().execute(
                SimpleNamespace(model_name="mock"), {"sandbox_mode": "opensandbox"}
            )
        )
    assert manager.list_sandbox_infos.await_count == int(failure is not None)
    swe.load_instances.assert_not_called()


def test_exhausted_grader_retries_keep_last_completed_patch_and_trajectory(
    monkeypatch, swe_fixture, tmp_path
):
    from olmo_eval.common.types.trajectory import AgentTrajectory, AgentTurn

    swe, instance = swe_fixture
    manager = fake_manager(monkeypatch)
    manager.list_sandbox_infos.return_value = fake_page([])
    monkeypatch.setenv("OLMO_TRIAL_INFRA_RETRIES", "2")
    sandbox_ids = ["agent-1", "grader-1", "agent-2", "grader-2", "agent-3"]
    create = AsyncMock(side_effect=[fake_sandbox(name) for name in sandbox_ids])
    mock_create(monkeypatch, create)
    monkeypatch.setattr(
        swe,
        "snapshot_worktree",
        AsyncMock(side_effect=["base", "base", SandboxInfrastructureError("last agent lost")]),
    )
    monkeypatch.setattr(swe, "extract_patch", AsyncMock(side_effect=["first", "second"]))
    monkeypatch.setattr(
        swe, "grade_in_sandbox", AsyncMock(side_effect=SandboxInfrastructureError("grader lost"))
    )
    benchmark = swe.SWEBenchVerifiedExternalEval()

    async def run_agent(manager, instance, provider, args, result):
        result.trajectory = AgentTrajectory(
            turns=(AgentTurn.assistant(content=f"attempt {create.await_count}"),)
        )

    monkeypatch.setattr(benchmark, "_run_agent", run_agent)
    result = asyncio.run(
        benchmark.execute(
            SimpleNamespace(model_name="mock"), {"sandbox_mode": "opensandbox"}, str(tmp_path)
        )
    )
    assert not result.success and result.metrics == {}
    assert create.await_count == 5
    (prediction,) = result.predictions
    assert prediction["instance_metrics"] == {}
    assert prediction["model_patch"] == "second"
    progress = swe.load_progress(tmp_path / "swe_bench_verified_progress.jsonl")[
        instance.instance_id
    ]
    assert progress.patch == "second"
    assert progress.trajectory.turns[0].content == "attempt 3"
    assert progress.error == "last agent lost"


def test_sandbox_runtime_failure_is_scored_like_modal(monkeypatch, swe_fixture):
    swe, _ = swe_fixture
    manager = fake_manager(monkeypatch)
    manager.list_sandbox_infos.return_value = fake_page([])
    sandbox = fake_sandbox("grader")
    create = AsyncMock(return_value=sandbox)
    mock_create(monkeypatch, create)
    monkeypatch.setattr(
        swe, "grade_in_sandbox", AsyncMock(side_effect=SandboxRuntimeError("runtime died"))
    )
    result = asyncio.run(
        swe.SWEBenchVerifiedExternalEval().execute(
            SimpleNamespace(model_name="mock"), {"sandbox_mode": "opensandbox", "oracle": True}
        )
    )
    create.assert_awaited_once()
    assert result.metrics["resolve_rate"] == 0
    assert result.predictions[0]["instance_metrics"]["resolved"] == {"external": 0.0}


def test_effective_resources_saved_and_hashed_only_for_opensandbox(
    monkeypatch, swe_fixture, tmp_path
):
    from olmo_eval.common.types import compute_task_hash
    from olmo_eval.inference.providers.config import ProviderConfig
    from olmo_eval.runners.external import ExternalEvalRunner

    swe, _ = swe_fixture
    manager = fake_manager(monkeypatch)
    manager.list_sandbox_infos.return_value = fake_page([])
    monkeypatch.setattr(
        swe, "grade_in_sandbox", AsyncMock(return_value=swe.GradeResult(resolved=True))
    )
    create = AsyncMock(side_effect=[fake_sandbox("first"), fake_sandbox("second")])
    mock_create(monkeypatch, create)

    runner = ExternalEvalRunner(
        provider_config=ProviderConfig(kind="mock", model="fixture"),
        external_eval_names=["swe_bench_verified"],
        output_dir=str(tmp_path),
        eval_args={"sandbox_mode": "opensandbox", "oracle": True},
    )
    hashes = set()
    for cpu in (2, 3):
        monkeypatch.setenv("OLMO_MODAL_SANDBOX_KWARGS", json.dumps({"cpu": cpu, "memory": 8192}))
        result = runner.run()["swe_bench_verified"]
        assert result.success
        (task,) = json.loads((tmp_path / "metrics.json").read_text())["tasks"]
        assert task["config"]["opensandbox"] == {
            "cpu": str(cpu),
            "memory": "8192Mi",
            "domain": "https://testing.invalid",
            "app_name": "olmo-eval-test",
            "lifetime_seconds": CONFIG.deployment_timeout,
        }
        assert create.await_args.kwargs["resource"] == {"cpu": str(cpu), "memory": "8192Mi"}
        assert compute_task_hash(task["config"]) == task["task_hash"]
        hashes.add(task["task_hash"])
    assert len(hashes) == 2

    # Check saved Modal config against the unchanged external runner hash.
    runner.eval_args = {"sandbox_mode": "modal", "oracle": True}
    runner._save_results({"swe_bench_verified": result}, 1)
    (task,) = json.loads((tmp_path / "metrics.json").read_text())["tasks"]
    assert task["config"] == {"eval_name": "swe_bench_verified", **runner.eval_args}
    assert compute_task_hash(task["config"]) == task["task_hash"]


def test_opensandbox_app_name_from_beaker_ids_and_explicit_override(monkeypatch):
    monkeypatch.setenv("BEAKER_EXPERIMENT_ID", "experiment")
    monkeypatch.setenv("BEAKER_JOB_ID", "job")
    assert opensandbox_app_name() == "olmo-eval-test"
    monkeypatch.delenv("OLMO_OPENSANDBOX_APP_NAME")
    assert opensandbox_app_name() == "olmo-eval-job"
    monkeypatch.delenv("BEAKER_JOB_ID")
    assert opensandbox_app_name() == "olmo-eval-experiment"
    monkeypatch.delenv("BEAKER_EXPERIMENT_ID")
    assert opensandbox_app_name() == osb.opensandbox_app_name()
    assert opensandbox_app_name().startswith("olmo-eval-")


@pytest.mark.parametrize(
    "evals", [["openthoughts_tblite"], ["swe_bench_verified", "terminal_bench_2"]]
)
def test_beaker_and_runner_reject_unsupported_opensandbox_evals(evals):
    from olmo_eval.cli.beaker.job_assembler import assemble_external_eval_job
    from olmo_eval.inference.providers.config import ProviderConfig
    from olmo_eval.runners.external import ExternalEvalRunner

    arguments = {"sandbox_mode": "opensandbox"}
    with pytest.raises(ValueError, match=f"unsupported for: {evals[-1]}"):
        assemble_external_eval_job(
            name="test",
            model="mock",
            external_evals=evals,
            cluster="h100",
            num_gpus=1,
            workspace="ai2/test",
            beaker_image="test-image",
            eval_args=arguments,
        )
    with pytest.raises(ValueError, match=f"unsupported for: {evals[-1]}"):
        ExternalEvalRunner(
            ProviderConfig(kind="mock", model="fixture"),
            external_eval_names=evals,
            eval_args=arguments,
        ).validate()


def test_tb_direct_configuration_rejects_opensandbox():
    from olmo_eval.evals.external.benchmarks.terminal_bench.eval import TerminalBenchArgs

    with pytest.raises(ValueError, match="only supported by swe_bench_verified"):
        TerminalBenchArgs.from_dict({"sandbox_mode": "opensandbox"})
    assert TerminalBenchArgs.from_dict({"sandbox_mode": "modal"}).sandbox_mode == "modal"


def test_layer_env_applies_to_following_install_steps(monkeypatch):
    monkeypatch.setattr(
        "olmo_eval.harness.sandbox.opensandbox_image.build_swerex_dockerfile",
        lambda *_: (
            """FROM base
RUN test -z "$TEST_LAYER_ENV"
ENV TEST_LAYER_ENV="first value"
RUN test "$TEST_LAYER_ENV" = "first value" && export TEST_LAYER_ENV=leaked
RUN test "$TEST_LAYER_ENV" = "first value"
ENV TEST_LAYER_ENV="second value"
RUN test "$TEST_LAYER_ENV" = "second value"
"""
        ),
    )
    install, environment = registry_layer("base")
    monkeypatch.delenv("TEST_LAYER_ENV", raising=False)
    subprocess.run(["bash", "-c", install], check=True)
    subprocess.run(
        ["bash", "-c", environment + '\ntest "$TEST_LAYER_ENV" = "second value"'], check=True
    )


@pytest.mark.parametrize("long_status", [200, 504])
def test_smoke_uses_a_single_long_request_and_verifies_cleanup(monkeypatch, capsys, long_status):
    smoke = runpy.run_path(str(Path(__file__).parents[2] / "scripts/opensandbox/smoke.py"))
    sandbox = fake_sandbox("smoke")
    create = AsyncMock(return_value=sandbox)
    mock_create(monkeypatch, create)
    manager = fake_manager(monkeypatch)
    app_metadata = {osb.APP_TAG: "olmo-eval-test"}
    manager.list_sandbox_infos.side_effect = [
        fake_page([fake_info("leftover", SandboxState.RUNNING, app_metadata)]),
        fake_page([fake_info("leftover", SandboxState.STOPPING, app_metadata)]),
        fake_page([]),
    ]

    async def kill_leftover(sandbox_id):
        sandbox.kill.assert_awaited_once()
        assert sandbox_id == "leftover"

    manager.kill_sandbox.side_effect = kill_leftover
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    timeout = MagicMock(wraps=asyncio.timeout)
    monkeypatch.setattr(asyncio, "timeout", timeout)
    client, factory = fake_gateway(
        monkeypatch,
        [(200, {"session_type": "bash"})]
        + [(200, {"output": "fixture", "exit_code": 0})] * 4
        + [(long_status, {"output": "done\n", "exit_code": 0})],
    )
    assert asyncio.run(smoke["smoke"](CONFIG.image)) == (long_status == 200)
    fields = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert set(fields) >= {"create_seconds", "layer_install_seconds", "env", "id", "pwd", "which"}
    assert fields["long_command_returned"] == json.dumps(long_status == 200)
    assert fields["remaining_sandboxes"] == "0"
    create.assert_awaited_once()
    assert create.call_args.kwargs["timeout"] == timedelta(seconds=900)
    sandbox.kill.assert_awaited_once()
    manager.kill_sandbox.assert_awaited_once_with("leftover")
    assert [call.args[0].metadata for call in manager.list_sandbox_infos.await_args_list] == [
        app_metadata
    ] * 3
    sleep.assert_awaited_once_with(1)
    assert any(call.args == (180,) for call in timeout.call_args_list)
    assert client.post.call_count == 6
    assert client.post.call_args.kwargs["json"]["command"] == "sleep 150; echo done"
    assert client.post.call_args.kwargs["json"]["timeout"] == 170
    assert factory.call_args.kwargs["timeout"].total > 170
