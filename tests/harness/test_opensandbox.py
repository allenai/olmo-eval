"""OpenSandbox lifecycle and image tests with mocked SDK calls."""

import asyncio
import shlex
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from opensandbox.exceptions import SandboxApiException
from opensandbox.models import SandboxEndpoint, SandboxState
from opensandbox.models.execd import Execution

from olmo_eval.harness.sandbox import SandboxConfig, SandboxExecutor, SandboxInfrastructureError
from olmo_eval.harness.sandbox import opensandbox_deployment as osb
from olmo_eval.harness.sandbox.config import SandboxMode
from olmo_eval.harness.sandbox.image import build_swerex_dockerfile
from olmo_eval.harness.sandbox.opensandbox_image import mirror_image, registry_layer, task_image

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
    monkeypatch.setattr(osb.GatewayRuntime, "is_alive", AsyncMock(return_value=True))


def fake_sandbox(sandbox_id):
    return SimpleNamespace(
        id=sandbox_id,
        kill=AsyncMock(),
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


def test_adopts_running_sandbox_after_504_and_kills_tagged_duplicates(monkeypatch):
    sandbox = fake_sandbox("running")
    manager = fake_manager(monkeypatch)
    create = AsyncMock(side_effect=SandboxApiException("gateway timeout", status_code=504))
    connect = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(osb.Sandbox, "create", create)
    monkeypatch.setattr(osb.Sandbox, "connect", connect)

    async def list_infos(filters):
        assert filters.metadata == create.call_args.kwargs["metadata"]
        infos = [fake_info("pending", SandboxState.PENDING, filters.metadata)]
        if manager.list_sandbox_infos.await_count > 1:
            infos.insert(0, fake_info("running", SandboxState.RUNNING, filters.metadata))
            infos.append(fake_info("other-app", SandboxState.RUNNING, {}))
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
    assert create.call_args.kwargs["resource"] == {"cpu": "4", "memory": "16384Mi"}
    assert create.call_args.kwargs["connection_config"].protocol == "https"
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
        if not step.startswith("(\ncurl -fsSL")
    ]
    assert "UV_UNMANAGED_INSTALL=/usr/local/bin" in install
    assert "https://astral.sh/uv/0.11.7/install.sh" in install
    assert environment.splitlines() == [
        f"export {line[4:]}" for line in dockerfile.splitlines() if line.startswith("ENV ")
    ]
    assert environment == 'export VIRTUAL_ENV="/root/venv"\nexport PATH="/root/venv/bin:$PATH"'


def test_task_image_keys_by_combined_dockerfile_and_context(monkeypatch, tmp_path):
    monkeypatch.delenv("OLMO_OPENSANDBOX_TASK_REGISTRY", raising=False)
    with pytest.raises(SandboxInfrastructureError, match="OLMO_OPENSANDBOX_TASK_REGISTRY"):
        task_image(tmp_path)
    monkeypatch.setenv("OLMO_OPENSANDBOX_TASK_REGISTRY", "registry.invalid/team/")
    first, second = tmp_path / "first", tmp_path / "second"
    for path in (first, second):
        path.mkdir()
        (path / "Dockerfile").write_text("FROM ubuntu:22.04\nCOPY payload /tmp/\nUSER model\n")
        (path / "payload").write_bytes(b"test\0file")
    image, combined = task_image(first)
    assert image.startswith("registry.invalid/team/olmo-eval-task:")
    assert (image, combined) == task_image(second)
    layer = build_swerex_dockerfile("scratch", pristine=True, user="model")
    assert combined == (first / "Dockerfile").read_text() + layer.split("\n", 1)[1]
    assert combined.rstrip().endswith("USER model")
    assert task_image(first, ("RUN touch /extra",))[0] != image
    (second / "payload").write_bytes(b"changed")
    assert task_image(second)[0] != image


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
        monkeypatch.setattr(osb.Sandbox, "create", create_mock)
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
    sandbox = fake_sandbox("gone")
    monkeypatch.setattr(osb.Sandbox, "create", AsyncMock(return_value=sandbox))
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
            with pytest.raises(
                SandboxInfrastructureError, match=r"gone gateway failed \(HTTP 404\)"
            ):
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


@pytest.mark.parametrize("losses", [1, 2])
def test_tblite_retries_a_lost_trial_in_a_fresh_prebuilt_sandbox(monkeypatch, tmp_path, losses):
    from olmo_eval.common.types.trajectory import AgentTrajectory
    from olmo_eval.evals.external.benchmarks.terminal_bench import eval as tb
    from olmo_eval.evals.external.benchmarks.terminal_bench.task import TerminalBenchTask
    from olmo_eval.evals.external.benchmarks.terminal_bench.tblite import (
        OpenThoughtsTBLiteExternalEval,
    )
    from olmo_eval.evals.external.benchmarks.terminal_bench.verifier import VerificationResult

    (tmp_path / "Dockerfile").write_text("FROM ubuntu:22.04\nWORKDIR /testbed\n")
    task = TerminalBenchTask(
        task_id="fixture",
        image="",
        working_dir="/testbed",
        instruction="Inspect a file",
        agent_timeout=30,
        verifier_timeout=30,
        test_files={},
        solution_script="true",
        difficulty="easy",
        category="fixture",
        build_context=str(tmp_path),
    )
    monkeypatch.setenv("OLMO_OPENSANDBOX_TASK_REGISTRY", "registry.invalid/tasks")
    monkeypatch.setenv("OLMO_TRIAL_INFRA_RETRIES", "1")
    monkeypatch.setattr(tb.TerminalBenchLoader, "load_tasks", MagicMock(return_value=[task]))
    monkeypatch.setattr(tb.TerminalBenchVerifier, "inject_tests", AsyncMock())
    verify = AsyncMock(return_value=VerificationResult(1.0, "", 0))
    monkeypatch.setattr(tb.TerminalBenchVerifier, "run_verification", verify)

    sandboxes = [fake_sandbox("first"), fake_sandbox("retry")]
    create = AsyncMock(side_effect=sandboxes)
    monkeypatch.setattr(osb.Sandbox, "create", create)
    benchmark = OpenThoughtsTBLiteExternalEval()
    monkeypatch.setattr(
        benchmark,
        "_run_oracle",
        AsyncMock(
            side_effect=[
                *[SandboxInfrastructureError("gateway lost sandbox")] * losses,
                (AgentTrajectory(turns=()), "oracle"),
            ]
        ),
    )
    monkeypatch.setattr(
        benchmark, "_task_image", AsyncMock(side_effect=AssertionError("local image build"))
    )

    result = asyncio.run(
        benchmark.execute(
            SimpleNamespace(model_name="mock"),
            {"repo_path": str(tmp_path), "sandbox_mode": "opensandbox", "oracle": True},
        )
    )
    image, _ = task_image(tmp_path)
    assert [call.args[0] for call in create.await_args_list] == [image, image]
    assert all(sb.commands.run.await_count == 1 for sb in sandboxes)
    assert all(sb.kill.await_count == 1 for sb in sandboxes)
    assert result.metadata["sandbox_mode"] == "opensandbox"
    assert result.metadata["sandbox_app"] == "olmo-eval-test"
    assert result.metadata["num_infrastructure_failures"] == losses - 1
    assert result.predictions is not None
    if losses == 1:
        assert result.success
        verify.assert_awaited_once()
        assert result.metrics["pass_rate"] == 1.0
    else:
        assert not result.success
        verify.assert_not_called()
        assert result.metrics == {}
        assert result.predictions[0]["instance_metrics"] == {}


def test_swe_bench_retries_grader_infrastructure_errors(monkeypatch):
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
    monkeypatch.setattr(osb.Sandbox, "create", create)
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
    assert [call.args[0] for call in create.await_args_list] == [instance.image, instance.image]
    assert all(sb.commands.run.await_count == 2 for sb in sandboxes)
    assert all(sb.kill.await_count == 1 for sb in sandboxes)
    assert result.success
    assert result.metrics["resolve_rate"] == 1.0
    assert result.metadata["sandbox_mode"] == "opensandbox"


def test_timed_out_adoption_logs_diagnostics_and_kills_pending_sandbox(monkeypatch, caplog):
    monkeypatch.setenv("OLMO_OPENSANDBOX_READY_TIMEOUT_S", "1")
    monkeypatch.setattr(osb, "_POLL_INTERVAL", 0.1)
    manager = fake_manager(monkeypatch)
    create = AsyncMock(side_effect=SandboxApiException("gateway timeout", status_code=504))
    monkeypatch.setattr(osb.Sandbox, "create", create)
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


def test_reaper_cleans_failed_stop_by_create_tag(monkeypatch):
    sandbox = fake_sandbox("leftover")
    sandbox.kill.side_effect = SandboxApiException("cannot kill", status_code=503)
    create = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(osb.Sandbox, "create", create)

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
        external_evals=["openthoughts_tblite"],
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
