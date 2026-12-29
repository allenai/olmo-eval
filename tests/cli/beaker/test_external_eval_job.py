"""Tests for provider extra and isolated venv selection in external eval Beaker jobs."""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner

from olmo_eval.cli.beaker.job_assembler import assemble_external_eval_job
from olmo_eval.cli.beaker.launch import launch as beaker_launch_cmd
from olmo_eval.cli.run_external import run_external
from olmo_eval.common.constants.models import get_model_presets
from olmo_eval.common.types import ProviderKind
from olmo_eval.evals.external.base import ExternalEvalResult
from olmo_eval.inference.providers.config import ProviderConfig
from olmo_eval.inference.providers.vllm_server import VLLMServerProvider
from olmo_eval.launch.beaker.launcher import BeakerLauncher


def _assemble(**kwargs: Any):
    defaults: dict[str, Any] = {
        "name": "test-external",
        "model": "test-model",
        "external_evals": ["tau2_bench"],
        "cluster": "h100",
        "num_gpus": 1,
        "workspace": "ai2/test",
        "beaker_image": "test-image",
    }
    defaults.update(kwargs)
    with (
        patch("olmo_eval.cli.beaker.job_assembler.cluster_has_weka", return_value=False),
        patch(
            "olmo_eval.launch.beaker.mirror.get_registry_mirror_url",
            side_effect=RuntimeError("offline test"),
        ),
    ):
        return assemble_external_eval_job(**defaults)


def _render_install_cmd(job: Any) -> str:
    launcher = object.__new__(BeakerLauncher)
    return launcher._build_install_cmd(
        job.extras,
        provider_packages=job.provider_packages,
        vllm_isolated_venv=job.vllm_isolated_venv,
    )


def _provider_flag_value(command: list[str]) -> str | None:
    if "--provider" not in command:
        return None
    return command[command.index("--provider") + 1]


def _parse_run_external_command(command: list[str]) -> dict[str, Any]:
    assert command[:2] == ["olmo-eval", "run-external"]
    ctx = run_external.make_context("run-external", list(command[2:]))
    return dict(ctx.params)


def _invoke_launch_external_dry_run(extra_args: list[str]) -> tuple[Any, list[Any]]:
    """Invoke ``beaker launch -E tau2_bench`` in dry-run mode and return (result, jobs)."""
    captured_jobs: list[Any] = []
    fake_launcher = MagicMock()
    fake_launcher.beaker.user_name = "test-user"
    fake_launcher._workspace = "ai2/test"
    fake_launcher.beaker_token_secret.return_value = None

    def _capture_launch(_launcher: Any, job_configs: list[Any], _dry_run: bool) -> list[str]:
        captured_jobs.extend(job_configs)
        return []

    cli_args = [
        "-E",
        "tau2_bench",
        "-c",
        "h100",
        "--workspace",
        "ai2/test",
        "--dry-run",
        "--no-upload",
        *extra_args,
    ]
    runner = CliRunner()
    with (
        patch.object(sys, "argv", ["olmo-eval", "beaker", "launch", *cli_args]),
        patch("olmo_eval.launch.BeakerLauncher", return_value=fake_launcher),
        patch("olmo_eval.cli.beaker.launch._handle_group_creation"),
        patch("olmo_eval.cli.beaker.launch._prepare_secrets", return_value=([], [])),
        patch(
            "olmo_eval.cli.beaker.credentials.CredentialManager.detect_and_setup",
            return_value=(False, False),
        ),
        patch("olmo_eval.cli.beaker.credentials.CredentialManager.display_aws_info"),
        patch("olmo_eval.cli.beaker.launch._launch_jobs", side_effect=_capture_launch),
        patch("olmo_eval.cli.beaker.job_assembler.cluster_has_weka", return_value=False),
        patch(
            "olmo_eval.launch.beaker.mirror.get_registry_mirror_url",
            side_effect=RuntimeError("offline test"),
        ),
    ):
        result = runner.invoke(beaker_launch_cmd, cli_args)

    return result, captured_jobs


def _launch_external_dry_run(extra_args: list[str]) -> list[Any]:
    """Invoke ``olmo-eval beaker launch -E tau2_bench`` in dry-run mode and capture job configs."""
    result, captured_jobs = _invoke_launch_external_dry_run(extra_args)
    assert result.exit_code == 0, f"beaker launch failed:\n{result.output}\n{result.exception!r}"
    return captured_jobs


def _replay_real_vllm_server_provider(command: list[str], tmp_path: Any) -> tuple[Any, MagicMock]:
    """Replay ``run-external`` with real ``create_provider()`` and a stubbed ``vllm`` module."""
    fake_llm = MagicMock(name="vllm.LLM")
    fake_vllm_module = types.ModuleType("vllm")
    fake_vllm_module.LLM = fake_llm  # type: ignore[attr-defined]
    fake_vllm_module.SamplingParams = MagicMock()  # type: ignore[attr-defined]

    created_providers: list[Any] = []
    fake_eval = MagicMock()

    async def _capture_provider(*, provider: Any, **_kwargs: Any) -> ExternalEvalResult:
        created_providers.append(provider)
        return ExternalEvalResult(name="tau2_bench", success=True, metrics={"pass^1": 1.0})

    fake_eval.execute_with_provider = _capture_provider

    assert command[:2] == ["olmo-eval", "run-external"]
    args = list(command[2:])
    args[args.index("-O") + 1] = str(tmp_path)

    runner = CliRunner()
    with (
        patch.dict(sys.modules, {"vllm": fake_vllm_module}),
        patch("olmo_eval.inference._print_model_config"),
        patch(
            "olmo_eval.runners.external.runner.get_external_eval",
            return_value=fake_eval,
        ),
        patch("olmo_eval.runners.external.runner.VLLMMetricsMonitor"),
    ):
        result = runner.invoke(run_external, [*args, "--no-upload", "--no-metrics"])

    assert result.exit_code == 0, f"run-external failed:\n{result.output}\n{result.exception!r}"
    assert len(created_providers) == 1
    return created_providers[0], fake_llm


def _replay_run_external_branch(command: list[str], tmp_path: Any) -> dict[str, Any]:
    """Replay a generated ``run-external`` command and record the runner's provider branch."""
    assert command[:2] == ["olmo-eval", "run-external"]
    args = list(command[2:])
    # Redirect output dir into tmp_path so dry/mocked replay never writes to /results.
    out_idx = args.index("-O") + 1
    args[out_idx] = str(tmp_path)

    events: dict[str, Any] = {
        "started_local_server": False,
        "provider_config": None,
        "created_provider": None,
        "created_provider_args": None,
    }

    fake_eval = MagicMock()

    async def _fake_execute_with_provider(**_kwargs: Any) -> ExternalEvalResult:
        return ExternalEvalResult(
            name="tau2_bench",
            success=True,
            metrics={"pass^1": 1.0},
        )

    fake_eval.execute_with_provider = _fake_execute_with_provider

    def _fake_start_server(self: Any) -> Any:
        events["started_local_server"] = True
        events["provider_config"] = self.provider_config
        server = MagicMock()
        server.base_url = "http://localhost:8000/v1"
        server.model_name = self.provider_config.model
        return server

    def _fake_create_provider(self: ProviderConfig) -> Any:
        events["provider_config"] = self
        events["created_provider_args"] = (str(self.kind), self.model, self.base_url)
        provider = MagicMock()
        provider.base_url = self.base_url
        provider.model_name = self.model
        events["created_provider"] = provider
        return provider

    runner = CliRunner()
    with (
        patch(
            "olmo_eval.runners.external.runner.ExternalEvalRunner._start_server",
            new=_fake_start_server,
        ),
        patch(
            "olmo_eval.inference.providers.config.ProviderConfig.create_provider",
            new=_fake_create_provider,
        ),
        patch(
            "olmo_eval.runners.external.runner.get_external_eval",
            return_value=fake_eval,
        ),
        patch("olmo_eval.runners.external.runner.VLLMMetricsMonitor"),
    ):
        result = runner.invoke(run_external, [*args, "--no-upload", "--no-metrics"])

    assert result.exit_code == 0, f"run-external failed:\n{result.output}\n{result.exception!r}"
    return events


@pytest.mark.parametrize(
    ("model", "provider_kind"),
    [
        ("gpt-4o", "litellm"),
        ("gpt-4o", None),
        ("o3-mini-2025-01-31-medium", "litellm"),
        ("cirrascale-olmo-3-7b-instruct", None),
        ("custom/api-model", "litellm"),
        # Explicit provider_kind must override a vLLM model preset.
        ("llama3.1-8b", "litellm"),
    ],
)
def test_litellm_external_eval_installs_litellm_without_vllm(
    model: str, provider_kind: str | None
) -> None:
    job = _assemble(model=model, provider_kind=provider_kind, num_gpus=0)

    assert _provider_flag_value(job.command) == "litellm"
    assert job.vllm_isolated_venv is False
    assert "litellm" in job.extras
    assert "vllm" not in job.extras
    assert "clients" not in job.extras

    install_cmd = _render_install_cmd(job)
    assert "litellm" in install_cmd
    assert "/opt/vllm-venv" not in install_cmd
    assert "VLLM_PYTHON" not in install_cmd
    assert "vllm" not in install_cmd
    assert "clients" not in install_cmd


def test_litellm_external_eval_with_openhands_scaffold_avoids_clients_conflict() -> None:
    job = _assemble(
        model="gpt-4o",
        provider_kind="litellm",
        num_gpus=0,
        eval_args={"scaffold": "openhands"},
    )

    assert job.vllm_isolated_venv is False
    assert "litellm" in job.extras
    assert "openhands" in job.extras
    assert "vllm" not in job.extras
    assert "clients" not in job.extras


@pytest.mark.parametrize(
    ("model", "provider_kind", "expected_flag"),
    [
        ("llama3.1-8b", "vllm", "vllm"),
        ("llama3.1-8b", None, None),
        ("qwen3-coder-30b", "vllm_server", "vllm_server"),
        ("qwen3-coder-30b", None, None),
        ("custom/hf-model", "vllm_server", "vllm_server"),
        ("custom/hf-model", None, None),
    ],
)
def test_local_vllm_external_eval_uses_isolated_vllm_server_venv(
    model: str, provider_kind: str | None, expected_flag: str | None
) -> None:
    job = _assemble(model=model, provider_kind=provider_kind)

    assert _provider_flag_value(job.command) == expected_flag
    assert job.vllm_isolated_venv is True
    assert "vllm" in job.extras
    assert "clients" in job.extras
    assert "litellm" not in job.extras

    install_cmd = _render_install_cmd(job)
    assert "/opt/vllm-venv" in install_cmd
    assert "export VLLM_PYTHON=/opt/vllm-venv/bin/python" in install_cmd
    assert ".[vllm]" in install_cmd


@pytest.mark.parametrize(
    ("model", "provider_kind"),
    [
        ("custom/hf-model", "vllm_server"),
        ("custom/hf-model", None),
        ("qwen3-coder-30b", "vllm_server"),
        ("qwen3-coder-30b", None),
        ("llama3.1-8b", None),
    ],
)
def test_remote_vllm_server_external_eval_installs_only_clients_extra(
    model: str, provider_kind: str | None
) -> None:
    base_url = "http://remote-vllm:8000/v1"
    job = _assemble(model=model, provider_kind=provider_kind, base_url=base_url, num_gpus=0)

    assert job.command[job.command.index("--base-url") + 1] == base_url
    assert job.vllm_isolated_venv is False
    assert "clients" in job.extras
    assert "vllm" not in job.extras
    assert "litellm" not in job.extras

    install_cmd = _render_install_cmd(job)
    assert "/opt/vllm-venv" not in install_cmd
    assert "vllm" not in install_cmd
    assert "clients" in install_cmd


def test_beaker_launch_kwarg_override_litellm_preset_to_local_vllm_server(tmp_path: Any) -> None:
    jobs = _launch_external_dry_run(
        ["-m", "gpt-4o", "-K", "kind=vllm_server", "-K", "model=Qwen/Qwen3-4B"]
    )
    assert len(jobs) == 1
    job = jobs[0]

    assert _provider_flag_value(job.command) == "vllm_server"
    assert job.vllm_isolated_venv is True
    assert "vllm" in job.extras
    assert "clients" in job.extras
    assert "litellm" not in job.extras

    install_cmd = _render_install_cmd(job)
    assert "/opt/vllm-venv" in install_cmd
    assert "export VLLM_PYTHON=/opt/vllm-venv/bin/python" in install_cmd
    assert ".[vllm]" in install_cmd

    events = _replay_run_external_branch(job.command, tmp_path)
    assert events["started_local_server"] is True
    assert str(events["provider_config"].kind) == "vllm_server"
    assert events["provider_config"].model == "Qwen/Qwen3-4B"


def test_beaker_launch_kwarg_override_custom_model_to_litellm(tmp_path: Any) -> None:
    jobs = _launch_external_dry_run(
        [
            "-m",
            "custom/path",
            "-K",
            "kind=litellm",
            "-K",
            "base_url=https://remote.invalid/v1",
        ]
    )
    assert len(jobs) == 1
    job = jobs[0]

    assert _provider_flag_value(job.command) == "litellm"
    assert job.vllm_isolated_venv is False
    assert "litellm" in job.extras
    assert "vllm" not in job.extras
    assert "clients" not in job.extras

    install_cmd = _render_install_cmd(job)
    assert "litellm" in install_cmd
    assert "/opt/vllm-venv" not in install_cmd
    assert "vllm" not in install_cmd
    assert "clients" not in install_cmd

    events = _replay_run_external_branch(job.command, tmp_path)
    assert events["started_local_server"] is False
    assert events["created_provider_args"] == (
        "litellm",
        "custom/path",
        "https://remote.invalid/v1",
    )


@pytest.mark.parametrize("model", ["qwen3-coder-30b", "custom/path"])
def test_beaker_launch_kwarg_remote_base_url_skips_vllm_install(model: str, tmp_path: Any) -> None:
    jobs = _launch_external_dry_run(["-m", model, "-K", "base_url=https://remote.invalid/v1"])
    assert len(jobs) == 1
    job = jobs[0]

    assert job.vllm_isolated_venv is False
    assert "clients" in job.extras
    assert "vllm" not in job.extras
    assert "litellm" not in job.extras

    install_cmd = _render_install_cmd(job)
    assert "/opt/vllm-venv" not in install_cmd
    assert "vllm" not in install_cmd
    assert "clients" in install_cmd

    events = _replay_run_external_branch(job.command, tmp_path)
    assert events["started_local_server"] is False
    assert events["created_provider_args"][0] == "vllm_server"
    assert events["created_provider_args"][2] == "https://remote.invalid/v1"


def test_custom_remote_preset_and_base_url_clearing_semantics(tmp_path: Any) -> None:
    remote_preset = ProviderConfig(
        kind=ProviderKind.VLLM_SERVER,
        model="org/remote-model",
        base_url="https://preset.invalid/v1",
    )
    patched_presets = {**get_model_presets(), "custom-remote-vllm": remote_preset}

    with patch(
        "olmo_eval.common.constants.models.get_model_presets",
        return_value=patched_presets,
    ):
        # Direct call omitting base_url inherits preset base_url -> remote clients-only install.
        remote_job = _assemble(model="custom-remote-vllm", provider_kind=None, num_gpus=0)
        assert remote_job.vllm_isolated_venv is False
        assert "clients" in remote_job.extras
        assert "vllm" not in remote_job.extras
        remote_events = _replay_run_external_branch(remote_job.command, tmp_path / "remote")
        assert remote_events["started_local_server"] is False
        assert remote_events["created_provider_args"] == (
            "vllm_server",
            "org/remote-model",
            "https://preset.invalid/v1",
        )

        # Clearing preset base_url via -K base_url= (empty string) switches runner to local vLLM.
        cleared_jobs = _launch_external_dry_run(["-m", "custom-remote-vllm", "-K", "base_url="])
        assert len(cleared_jobs) == 1
        cleared_job = cleared_jobs[0]
        assert cleared_job.vllm_isolated_venv is True
        assert "vllm" in cleared_job.extras
        assert "clients" in cleared_job.extras
        cleared_events = _replay_run_external_branch(cleared_job.command, tmp_path / "cleared")
        assert cleared_events["started_local_server"] is True
        assert cleared_events["provider_config"].base_url == ""

        # -K base_url=null is ignored by with_overrides and retains the preset's remote URL.
        null_job = _assemble(
            model="custom-remote-vllm",
            provider_kind="vllm_server",
            base_url="https://override.invalid/v1",
            provider_kwargs={"base_url": None},
            num_gpus=0,
        )
        assert null_job.vllm_isolated_venv is False
        assert "clients" in null_job.extras
        assert "vllm" not in null_job.extras
        null_events = _replay_run_external_branch(null_job.command, tmp_path / "null")
        assert null_events["started_local_server"] is False
        assert null_events["created_provider_args"][2] == "https://preset.invalid/v1"


def test_kwarg_base_url_null_reverts_cli_base_url_to_local_when_preset_has_none(
    tmp_path: Any,
) -> None:
    job = _assemble(
        model="qwen3-coder-30b",
        provider_kind="vllm_server",
        base_url="https://override.invalid/v1",
        provider_kwargs={"base_url": None},
    )

    assert job.vllm_isolated_venv is True
    assert "vllm" in job.extras
    assert "clients" in job.extras

    events = _replay_run_external_branch(job.command, tmp_path)
    assert events["started_local_server"] is True
    assert events["provider_config"].base_url is None


def test_kwarg_kind_null_preserves_preset_provider_kind(tmp_path: Any) -> None:
    job = _assemble(
        model="gpt-4o",
        provider_kind="vllm_server",
        provider_kwargs={"kind": None},
        num_gpus=0,
    )

    assert job.vllm_isolated_venv is False
    assert "litellm" in job.extras
    assert "vllm" not in job.extras
    assert "clients" not in job.extras

    events = _replay_run_external_branch(job.command, tmp_path)
    assert events["started_local_server"] is False
    assert events["created_provider_args"][0] == "litellm"


@pytest.mark.parametrize(
    ("extra_kwargs"),
    [
        {"base_url": "https://remote.invalid/v1"},
        {"provider_kwargs": {"base_url": "https://remote.invalid/v1"}},
    ],
)
def test_inferred_vllm_preset_with_remote_base_url_uses_remote_vllm_server(
    extra_kwargs: dict[str, Any], tmp_path: Any
) -> None:
    """Omitting provider_kind for a vllm preset with remote base_url must not load locally."""
    job = _assemble(model="llama3.1-8b", provider_kind=None, num_gpus=0, **extra_kwargs)

    assert _provider_flag_value(job.command) is None
    assert job.vllm_isolated_venv is False
    assert "clients" in job.extras
    assert "vllm" not in job.extras
    assert "litellm" not in job.extras

    # Replay through real Click parsing and real ProviderConfig.create_provider() while
    # instrumenting vllm.LLM to prove no local GPU engine is ever instantiated.
    provider, fake_llm = _replay_real_vllm_server_provider(job.command, tmp_path)
    assert isinstance(provider, VLLMServerProvider)
    assert provider._server is None
    assert provider.base_url == "https://remote.invalid/v1"
    assert provider.model_name == "meta-llama/Meta-Llama-3.1-8B"
    assert fake_llm.call_count == 0


@pytest.mark.parametrize(
    ("model", "base_url", "provider_kwargs", "expected_model_name"),
    [
        ("llama3.1-8b", "https://remote.invalid/v1", None, "meta-llama/Meta-Llama-3.1-8B"),
        (
            "llama3.1-8b",
            None,
            {"base_url": "https://remote.invalid/v1"},
            "meta-llama/Meta-Llama-3.1-8B",
        ),
        ("custom/hf-model", "https://remote.invalid/v1", None, "custom/hf-model"),
        (
            "custom/hf-model",
            None,
            {"base_url": "https://remote.invalid/v1"},
            "custom/hf-model",
        ),
    ],
)
def test_vllm_provider_kind_with_remote_base_url_routes_to_remote_vllm_server(
    model: str,
    base_url: str | None,
    provider_kwargs: dict[str, Any] | None,
    expected_model_name: str,
    tmp_path: Any,
) -> None:
    job = _assemble(
        model=model,
        provider_kind="vllm",
        base_url=base_url,
        provider_kwargs=provider_kwargs,
        num_gpus=0,
    )

    assert _provider_flag_value(job.command) == "vllm_server"
    assert job.vllm_isolated_venv is False
    assert "clients" in job.extras
    assert "vllm" not in job.extras
    assert "litellm" not in job.extras

    provider, fake_llm = _replay_real_vllm_server_provider(job.command, tmp_path)
    assert isinstance(provider, VLLMServerProvider)
    assert provider._server is None
    assert provider.base_url == "https://remote.invalid/v1"
    assert provider.model_name == expected_model_name
    assert fake_llm.call_count == 0


@pytest.mark.parametrize(
    ("model", "provider_kind", "base_url", "provider_kwargs"),
    [
        ("gpt-4o", None, "https://remote.invalid/v1", {"kind": "vllm"}),
        ("llama3.1-8b", "vllm", None, {"kind": "vllm", "base_url": "https://remote.invalid/v1"}),
        (
            "custom/hf-model",
            "vllm_server",
            None,
            {"kind": "vllm", "base_url": "https://remote.invalid/v1"},
        ),
        ("llama3.1-8b", "vllm", None, {"kind": None, "base_url": "https://remote.invalid/v1"}),
    ],
)
def test_explicit_kwarg_vllm_with_remote_base_url_raises_value_error(
    model: str,
    provider_kind: str | None,
    base_url: str | None,
    provider_kwargs: dict[str, Any] | None,
) -> None:
    with pytest.raises(ValueError, match="vllm_server"):
        _assemble(
            model=model,
            provider_kind=provider_kind,
            base_url=base_url,
            provider_kwargs=provider_kwargs,
            num_gpus=0,
        )


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-m", "llama3.1-8b", "-K", "kind=vllm", "-K", "base_url=https://remote.invalid/v1"],
        ["-m", "gpt-4o", "-K", "kind=vllm", "-K", "base_url=https://remote.invalid/v1"],
        ["-m", "custom/path", "-K", "kind=vllm", "-K", "base_url=https://remote.invalid/v1"],
        ["-m", "llama3.1-8b", "-K", "kind=null", "-K", "base_url=https://remote.invalid/v1"],
    ],
)
def test_beaker_launch_explicit_kwarg_vllm_with_remote_base_url_fails_fast(
    extra_args: list[str],
) -> None:
    result, captured_jobs = _invoke_launch_external_dry_run(extra_args)

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "vllm_server" in str(result.exception)
    assert captured_jobs == []


def test_beaker_launch_remote_base_url_on_vllm_preset_connects_remotely(tmp_path: Any) -> None:
    """Top-level ``beaker launch -m llama3.1-8b -K base_url=...`` must connect remotely."""
    jobs = _launch_external_dry_run(
        ["-m", "llama3.1-8b", "-K", "base_url=https://remote.invalid/v1"]
    )
    assert len(jobs) == 1
    job = jobs[0]

    assert _provider_flag_value(job.command) == "vllm_server"
    assert job.vllm_isolated_venv is False
    assert "clients" in job.extras
    assert "vllm" not in job.extras
    assert "litellm" not in job.extras

    install_cmd = _render_install_cmd(job)
    assert "clients" in install_cmd
    assert "/opt/vllm-venv" not in install_cmd
    assert "VLLM_PYTHON" not in install_cmd
    assert "vllm" not in install_cmd

    # Replay through real Click parsing and real ProviderConfig.create_provider() while
    # instrumenting vllm.LLM to prove no local GPU engine is ever instantiated.
    provider, fake_llm = _replay_real_vllm_server_provider(job.command, tmp_path)
    assert isinstance(provider, VLLMServerProvider)
    assert provider._server is None
    assert provider.base_url == "https://remote.invalid/v1"
    assert provider.model_name == "meta-llama/Meta-Llama-3.1-8B"
    assert fake_llm.call_count == 0

    # JSON dict -K form for remote base_url on a vLLM preset behaves identically.
    json_jobs = _launch_external_dry_run(
        ["-m", "llama3.1-8b", "-K", '{"base_url": "https://remote.invalid/v1"}']
    )
    assert len(json_jobs) == 1
    assert _provider_flag_value(json_jobs[0].command) == "vllm_server"
    assert json_jobs[0].vllm_isolated_venv is False
    assert "clients" in json_jobs[0].extras
    assert "vllm" not in json_jobs[0].extras


def test_beaker_launch_mixed_models_with_remote_base_url(tmp_path: Any) -> None:
    """Mixed-model launches with a vLLM preset and remote ``-K base_url`` must succeed."""
    jobs_custom = _launch_external_dry_run(
        [
            "-m",
            "llama3.1-8b",
            "-m",
            "custom/path",
            "-K",
            "base_url=https://remote.invalid/v1",
        ]
    )
    assert len(jobs_custom) == 2
    for idx, (job, expected_model) in enumerate(
        zip(jobs_custom, ["meta-llama/Meta-Llama-3.1-8B", "custom/path"], strict=True)
    ):
        assert _provider_flag_value(job.command) == "vllm_server"
        assert job.vllm_isolated_venv is False
        assert "clients" in job.extras
        assert "vllm" not in job.extras
        provider, fake_llm = _replay_real_vllm_server_provider(
            job.command, tmp_path / f"mixed-custom-{idx}"
        )
        assert isinstance(provider, VLLMServerProvider)
        assert provider._server is None
        assert provider.base_url == "https://remote.invalid/v1"
        assert provider.model_name == expected_model
        assert fake_llm.call_count == 0

    jobs_litellm = _launch_external_dry_run(
        [
            "-m",
            "llama3.1-8b",
            "-m",
            "gpt-4o",
            "-K",
            "base_url=https://remote.invalid/v1",
        ]
    )
    assert len(jobs_litellm) == 2
    vllm_job, litellm_job = jobs_litellm

    assert _provider_flag_value(vllm_job.command) == "vllm_server"
    assert vllm_job.vllm_isolated_venv is False
    assert "clients" in vllm_job.extras
    assert "vllm" not in vllm_job.extras
    vllm_provider, fake_llm = _replay_real_vllm_server_provider(
        vllm_job.command, tmp_path / "mixed-litellm-0"
    )
    assert isinstance(vllm_provider, VLLMServerProvider)
    assert vllm_provider._server is None
    assert vllm_provider.base_url == "https://remote.invalid/v1"
    assert vllm_provider.model_name == "meta-llama/Meta-Llama-3.1-8B"
    assert fake_llm.call_count == 0

    assert _provider_flag_value(litellm_job.command) == "litellm"
    assert litellm_job.vllm_isolated_venv is False
    assert "litellm" in litellm_job.extras
    assert "vllm" not in litellm_job.extras
    assert "clients" not in litellm_job.extras
    litellm_events = _replay_run_external_branch(litellm_job.command, tmp_path / "mixed-litellm-1")
    assert litellm_events["started_local_server"] is False
    assert litellm_events["created_provider_args"] == (
        "litellm",
        "gpt-4o",
        "https://remote.invalid/v1",
    )


def test_beaker_launch_all_registered_model_presets_local_and_remote(tmp_path: Any) -> None:
    """Cover top-level ``beaker launch`` across all 23 registered presets (local and remote)."""
    provider_param = next(p for p in run_external.params if p.name == "provider")
    assert isinstance(provider_param.type, click.Choice)
    valid_choices = set(provider_param.type.choices)

    presets = get_model_presets()
    assert len(presets) == 23

    remote_url = "https://remote.invalid/v1"
    for preset_name, preset_cfg in presets.items():
        preset_kind = str(preset_cfg.kind)

        if preset_kind == "litellm":
            local_jobs = _launch_external_dry_run(["-m", preset_name])
            assert len(local_jobs) == 1
            local_job = local_jobs[0]
            assert _provider_flag_value(local_job.command) == "litellm"
            assert _parse_run_external_command(local_job.command)["provider"] == "litellm"
            assert local_job.vllm_isolated_venv is False
            assert "litellm" in local_job.extras
            assert "vllm" not in local_job.extras
            assert "clients" not in local_job.extras

            remote_jobs = _launch_external_dry_run(
                ["-m", preset_name, "-K", f"base_url={remote_url}"]
            )
            assert len(remote_jobs) == 1
            remote_job = remote_jobs[0]
            assert _provider_flag_value(remote_job.command) == "litellm"
            assert _parse_run_external_command(remote_job.command)["provider"] == "litellm"
            assert remote_job.vllm_isolated_venv is False
            assert "litellm" in remote_job.extras
            assert "vllm" not in remote_job.extras
            assert "clients" not in remote_job.extras
            remote_events = _replay_run_external_branch(
                remote_job.command, tmp_path / f"remote-litellm-{preset_name}"
            )
            assert remote_events["started_local_server"] is False
            assert remote_events["created_provider_args"] == (
                "litellm",
                preset_cfg.model,
                remote_url,
            )
        elif preset_kind in ("vllm", "vllm_server"):
            local_jobs = _launch_external_dry_run(["-m", preset_name])
            assert len(local_jobs) == 1
            local_job = local_jobs[0]
            local_flag = _provider_flag_value(local_job.command)
            assert local_flag in valid_choices
            assert _parse_run_external_command(local_job.command)["provider"] == local_flag
            assert local_job.vllm_isolated_venv is True
            assert "vllm" in local_job.extras
            assert "clients" in local_job.extras
            assert "litellm" not in local_job.extras

            remote_jobs = _launch_external_dry_run(
                ["-m", preset_name, "-K", f"base_url={remote_url}"]
            )
            assert len(remote_jobs) == 1
            remote_job = remote_jobs[0]
            assert _provider_flag_value(remote_job.command) == "vllm_server"
            assert _parse_run_external_command(remote_job.command)["provider"] == "vllm_server"
            assert remote_job.vllm_isolated_venv is False
            assert "clients" in remote_job.extras
            assert "vllm" not in remote_job.extras
            assert "litellm" not in remote_job.extras
            install_cmd = _render_install_cmd(remote_job)
            assert "clients" in install_cmd
            assert "/opt/vllm-venv" not in install_cmd
            assert "vllm" not in install_cmd

            provider, fake_llm = _replay_real_vllm_server_provider(
                remote_job.command, tmp_path / f"remote-vllm-{preset_name}"
            )
            assert isinstance(provider, VLLMServerProvider)
            assert provider._server is None
            assert provider.base_url == remote_url
            assert provider.model_name == preset_cfg.model
            assert fake_llm.call_count == 0
        else:
            # Non-CLI presets (mock, hf) fail fast until explicitly overridden with -K kind=...
            local_res, local_captured = _invoke_launch_external_dry_run(["-m", preset_name])
            assert local_res.exit_code != 0
            assert isinstance(local_res.exception, ValueError)
            assert "Unsupported provider_kind" in str(local_res.exception)
            assert local_captured == []

            remote_res, remote_captured = _invoke_launch_external_dry_run(
                ["-m", preset_name, "-K", f"base_url={remote_url}"]
            )
            assert remote_res.exit_code != 0
            assert isinstance(remote_res.exception, ValueError)
            assert "Unsupported provider_kind" in str(remote_res.exception)
            assert remote_captured == []

            override_local_jobs = _launch_external_dry_run(
                ["-m", preset_name, "-K", "kind=vllm_server"]
            )
            assert len(override_local_jobs) == 1
            assert _provider_flag_value(override_local_jobs[0].command) == "vllm_server"
            assert override_local_jobs[0].vllm_isolated_venv is True
            assert "vllm" in override_local_jobs[0].extras
            assert "clients" in override_local_jobs[0].extras

            override_remote_jobs = _launch_external_dry_run(
                ["-m", preset_name, "-K", "kind=vllm_server", "-K", f"base_url={remote_url}"]
            )
            assert len(override_remote_jobs) == 1
            override_remote_job = override_remote_jobs[0]
            assert _provider_flag_value(override_remote_job.command) == "vllm_server"
            assert override_remote_job.vllm_isolated_venv is False
            assert "clients" in override_remote_job.extras
            assert "vllm" not in override_remote_job.extras
            provider, fake_llm = _replay_real_vllm_server_provider(
                override_remote_job.command, tmp_path / f"remote-override-{preset_name}"
            )
            assert isinstance(provider, VLLMServerProvider)
            assert provider._server is None
            assert provider.base_url == remote_url
            assert provider.model_name == preset_cfg.model
            assert fake_llm.call_count == 0


def test_base_url_auto_is_rejected_and_can_be_overridden(tmp_path: Any) -> None:
    """``base_url='auto'`` is stripped by ``create_provider()`` and must fail fast."""
    with pytest.raises(ValueError, match="auto"):
        _assemble(model="qwen3-coder-30b", base_url="auto")

    for model in ("llama3.1-8b", "qwen3-coder-30b", "gpt-4o"):
        res, captured = _invoke_launch_external_dry_run(["-m", model, "-K", "base_url=auto"])
        assert res.exit_code != 0
        assert isinstance(res.exception, ValueError)
        assert "auto" in str(res.exception)
        assert captured == []

    # Later -K base_url overrides an earlier auto value cleanly.
    remote_jobs = _launch_external_dry_run(
        ["-m", "llama3.1-8b", "-K", "base_url=auto", "-K", "base_url=https://remote.invalid/v1"]
    )
    assert len(remote_jobs) == 1
    assert _provider_flag_value(remote_jobs[0].command) == "vllm_server"
    assert remote_jobs[0].vllm_isolated_venv is False
    assert "clients" in remote_jobs[0].extras
    assert "vllm" not in remote_jobs[0].extras

    local_jobs = _launch_external_dry_run(
        ["-m", "llama3.1-8b", "-K", "base_url=auto", "-K", "base_url="]
    )
    assert len(local_jobs) == 1
    assert local_jobs[0].vllm_isolated_venv is True
    assert "vllm" in local_jobs[0].extras
    assert "clients" in local_jobs[0].extras
    events = _replay_run_external_branch(local_jobs[0].command, tmp_path / "auto-cleared")
    assert events["started_local_server"] is True


def test_explicit_vllm_preset_overridden_with_kwarg_vllm_server_and_remote_url(
    tmp_path: Any,
) -> None:
    jobs = _launch_external_dry_run(
        [
            "-m",
            "llama3.1-8b",
            "-K",
            "kind=vllm_server",
            "-K",
            "base_url=https://remote.invalid/v1",
        ]
    )
    assert len(jobs) == 1
    job = jobs[0]

    assert _provider_flag_value(job.command) == "vllm_server"
    assert job.vllm_isolated_venv is False
    assert "clients" in job.extras
    assert "vllm" not in job.extras

    events = _replay_run_external_branch(job.command, tmp_path)
    assert events["started_local_server"] is False
    assert events["created_provider_args"] == (
        "vllm_server",
        "meta-llama/Meta-Llama-3.1-8B",
        "https://remote.invalid/v1",
    )


def test_all_registered_model_presets_pass_run_external_click_parsing() -> None:
    provider_param = next(p for p in run_external.params if p.name == "provider")
    assert isinstance(provider_param.type, click.Choice)
    valid_choices = set(provider_param.type.choices)

    presets = get_model_presets()
    assert {
        "gpt-4o",
        "llama3.1-8b",
        "qwen3-coder-30b",
        "mock",
        "molmo2-4b",
        "molmo2-8b",
        "molmo2-o-7b",
    } <= set(presets)

    for preset_name, preset_cfg in presets.items():
        # Local invocation (no base_url)
        local_job = _assemble(model=preset_name, provider_kind=None)
        local_flag = _provider_flag_value(local_job.command)
        if local_flag is not None:
            assert local_flag in valid_choices
        parsed_local = _parse_run_external_command(local_job.command)

        if str(preset_cfg.kind) == "litellm":
            assert local_flag == "litellm"
            assert parsed_local["provider"] == "litellm"
            assert local_job.vllm_isolated_venv is False
            assert "litellm" in local_job.extras
            assert "vllm" not in local_job.extras
        else:
            assert local_flag is None
            assert parsed_local["provider"] == "vllm_server"
            assert local_job.vllm_isolated_venv is True
            assert "vllm" in local_job.extras
            assert "clients" in local_job.extras

        # Remote invocation (with base_url)
        remote_job = _assemble(
            model=preset_name,
            provider_kind=None,
            base_url="https://remote.invalid/v1",
            num_gpus=0,
        )
        remote_flag = _provider_flag_value(remote_job.command)
        if remote_flag is not None:
            assert remote_flag in valid_choices
        parsed_remote = _parse_run_external_command(remote_job.command)
        assert parsed_remote["base_url"] == "https://remote.invalid/v1"
        assert remote_job.vllm_isolated_venv is False
        assert "vllm" not in remote_job.extras
        if str(preset_cfg.kind) == "litellm":
            assert parsed_remote["provider"] == "litellm"
            assert "litellm" in remote_job.extras
        else:
            assert parsed_remote["provider"] == "vllm_server"
            assert "clients" in remote_job.extras


@pytest.mark.parametrize(
    ("model", "provider_kind"),
    [
        ("mock", "mock"),
        ("molmo2-4b", "hf"),
        ("molmo2-8b", "hf"),
        ("molmo2-o-7b", "hf"),
        ("custom/model", "openai"),
    ],
)
def test_explicit_unsupported_provider_kind_fails_fast(model: str, provider_kind: str) -> None:
    with pytest.raises(ValueError, match="Unsupported provider_kind"):
        _assemble(model=model, provider_kind=provider_kind)


def test_unsupported_preset_can_be_overridden_via_kwarg_kind(tmp_path: Any) -> None:
    jobs = _launch_external_dry_run(["-m", "molmo2-4b", "-K", "kind=vllm_server"])
    assert len(jobs) == 1
    job = jobs[0]

    assert _provider_flag_value(job.command) == "vllm_server"
    assert _parse_run_external_command(job.command)["provider"] == "vllm_server"
    assert job.vllm_isolated_venv is True
    assert "vllm" in job.extras
    assert "clients" in job.extras

    events = _replay_run_external_branch(job.command, tmp_path)
    assert events["started_local_server"] is True
    assert str(events["provider_config"].kind) == "vllm_server"
