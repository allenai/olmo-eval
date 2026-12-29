"""Machine-readable exports from `beaker group info`."""

import csv
import json
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from beaker import BeakerWorkloadStatus
from click.testing import CliRunner

from olmo_eval.cli import main


@pytest.fixture
def beaker():
    with patch("beaker.Beaker.from_env") as connect:
        client = connect.return_value
        client.group.get.return_value.id = "group-1"
        client.group.list_task_metrics.return_value = [SimpleNamespace(experiment_id="exp-1")]
        client.workload.get.return_value = SimpleNamespace(
            status=BeakerWorkloadStatus.succeeded,
            experiment=SimpleNamespace(id="exp-1", name="run"),
        )
        client.experiment.url.return_value = "https://beaker.org/ex/exp-1"
        yield client


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_group_info_wait_keeps_progress_out_of_exports(beaker, fmt):
    running = SimpleNamespace(status=BeakerWorkloadStatus.running)
    beaker.workload.get.side_effect = chain([running], repeat(beaker.workload.get.return_value))
    beaker.group.export_metrics.return_value = "experiment_id,score\nexp-1,0.75"

    result = CliRunner().invoke(
        main, ["beaker", "group", "info", "example", "--wait", "--poll-interval", "0", "-f", fmt]
    )

    assert result.exit_code == 0, result.output
    if fmt == "csv":
        assert list(csv.DictReader(result.stdout.splitlines())) == [
            {"experiment_id": "exp-1", "score": "0.75"}
        ]
    else:
        assert json.loads(result.stdout)["experiments"][0]["id"] == "exp-1"
    assert "1 running" in result.stderr
    assert "All experiments completed" in result.stderr


def test_group_info_csv_fallback_keeps_warning_out_of_export(beaker):
    beaker.group.export_metrics.side_effect = RuntimeError("export unavailable")

    result = CliRunner().invoke(main, ["beaker", "group", "info", "example", "--format", "csv"])

    assert result.exit_code == 0, result.output
    assert list(csv.DictReader(result.stdout.splitlines())) == [
        {"experiment_id": "exp-1", "name": "run", "status": "succeeded"}
    ]
    assert "export unavailable" in result.stderr


def test_group_info_table_keeps_wait_progress_with_summary(beaker):
    result = CliRunner().invoke(main, ["beaker", "group", "info", "example", "--wait"])

    assert result.exit_code == 0, result.output
    assert "All experiments completed" in result.stdout
    assert "Status Summary" in result.stdout
