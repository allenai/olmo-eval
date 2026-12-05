"""Each run scans for vLLM's port from a random block; each worker from its own offset."""

from __future__ import annotations

import os
import random
from collections.abc import Iterator
from unittest import mock

import pytest

from olmo_eval.runners.asynq.workers import (
    VLLM_PORT_BASE_ENV,
    VLLM_PORT_HIGH,
    VLLM_PORT_LOW,
    VLLM_PORTS_PER_GPU,
    VLLM_PORTS_PER_RUN,
    choose_vllm_port_base,
    set_vllm_port,
)


@pytest.fixture(autouse=True)
def _clean_env() -> Iterator[None]:
    """Start without either variable, and put the environment and `random` back afterwards.

    The code under test writes os.environ directly, which monkeypatch does not track.
    """
    state = random.getstate()
    with mock.patch.dict(os.environ):
        os.environ.pop("VLLM_PORT", None)
        os.environ.pop(VLLM_PORT_BASE_ENV, None)
        yield
    random.setstate(state)


def test_the_workers_of_a_run_get_their_own_ports() -> None:
    base = choose_vllm_port_base()
    ports = []
    for gpus in ([0, 1], [2, 3], [4, 5], [6, 7]):
        os.environ.pop("VLLM_PORT", None)
        set_vllm_port(gpus, "vllm")
        ports.append(int(os.environ["VLLM_PORT"]))

    span = VLLM_PORT_HIGH - VLLM_PORT_LOW
    expected = [
        VLLM_PORT_LOW + (base - VLLM_PORT_LOW + VLLM_PORTS_PER_GPU * g) % span for g in (0, 2, 4, 6)
    ]
    assert ports == expected
    # below Linux's ephemeral range
    assert all(VLLM_PORT_LOW <= p < VLLM_PORT_HIGH <= 32768 for p in ports)


def test_a_run_draws_its_block_once_whatever_the_seed() -> None:
    random.seed(42)  # tasks seed `random`; the block must not follow it
    base = choose_vllm_port_base()
    assert choose_vllm_port_base() == base
    assert (base - VLLM_PORT_LOW) % VLLM_PORTS_PER_RUN == 0
    assert VLLM_PORT_LOW <= base <= VLLM_PORT_HIGH - VLLM_PORTS_PER_RUN

    bases = set()
    for _ in range(50):
        os.environ.pop(VLLM_PORT_BASE_ENV)
        random.seed(42)
        bases.add(choose_vllm_port_base())
    assert len(bases) > 1


def test_other_providers_a_set_vllm_port_and_cpu_workers_are_left_alone() -> None:
    for kind in ("vllm_server", "sglang", "openai"):
        set_vllm_port([0], kind)
        assert "VLLM_PORT" not in os.environ

    set_vllm_port([], "vllm")
    assert "VLLM_PORT" not in os.environ

    os.environ["VLLM_PORT"] = "41000"
    set_vllm_port([3], "vllm")
    assert os.environ["VLLM_PORT"] == "41000"
