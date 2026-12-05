"""force_exit_after: a failed process exits with its code, even if a thread or child blocks it."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time

_STUCK_THREAD = """
import threading
from olmo_eval.common.shutdown import force_exit_after

threading.Thread(target=threading.Event().wait, name="stuck").start()
force_exit_after(3, grace={grace})
raise SystemExit(3)
"""

_STUCK_CHILD = """
import multiprocessing as mp
import time
from olmo_eval.common.shutdown import force_exit_after


def hang():
    time.sleep(3600)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    ctx.Process(target=hang, name="stuck-worker").start()
    force_exit_after(1, grace={grace})
    raise SystemExit(1)
"""

_FULL_STDERR = """
import os
import threading
import olmo_eval.common.shutdown as shutdown

shutdown.EXIT_REPORT_SECONDS = 1.0
# Fill the stderr pipe (nobody reads it), so the watchdog's report blocks.
os.set_blocking(2, False)
try:
    while True:
        os.write(2, b"x" * 4096)
except BlockingIOError:
    pass
os.set_blocking(2, True)
threading.Thread(target=threading.Event().wait, name="stuck").start()
shutdown.force_exit_after(5, grace=0.5)
raise SystemExit(5)
"""

_CLEAN = """
from olmo_eval.common.shutdown import force_exit_after

force_exit_after(2, grace=60)
raise SystemExit(2)
"""

# The console script arms the watchdog with the code the process actually exits with. An
# earlier exit that an in-process caller caught arms nothing, so it cannot decide the code.
_ENTRYPOINT = """
import threading
import olmo_eval.cli as cli
import olmo_eval.common.shutdown as shutdown

shutdown.EXIT_GRACE_SECONDS = 0.5
try:
    cli.main(["no-such-command"])  # click exits 2: a caught, in-process exit
except SystemExit as e:
    assert e.code == 2, e.code
assert not any(t.name.startswith("exit-") for t in threading.enumerate()), "armed in-process"


def failing_main():
    threading.Thread(target=threading.Event().wait, name="stuck").start()
    raise SystemExit(7)


cli.main = failing_main
cli.entrypoint()
"""

_ENTRYPOINT_OK = """
import threading
import olmo_eval.cli as cli

cli.main = lambda: None
cli.entrypoint()
assert not any(t.name.startswith("exit-") for t in threading.enumerate())
print("done")
"""


def _run(
    source: str, tmp_path, timeout: float = 60
) -> tuple[subprocess.CompletedProcess[str], float]:
    script = tmp_path / "script.py"
    script.write_text(textwrap.dedent(source))
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=timeout
    )
    return result, time.monotonic() - start


def test_a_stuck_thread_cannot_keep_the_process_alive(tmp_path) -> None:
    result, _ = _run(_STUCK_THREAD.format(grace=0.5), tmp_path)

    assert result.returncode == 3
    assert "forcing it" in result.stderr
    assert "thread 'stuck'" in result.stderr


def test_a_stuck_child_process_cannot_keep_the_process_alive(tmp_path) -> None:
    result, _ = _run(_STUCK_CHILD.format(grace=1.0), tmp_path)

    assert result.returncode == 1
    assert "process 'stuck-worker'" in result.stderr


def test_a_blocked_report_cannot_keep_the_process_alive(tmp_path) -> None:
    script = tmp_path / "script.py"
    script.write_text(textwrap.dedent(_FULL_STDERR))
    start = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, str(script)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        assert proc.wait(timeout=60) == 5  # stderr is never read while it runs
        # Grace 0.5 s + report 1.0 s: the deadline thread ended it, not the watchdog,
        # whose report blocked on the full pipe (its own exit would come at 0.5 s).
        assert time.monotonic() - start >= 1.5
    finally:
        proc.kill()
        proc.stderr.close()


def test_a_clean_exit_is_not_delayed_or_reported(tmp_path) -> None:
    result, elapsed = _run(_CLEAN, tmp_path)

    assert result.returncode == 2
    assert "forcing it" not in result.stderr
    assert elapsed < 30


def test_the_console_script_forces_the_code_it_exits_with(tmp_path) -> None:
    result, _ = _run(_ENTRYPOINT, tmp_path, timeout=180)

    assert result.returncode == 7, result.stderr[-2000:]
    assert "after exit 7; forcing it" in result.stderr
    assert "thread 'stuck'" in result.stderr


def test_the_console_script_leaves_a_successful_exit_alone(tmp_path) -> None:
    result, _ = _run(_ENTRYPOINT_OK, tmp_path, timeout=180)

    assert result.returncode == 0, result.stderr[-2000:]
    assert "done" in result.stdout
