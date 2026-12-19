"""Run-wide shutdown request, set when SIGTERM arrives (for example, Beaker preemption).

The CLI's SIGTERM handler sets the request before raising :class:`Terminated`, so code
that is still running while the run unwinds (scoring tasks, progress records) can see
that its results arrived during shutdown and must not be kept as final.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import sys
import threading
import time

_requested = threading.Event()

# How long a failed process may take to exit. Exiting joins every non-daemon thread and
# child process; one that never ends (a provider worker or engine stuck in startup) would
# otherwise keep the process, and the Beaker job holding its GPUs, alive forever.
EXIT_GRACE_SECONDS = 120.0
# How long the report of what blocked the exit may take before the exit is forced anyway
# (writing to a full stdout or stderr pipe blocks).
EXIT_REPORT_SECONDS = 10.0


class Terminated(BaseException):
    """SIGTERM arrived while a run was in progress (for example, Beaker preemption)."""


def request_shutdown() -> None:
    _requested.set()


def clear_shutdown() -> None:
    _requested.clear()


def shutdown_requested() -> bool:
    return _requested.is_set()


def exit_blockers() -> tuple[list[str], list[multiprocessing.process.BaseProcess]]:
    """Threads and child processes that Python waits for before the process can exit."""
    current = threading.current_thread()
    blockers = [
        f"thread {t.name!r}"
        for t in threading.enumerate()
        if not t.daemon and t is not current and t is not threading.main_thread()
    ]
    try:
        children = multiprocessing.active_children()
    except Exception:  # noqa: BLE001 - the exit must not depend on finding them
        children = []
    blockers += [f"process {p.name!r} (pid {p.pid})" for p in children]
    return blockers, children


def force_exit_after(code: int, grace: float | None = None) -> None:
    """Make sure the process exits with `code`, even if a thread or child blocks the exit.

    Call it only where the process ends, with the code it is exiting with (the console
    script, olmo_eval.cli.entrypoint), so a caller that runs a command in-process never
    arms it. After `grace` seconds (EXIT_GRACE_SECONDS by default) a daemon thread kills
    the child processes left (they would otherwise keep running, holding their GPUs),
    reports what the exit was waiting for, and ends the process with os._exit(code). The
    report can block on a full pipe, so a second thread ends the process
    EXIT_REPORT_SECONDS later regardless. A process that exits in time never gets there.
    """
    grace = EXIT_GRACE_SECONDS if grace is None else grace

    def hard_exit() -> None:
        time.sleep(grace + EXIT_REPORT_SECONDS)
        os._exit(code)

    def watchdog() -> None:
        time.sleep(grace)
        try:
            blockers, children = exit_blockers()
            for child in children:
                with contextlib.suppress(Exception):  # already gone; keep going
                    child.kill()
            # Everything below may block on a full pipe; hard_exit ends the process anyway.
            sys.stdout.flush()
            message = (
                f"Process still alive {grace:.0f}s after exit {code}; forcing it. "
                f"Waiting on: {', '.join(blockers) or 'nothing found'}\n"
            )
            os.write(sys.stderr.fileno(), message.encode())
        finally:
            os._exit(code)

    threading.Thread(target=hard_exit, name="exit-deadline", daemon=True).start()
    threading.Thread(target=watchdog, name="exit-watchdog", daemon=True).start()
