"""Resume an interrupted evaluation from the results its workers already produced.

Set ``OLMO_EVAL_RESUME_DIR`` to a directory on persistent storage that is unique to one job
(for example ``/weka/.../eval-resume/$BEAKER_EXPERIMENT_ID``). Every worker then appends each
successful result to its own file in that directory as soon as the result is produced. When the
job restarts (a preempted Beaker job restarts from the beginning), results already in the
directory are replayed instead of generated again, so a preemption loses at most the batches
that were in flight.

A result is matched to its queue item by model name, task spec, instance index and sampling
parameters. Instance order is deterministic (seeded shuffle), so the same item gets the same
key after a restart. Failed results are never stored, so they are retried.
"""

from __future__ import annotations

import os
import pickle
import socket
import threading
from typing import TYPE_CHECKING, Any

from olmo_eval.common.logging import get_logger

if TYPE_CHECKING:
    from olmo_eval.runners.asynq.types import QueueItem, ResultItem

logger = get_logger(__name__)

RESUME_DIR_ENV = "OLMO_EVAL_RESUME_DIR"

_lock = threading.Lock()
_cache: dict[str, tuple[list[Any], dict[str, Any] | None]] | None = None
_writer: Any = None


def resume_dir() -> str | None:
    """
    The resume directory, or ``None`` when resuming is off.

    :returns: The value of ``OLMO_EVAL_RESUME_DIR`` if set and non-empty.
    """
    return os.environ.get(RESUME_DIR_ENV) or None


def item_key(model_name: str, task_id: str, instance_idx: int, sampling_params: Any) -> str:
    """
    The key a stored result is matched by.

    :param model_name: The model the item is for.
    :param task_id: The task spec string.
    :param instance_idx: The index of the instance within its task.
    :param sampling_params: The item's sampling parameters (a frozen dataclass or ``None``).

    :returns: A string key, stable across restarts of the same job.
    """
    return f"{model_name}\x1f{task_id}\x1f{instance_idx}\x1f{sampling_params!r}"


def _load(directory: str) -> dict[str, tuple[list[Any], dict[str, Any] | None]]:
    cache: dict[str, tuple[list[Any], dict[str, Any] | None]] = {}
    if not os.path.isdir(directory):
        return cache
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".pkl"):
            continue
        with open(os.path.join(directory, name), "rb") as f:
            while True:
                try:
                    key, outputs, trace = pickle.load(f)
                except EOFError:
                    break
                except Exception:  # a record cut short by the interruption
                    logger.warning(f"Resume: ignoring a truncated record at the end of {name}")
                    break
                cache[key] = (outputs, trace)
    return cache


def cached_results() -> dict[str, tuple[list[Any], dict[str, Any] | None]]:
    """
    The results stored by earlier runs of this job, loaded once per process.

    :returns: A map from :func:`item_key` to ``(outputs, request_trace)``; empty when resuming
        is off.
    """
    global _cache
    with _lock:
        if _cache is None:
            directory = resume_dir()
            _cache = _load(directory) if directory else {}
            if _cache:
                logger.info(f"Resume: {len(_cache)} stored result(s) found in {directory}")
        return _cache


def record(item: QueueItem, result: ResultItem) -> None:
    """
    Store a successful result so a restarted job can skip its item.

    :param item: The queue item the result is for.
    :param result: The result; only results with outputs and no error are stored.
    """
    global _writer
    directory = resume_dir()
    if directory is None or result.error is not None or not result.outputs:
        return
    key = item_key(item.model_name, item.task_id, item.instance_idx, item.sampling_params)
    with _lock:
        if _writer is None:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"{socket.gethostname()}-{os.getpid()}.pkl")
            _writer = open(path, "ab")  # noqa: SIM115 (kept open for the process lifetime)
        pickle.dump((key, result.outputs, result.request_trace), _writer)
        _writer.flush()
        os.fsync(_writer.fileno())


class RecordingQueue:
    """
    Wraps a result queue so every result put on it is also stored for resuming.

    :param queue: The result queue to forward to.
    :param items: The queue items whose results will be put on it.
    """

    def __init__(self, queue: Any, items: list[QueueItem]) -> None:
        self._queue = queue
        self._items = {(i.model_name, i.task_id, i.instance_idx): i for i in items}

    def put(self, result: ResultItem, *args: Any, **kwargs: Any) -> None:
        """
        Store ``result`` (see :func:`record`) and put it on the wrapped queue.

        :param result: The result to forward.
        """
        item = self._items.get((result.model_name, result.task_id, result.instance_idx))
        if item is not None:
            try:
                record(item, result)
            except Exception as e:  # storage problems must not stop the evaluation
                logger.warning(f"Resume: could not store a result: {e}")
        self._queue.put(result, *args, **kwargs)


__all__ = [
    "RESUME_DIR_ENV",
    "RecordingQueue",
    "cached_results",
    "item_key",
    "record",
    "resume_dir",
]
