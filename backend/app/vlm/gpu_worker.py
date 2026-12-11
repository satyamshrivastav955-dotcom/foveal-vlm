"""Single GPU executor with a priority queue.

All model calls (VLM description, RAG answers, summaries) go through one thread, so the 6 GB
GPU is never oversubscribed by concurrent forward passes. Lower number = higher priority:

  0  interactive chat / RAG answer   (user is waiting)
  1  story generation
  2  segment summaries
  3  streaming clip descriptions     (background, can lag; stale ones are dropped)
"""
from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable

log = logging.getLogger(__name__)


class GPUWorker:
    def __init__(self, name: str = "gpu"):
        self._q: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.busy_s = 0.0
        self.jobs = 0
        self.current: str | None = None
        self._thread.start()

    def submit(self, fn: Callable[..., Any], *args, priority: int = 3, label: str = "job",
               deadline: float | None = None, **kwargs) -> Future:
        fut: Future = Future()
        self._q.put((priority, next(self._seq), fn, args, kwargs, fut, label, deadline))
        return fut

    def call(self, fn: Callable[..., Any], *args, priority: int = 0, label: str = "call", timeout: float | None = None,
             **kwargs) -> Any:
        if threading.current_thread() is self._thread:  # re-entrant: already on the GPU thread
            return fn(*args, **kwargs)
        return self.submit(fn, *args, priority=priority, label=label, **kwargs).result(timeout=timeout)

    def pending(self, max_priority: int | None = None) -> int:
        with self._q.mutex:
            return sum(1 for item in self._q.queue if max_priority is None or item[0] <= max_priority)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                prio, _, fn, args, kwargs, fut, label, deadline = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if fut.cancelled():
                continue
            if deadline is not None and time.time() > deadline:
                fut.cancel()
                continue
            self.current = label
            t0 = time.perf_counter()
            try:
                fut.set_result(fn(*args, **kwargs))
            except Exception as e:  # noqa: BLE001
                log.exception("GPU job %s failed", label)
                fut.set_exception(e)
            finally:
                self.busy_s += time.perf_counter() - t0
                self.jobs += 1
                self.current = None

    def stop(self) -> None:
        self._stop.set()
