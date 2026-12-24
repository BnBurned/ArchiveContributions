"""One long-lived thread per memory that runs the question's embedding while the calling thread
does the store work that does not need the vector (switch `parallel_recall`).

The thread never touches the store: the caller holds its lock. It keeps no reference to a job
once the job is done, so no question stays behind.
"""

from __future__ import annotations

import os
import queue
import threading
import weakref
from collections.abc import Callable


def releases_gil(embedder) -> bool:
    """Whether `embedder` may run beside the caller: the built-in Gemma on ONNX Runtime. Custom
    embedders may not be thread-safe, and pure Python ones would gain nothing."""
    from archive.embed.gemma import GemmaEmbedder

    return type(embedder) is GemmaEmbedder and embedder.device in ("cpu", "cuda")


class Job:
    def __init__(self, fn: Callable, args: tuple) -> None:
        self.call: tuple | None = (fn, args)
        self.value = None
        self.error: BaseException | None = None
        self.started, self.done = threading.Lock(), threading.Lock()
        self.started.acquire()
        self.done.acquire()

    def wait(self) -> None:
        with self.done:
            pass

    def result(self):
        self.wait()
        error, value, self.error, self.value = self.error, self.value, None, None
        if error is not None:
            raise error
        return value


def _serve(jobs: queue.SimpleQueue) -> None:
    while (job := jobs.get()) is not None:
        fn, args = job.call
        job.call = None
        job.started.release()
        try:
            job.value = fn(*args)
        except BaseException as exc:  # raised again in the caller
            job.error = exc
        job.done.release()
        del job, fn, args


class Helper:
    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._jobs: queue.SimpleQueue | None = None
        self._end: weakref.finalize | None = None
        self._pid = 0

    def submit(self, fn: Callable, *args) -> Job | None:
        """Start `fn(*args)` on the thread and return once it runs (it then holds the GIL until
        its first release of it, so the caller's work does not delay its start). None: no
        thread can be started."""
        if self._thread is None or self._pid != os.getpid() or not self._thread.is_alive():
            jobs: queue.SimpleQueue = queue.SimpleQueue()
            thread = threading.Thread(target=_serve, args=(jobs,), name="archive-embed", daemon=True)
            try:
                thread.start()
            except RuntimeError:  # the interpreter is going down
                return None
            self._thread, self._jobs, self._pid = thread, jobs, os.getpid()
            self._end = weakref.finalize(self, jobs.put, None)  # a memory dropped without close
        job = Job(fn, args)
        self._jobs.put(job)
        job.started.acquire()
        return job

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is not None and self._pid == os.getpid():
            self._end()
            thread.join(10)
