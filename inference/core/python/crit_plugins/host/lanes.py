"""The host's lanes: every thread of an engine that is no worker of the pool and not the service (Host.background,
Host.readers).

    lane = host.background("my-plugin", "pack")           # one thread that computes beside the engine
    future = lane.submit(pack, layer)                     # a concurrent.futures.Future: result() raises what failed
    lane.serve(loop)                                      # a loop for the lane's life
    future = lane.once(read)                              # the lane's one task: its thread ends with it
    lane.close()                                          # queued work ends first (cancel=True drops it)

    with host.readers("my-plugin", "rows", 8) as lane:    # threads that wait in the kernel, for reads a step waits for
        rows = list(lane.map(read, wanted))

Work on a background lane yields: the moment a batch of the pool or a handoff's job needs the cores, the lane's threads
are moved to the helpers' own CPUs (plan()["helpers"], where no worker runs) and back once none came for 50 ms
(threads.h). A readers lane computes nothing, so its threads stay where they are. Threads start as work arrives, up to
the lane's count, run a task under the engine policy its caller had, and end with the lane (or with the process: they
are daemons, so what must be on the disk is waited for by its owner).
"""
from concurrent.futures import Executor, Future
import queue
import sys
import threading
import weakref

BACKGROUND, READS = 0, 1   # threads.h's Role


class Lane(Executor):
    """Up to `threads` threads of the host for one owner's work: an Executor (submit, map, shutdown, `with`)."""

    def __init__(self, host, label, threads=1, role=BACKGROUND):
        if threads < 1:
            raise ValueError("a lane has 1 thread or more")
        self.label, self.threads, self.role = label, int(threads), role
        self._host, self._lock = host, threading.Lock()
        self._work, self._alive, self._idle = queue.SimpleQueue(), [], threading.Semaphore(0)
        self._closed = False
        weakref.finalize(self, self._work.put, None)   # a lane let go of ends its threads

    def submit(self, fn, /, *args, **kwargs):
        from ..policy import carried
        with self._lock:
            if self._closed:
                raise RuntimeError(f"{self.label}: the lane is closed")
            future = Future()
            self._work.put((future, carried(fn), args, kwargs))
            if not self._idle.acquire(blocking=False) and len(self._alive) < self.threads:
                name = self.label if self.threads == 1 else f"{self.label}-{len(self._alive)}"
                thread = threading.Thread(target=_run, args=(self._host, self._work, self._idle, self.role), name=name,
                                          daemon=True)
                self._alive.append(thread)
                thread.start()
        return future

    def serve(self, loop, /, *args):
        """Runs `loop` for as long as it lasts, the lane listed meanwhile whether its owner holds it or not; what it
        raises is reported as an uncaught exception of a thread is. Its Future says when it ended."""
        def run(_=self):
            try:
                loop(*args)
            except BaseException:
                threading.excepthook(threading.ExceptHookArgs((*sys.exc_info(), threading.current_thread())))
                raise
        return self.submit(run)

    def once(self, fn, /, *args, **kwargs):
        """submit() of the lane's last task: its thread ends with it. The lane is listed until then."""
        def run(_=self):
            return fn(*args, **kwargs)
        future = self.submit(run)
        self.shutdown(wait=False)
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        """No more work: what is queued runs first, or is cancelled (cancel_futures)."""
        with self._lock:
            if not self._closed:
                self._closed = True
                if cancel_futures:
                    while True:
                        try:
                            item = self._work.get_nowait()
                        except queue.Empty:
                            break
                        if item is not None:
                            item[0].cancel()
                self._work.put(None)
        if wait:
            for thread in self._alive:
                if thread is not threading.current_thread():
                    thread.join()

    def close(self, cancel=False):
        self.shutdown(cancel_futures=cancel)

    def stats(self):
        with self._lock:
            return {"threads": sum(thread.is_alive() for thread in self._alive), "of": self.threads,
                    "kind": "readers" if self.role == READS else "background"}


def _run(host, work, idle, role):
    """A lane's thread: holds its queue and never the lane, so a lane its owner let go of can end."""
    host._enter(role)
    try:
        while True:
            try:
                item = work.get_nowait()
            except queue.Empty:
                idle.release()
                item = work.get()
            if item is None:
                work.put(None)   # for the lane's other threads
                return
            future, fn, args, kwargs = item
            del item
            if future.set_running_or_notify_cancel():
                try:
                    found = fn(*args, **kwargs)
                except BaseException as error:  # noqa: BLE001 - the Future raises it where it is waited for
                    future.set_exception(error)
                else:
                    future.set_result(found)
                    del found
            del future, fn, args, kwargs
    finally:
        host._leave()
