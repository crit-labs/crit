"""Copies that go on beside an engine's rounds and land later: the streams of their own that outlive a step.

The step program (crit_plugins.program's `ctx.beside`) runs a step's own independent work beside the rest and joins it
in the same step. Some work is of no one step: a cache brings in what a round missed while the round goes on, and the
next round reads it; a prompt's next layer is staged while the current one computes; a counter is read while the engine
runs. A plugin opens one Beside for each such line of work and never a stream itself:

    copies = Beside(device)
    with copies.fork():             # on its stream, after everything queued so far on the current stream
        cache.fill(...)
    copies.join()                   # the current stream waits for what was forked since the last join
    with copies.on():               # on its stream, in its own order, waiting for nothing else
        staged = copies.event()     # an event of this stream; current.wait_event(staged) lands what came before it

A fork and its join may lie in one captured round (edges of the graph) or in two rounds that run one after the other: a
round that ends with a fork open is joined by the caller before the stream's next work reads what it wrote. A device
without streams runs the same work in line, in the same order: fork() and on() enter nothing and join() does nothing.

Reading reads values off the device without making the engine wait: counters for telemetry.
"""
import contextlib


class Beside:
    """One line of work beside the rounds of a device: `stream` its stream (None where the device has none)."""

    def __init__(self, device):
        import torch
        self._cuda = torch.cuda
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.open = False        # a fork the current stream has not joined

    def on(self):
        """The body's work queued on this stream, after its own earlier work alone."""
        return contextlib.nullcontext() if self.stream is None else self._cuda.stream(self.stream)

    @contextlib.contextmanager
    def fork(self):
        """The body's work queued on this stream after everything queued so far on the current one; join() lands it."""
        if self.stream is None:
            yield
            return
        self.stream.wait_stream(self._cuda.current_stream(self.device))
        self.open = True
        with self._cuda.stream(self.stream):
            yield

    def join(self):
        """What was forked lands before anything later on the current stream."""
        if self.open:
            self._cuda.current_stream(self.device).wait_stream(self.stream)
            self.open = False

    def event(self):
        """An event after this stream's work so far, or None where the device has no streams."""
        return None if self.stream is None else self.stream.record_event()


class Reading:
    """`count` int64 values of the device, read without waiting for it: take(gather) gives the last values that landed
    and starts the next copy, on a stream of its own into pinned memory; the first call waits for its own copy alone.
    gather() -> the values' int64 tensor [count]. In relaxed capture mode, so a capture on another thread goes on;
    inside a capture on this thread, the last values (None before the first)."""

    def __init__(self, device, count):
        import torch
        self.torch, self.beside, self.count = torch, Beside(device), int(count)
        self.values = self._host = self._landed = None

    def take(self, gather):
        if self.beside.stream is None:
            return gather().tolist()
        if self.torch.cuda.is_current_stream_capturing():
            return self.values
        from .host.mapped import relaxed_capture
        with relaxed_capture():
            if self._host is None:
                self._host = self.torch.zeros(self.count, dtype=self.torch.int64, pin_memory=True)
            if self._landed is not None and (self.values is None or self._landed.query()):
                self._read()
            if self._landed is None:
                with self.beside.on():
                    self._host.copy_(gather(), non_blocking=True)
                    self._landed = self.beside.event()
            if self.values is None:
                self._read()
        return self.values

    def now(self, gather):
        """The values after everything queued so far on the current stream."""
        if self.beside.stream is not None:
            self.torch.cuda.current_stream(self.beside.device).synchronize()
        return gather().tolist()

    def _read(self):
        self._landed.synchronize()
        self.values, self._landed = self._host.tolist(), None
