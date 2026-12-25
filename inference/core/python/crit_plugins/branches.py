"""Branches: a decode layer's independent work on a second stream, beside the work it does not depend on.

A decode step's kernels are small and run one after another on one stream, so each waits for the one before to
drain even where it does not read its result: a mixture of experts' shared expert reads only the layer's input, yet
runs after the router, the routing and the routed experts. A branch runs such work on a second stream inside the
same step (and the same captured round: the fork and join are graph edges), so its kernels fill the device beside
the main stream's. Each kernel computes what it computes on one stream, from the same inputs: a branch is no numerics
choice and no exactness level, the engine is the same engine with its kernels overlapped.

The stream order was also what kept the calls' shared buffers safe: two calls that use one scratch buffer in turn
on one stream would race on two. So work on a branch runs in lane 1 (lane() says which lane the current call runs
in; the main stream's is lane 0), and every buffer that calls share in stream order is one per lane:

- Core's scratch (crit_plugins.memory's Scratch, an engine's context.scratch) takes a lane's buffers from that
  lane's own range.
- A plugin that keeps buffers its calls share (counters a call leaves zero, a workspace) keeps one set per lane and
  provides the fact `<slot>:lanes` (projections:lanes, norms:lanes): its calls are safe on either lane. A plugin
  without such buffers provides the fact too.

The step program (crit_plugins.program's beside) opens a branch only where the projections and norms plugins provide
`<slot>:lanes`, and on CUDA devices; elsewhere the same work runs in line, in the same order.
"""

_LANE = [0]
_STREAMS = {}   # device_key -> the branch lane's stream


def lane():
    """The lane the current call runs in: 0 on the main stream, 1 inside a branch (Branch)."""
    return _LANE[0]


def usable(parts, slots):
    """Whether a branch may run work that calls these slots: every one's plugin provides `<slot>:lanes`."""
    return all(f"{slot}:lanes" in parts.facts(slot) for slot in slots)


def side_stream(device):
    """The branch lane's stream of a device, one for the process."""
    import torch
    from .device import device_key
    key = device_key(device)
    if key not in _STREAMS:
        _STREAMS[key] = torch.cuda.Stream(device)
    return _STREAMS[key]


def join():
    """The current stream, which captures a graph, waits for every branch that records into it: a pass that raised inside
    a branch left it open, and an open branch ends the capture (crit_plugins.graphs)."""
    import torch
    for side in _STREAMS.values():
        with torch.cuda.stream(side):
            recording = torch.cuda.is_current_stream_capturing()
        if recording:
            torch.cuda.current_stream(side.device).wait_stream(side)


def _tensors(value):
    if hasattr(value, "record_stream"):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


class Branch:
    """fn(*args) on the device's branch stream in lane 1, forked from the current stream where it stands (every
    kernel queued so far, the inputs' writers among them, comes first); join() makes the current stream wait for it
    and returns fn's result. Inputs and outputs are marked used on both streams, so neither stream's allocator
    reuses them early. Captures: the fork and the join are edges of the captured graph.

    Only the model template of crit 0.29 to 0.33 forks with this and InLine, and the engines built with it keep a copy;
    the step program forks its own launches."""

    def __init__(self, torch, device, fn, *args):
        self.torch = torch
        main = torch.cuda.current_stream(device)
        self.stream = side = side_stream(device)
        if _LANE[0] != 0:
            raise RuntimeError("a branch inside a branch: lanes are 0 and 1")
        side.wait_stream(main)
        _LANE[0] = 1
        try:
            with torch.cuda.stream(side):
                self.result = fn(*args)
        finally:
            _LANE[0] = 0
        for t in _tensors(args):
            t.record_stream(side)
        self.main = main

    def join(self):
        self.main.wait_stream(self.stream)
        for t in _tensors(self.result):
            t.record_stream(self.main)
        return self.result


class InLine:
    """A branch's work run where it is asked for, on the current stream (no branch there): join() returns it."""

    def __init__(self, fn, *args):
        self.result = fn(*args)

    def join(self):
        return self.result
