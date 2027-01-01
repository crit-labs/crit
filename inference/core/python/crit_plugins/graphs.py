"""Captured CUDA graphs: how Core captures a pass. The round driver (crit_plugins.rounds), the prompt graphs
(crit_plugins.prompt_graphs) and a model's own captures (crit_plugins.captures) each hold a Capturing.

A capture runs the pass's Python with every launch recorded and none made; a kernel may be compiled, loaded and launched
for the first time in it. An engine's graphs share one memory, and since no two of them run at once, each one's
temporaries lie where the others' do. A tensor that a call makes inside a capture and keeps for its later calls lies
there too, and the replays of the graphs captured before it write over it. So a plugin makes what it keeps in a
crit_plugins.memory.lasting() block, and says that it does with the fact captures:<slot>.

Where the model plugin and every plugin a driver's passes call provide that fact, each pass is captured at once, in one
run of its Python: the graphs' memory then holds nothing of the pass but its output, which is checked. A pass that raises
inside its capture (one of its calls needs a value first, a measured choice say) runs eagerly and is captured again. A
driver captures its largest pass first: the others fit the buffers it left.

An eager run before a capture makes the launches the capture will (crit_plugins.program's rehearsing()): a buffer that
only a joined call or the second stream takes is there when the capture runs, which can take no memory from the device's
givers.

An engine keeps copies of its plugins, and those of an earlier crit do not provide the fact. Its passes are captured the
way they were written for, so that what their calls keep is made outside the graphs: each one runs eagerly before its
capture, twice before a driver's first, and the round driver takes its smallest round first.

Each graph replays once as soon as it is captured, which uploads it to the device: no request waits for that.
"""
from contextlib import contextmanager, nullcontext
import gc
import os
import threading
import time
from typing import NamedTuple
import warnings

from .branches import join, side_stream
from .device import device_key
from .extensions import core_extension
from .manifest import PluginError
from .memory import of as memory_of, where
from .read_ahead import Reads

GRAPH_COPIES = "CRIT_GRAPH_COPIES"   # "0": a captured graph keeps its copies and fills as they are (an ablation's switch)
FULL_COLLECTION_S = 30.0   # collect_before_capture: a full collection at most this often
_FULL_COLLECTED = [None]
_CAPTURE_STREAMS = {}   # device_key -> the one stream every driver of the process captures on
_THREAD = threading.local()   # .products: the devices (device_key) this thread ran a matrix product on


class Captured(NamedTuple):
    """A captured pass: its graph (replay() runs it), what the pass returned (tensors of the graph's own, written again
    by each replay), the slots it called by Core's loader's count ([] without one) and the device memory it took."""
    graph: object
    output: object
    slots: list
    bytes: int


def captured_at_once(parts, slots):
    """Whether passes that call the plugins of `slots` are captured without an eager run of each first: the model plugin
    and every one of them provides captures:<slot> (the module's docstring)."""
    return parts is not None and all(f"captures:{slot}" in parts.facts(slot) for slot in (*slots, "model"))


class Capturing:
    """A driver's captures (the module's docstring). name: what they are called among the device's memory pools and in
    the placement plugin's plans (the entry "<name>:captures"). parts: the model factory's, for the engine's graph
    memory, Core's loader's count of slot calls, the placement plugin and the facts of `slots`, those the passes call
    (captured_at_once). share_pool: every graph in one memory pool (None: the engine's, where it has one); else one a
    label. refused: the error for captures the placement plugin puts off the device. backend: CudaCapture, or
    EagerCapture to test without CUDA."""

    def __init__(self, device, name, parts=None, slots=(), share_pool=None, refused=PluginError, backend=None):
        self.device, self.name, self.refused = device, name, refused
        self.backend = backend if backend is not None else CudaCapture()
        get = getattr(parts, "get", None)
        self.placement = get("placement") if callable(get) else None
        self.observer = getattr(parts, "observer", None)
        self.engine_pool = getattr(getattr(parts, "context", None), "graphs", None)
        self.share_pool = self.engine_pool is not None if share_pool is None else bool(share_pool)
        self.pools = {}        # label -> its memory pool
        self.raised = {}       # label -> what its pass raised inside its capture, which made it run eagerly first
        self.count = 0         # the captures made
        self.bytes = 0         # the device memory they took, planned through the placement plugin
        self.at_once = captured_at_once(parts, slots)

    def capture(self, label, run, ready, read_ahead=False):
        """run() as a graph: Captured. label: the pass's name, for a memory pool of its own. ready() puts the pass's
        inputs and its parts' state in place for a run that keeps nothing (a round with every row held, a chunk of
        padding) and comes before every run; what the runs left behind is the caller's to put back. read_ahead: the graph
        reads its products' weights ahead (crit_plugins.read_ahead)."""
        from .program import rehearsing
        device, backend, pool = self.device, self.backend, self.pool(label)
        self.raised.pop(label, None)
        backend.room(device)
        with backend.capturing(device) as taken:
            if self.at_once:
                held = backend.kept(device, pool)
                ready()
                graph, output, slots, error = backend.graph(device, run, pool, self.observer, read_ahead)
                if error is not None:   # an error of the pass's own is raised below; as text: its frames hold tensors
                    self.raised[label], error = f"{type(error).__name__}: {error}", None
            if not self.at_once or label in self.raised:
                for _ in range(1 if self.at_once or self.count else 2):
                    ready()
                    with rehearsing():
                        run()
                    backend.settle(device)
                ready()
                # The graph that raised is let go only now: torch takes no capture into a memory that lost its last graph
                # while a tensor lies in it.
                graph, output, slots, error = backend.graph(device, run, pool, self.observer, read_ahead)
                if error is not None:
                    try:
                        raise error
                    finally:
                        error = None   # its traceback holds this frame: the pass's tensors go with it
            if self.at_once:
                self._refuse_kept(label, pool, held, output)
            ready()
            graph.replay()
            backend.settle(device)
            found = Captured(graph, output, slots, taken())
        self.count += 1
        self._plan(found.bytes)
        return found

    def _refuse_kept(self, label, pool, held, output):
        """Raises where something still holds a tensor made in the capture of `label` that is not its output."""
        def kept():
            own = held.keys() | _addresses(output)
            return {at: block for at, block in self.backend.kept(self.device, pool).items() if at not in own}
        found = kept()
        if found and gc.collect():   # a dead cycle holds nothing
            found = kept()
        if found:
            made = sorted({where(frames) for _, frames in found.values()} - {""})
            raise RuntimeError(
                f"the {self.name}' pass of {label} keeps {len(found)} tensors "
                f"({sum(nbytes for nbytes, _ in found.values()):,} bytes) made inside its capture, where the replays of "
                "graphs captured before it write: what a call keeps for its later calls is made in a "
                "crit_plugins.memory.lasting() block, and anything else goes when the pass ends (docs/PLUGINS.md). "
                + ("Made by " + "; ".join(made) if made else "crit plugins memory names the code that made them"))

    def pool(self, label):
        """The memory pool of the graph `label` names: the one they share, or its own."""
        if self.share_pool:
            if self.engine_pool is not None:
                return self.engine_pool
            label = "every graph"
        if label not in self.pools:
            self.pools[label] = self.backend.pool(self.device, self.name, label)
        return self.pools[label]

    def replayed(self, slots):
        """A replay counts as a call of every slot its capture called, while Core's loader counts them."""
        if self.observer is not None:
            self.observer.replayed(slots)

    def _plan(self, grown):
        """The device memory a capture took, planned through the placement plugin, so Core's loader counts it among the
        engine's planned bytes."""
        self.bytes += grown
        if self.placement is None or not grown:
            return
        entry = f"{self.name}:captures"
        free = self.backend.free(self.device)
        if self.placement.plan({entry: grown}, {"device": free + grown, "host": 0}).get(entry) != "device":
            raise self.refused(f"the placement plugin put the memory of the {self.name} captures off the device")


class CudaCapture:
    """The capture backend of CUDA devices: graphs on the process's capture stream (capture_stream)."""

    def capturable(self, device):
        return device.type == "cuda"

    def pool(self, device, name, label):
        return memory_of(device).pool(name, label)

    def free(self, device):
        return memory_of(device).free()

    def room(self, device):
        """Makes the room a load keeps for its captures (crit_plugins.memory: load_room)."""
        memory_of(device).load_room()

    @contextmanager
    def capturing(self, device):
        """The capture stream as the current one, forked after the caller's and joined to it at the end, the device
        settled on both sides. Gives taken(): the device memory the block's work holds more than before it."""
        import torch
        torch.cuda.synchronize(device)
        memory = memory_of(device)
        before = memory.torch()
        stream, current = capture_stream(device), torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            yield lambda: max(0, *(held - before[name] for name, held in memory.torch().items() if name != "unused"))
        current.wait_stream(stream)
        torch.cuda.synchronize(device)

    def settle(self, device):
        capture_stream(device).synchronize()

    def kept(self, device, pool):
        """The graph memory's allocated blocks, tensors that something still holds: {address: (bytes, the stack that made
        it while the device records, else None)}."""
        return {first: (end - first, frames) for first, end, state, its, frames in memory_of(device).blocks()
                if its == tuple(pool) and state == "active_allocated"}

    def graph(self, device, run, pool, observer=None, read_ahead=False):
        """(graph, run()'s output, the slots it called, None), or (graph, None, [], what run() raised). No garbage
        collection runs inside (a collection there frees what dead cycles held, pinned host memory among it, which breaks
        the next capture's flush of torch's host cache): one runs before (collect_before_capture)."""
        import torch
        reads = Reads(device) if read_ahead else None
        graph, output, failed = new_graph(reads), None, None
        collecting = gc.isenabled()
        collect_before_capture()
        gc.disable()
        before = observer.snapshot() if observer is not None else None
        try:
            stream = capture_stream(device)
            matrix_handle(device)
            drop_workspaces(device)
            with memory_of(device).capturing(pool, graph), torch.cuda.graph(graph, pool=pool, stream=stream):
                try:
                    with reads or nullcontext():
                        output = run()
                except Exception as error:  # noqa: BLE001 - returned, once the capture ended
                    failed = error
                    join()   # torch ends no capture with a branch left open
        except Exception:  # noqa: BLE001 - the pass's error ended the capture itself
            if failed is None:
                raise
        finally:
            if collecting:
                gc.enable()
            drop_workspaces(device)
        return graph, output, observer.called_since(before) if before is not None and failed is None else [], failed


class EagerCapture:
    """A capture backend for tests on any device: a "capture" runs the pass and keeps its output tensors, and a replay
    runs the pass again and copies what it gives into them, so the output lives at the captured addresses as a graph's
    does. The slots the capture called are counted as on CUDA, and a replay's own calls are not (a graph's replay makes
    none). It checks a plugin's capture logic (keys, eager runs, resets, refusals, counts, plans), not that its pass is
    capture-safe."""

    def __init__(self, free=1 << 40):
        self.free_bytes, self.captured, self.replays = int(free), 0, 0

    def capturable(self, device):
        return True

    def pool(self, device, name, label):
        return f"{name}, {label}"

    def free(self, device):
        return self.free_bytes

    def room(self, device):
        pass

    @contextmanager
    def capturing(self, device):
        yield lambda: 0

    def settle(self, device):
        pass

    def kept(self, device, pool):
        return {}

    def graph(self, device, run, pool, observer=None, read_ahead=False):
        before = observer.snapshot() if observer is not None else None
        try:
            output = run()
        except Exception as error:  # noqa: BLE001 - as CudaCapture's
            return None, None, [], error
        self.captured += 1
        return _Recorded(self, run, output, observer), output, (
            observer.called_since(before) if before is not None else []), None


class _Recorded:
    """A pass EagerCapture recorded: its replay runs the pass with the loader's counting paused, as a graph's replay
    makes no call: the driver counts it (replayed)."""

    def __init__(self, backend, run, output, observer=None):
        self.backend, self.run, self.output, self.observer = backend, run, output, observer

    def replay(self):
        self.backend.replays += 1
        counting = self.observer is not None and self.observer.active
        if counting:
            self.observer.active = False
        try:
            _copy_into(self.output, self.run())
        finally:
            if counting:
                self.observer.active = True


def _copy_into(kept, fresh):
    if isinstance(kept, (list, tuple)):
        for a, b in zip(kept, fresh):
            _copy_into(a, b)
    elif isinstance(kept, dict):
        for name in kept:
            _copy_into(kept[name], fresh[name])
    elif kept is not None:
        kept.copy_(fresh)


def _addresses(output):
    """The addresses of the storages a pass's output holds (a tensor, or tuples, lists and dicts of them)."""
    if hasattr(output, "untyped_storage"):
        return {output.untyped_storage().data_ptr()}
    if isinstance(output, dict):
        output = output.values()
    return set().union(*map(_addresses, output)) if isinstance(output, (list, tuple, type({}.values()))) else set()


def capture_stream(device):
    """The stream every driver captures on, one per device for the process."""
    import torch
    key = device_key(device)
    if key not in _CAPTURE_STREAMS:
        _CAPTURE_STREAMS[key] = torch.cuda.Stream(device)
    return _CAPTURE_STREAMS[key]


def collect_before_capture():
    """The garbage collection before a capture (CudaCapture.graph says why none may run inside): a full collection
    where none ran within FULL_COLLECTION_S, else the young generations only. A full one walks every object of the
    process, about 150 ms beside an engine's load; a load captures dozens of graphs one after another, whose own
    garbage is young. A dead cycle in the old generation, left between two captures, is collected after them, never
    inside one."""
    now = time.monotonic()
    if _FULL_COLLECTED[0] is None or now - _FULL_COLLECTED[0] > FULL_COLLECTION_S:
        gc.collect()
        _FULL_COLLECTED[0] = time.monotonic()
    else:
        gc.collect(1)


def matrix_handle(device):
    """Makes the calling thread's cuBLAS handle, which torch does at the thread's first matrix product and no capture may
    record: one product, once a thread."""
    import torch
    made, key = _THREAD.__dict__.setdefault("products", set()), device_key(device)
    if key not in made:
        operand = torch.zeros(2, 2, device=device)
        torch.mm(operand, operand)
        made.add(key)


def drop_workspaces(device):
    """Frees the cuBLAS workspaces of the streams a capture records on, the capture stream and the branch lane's
    (crit_plugins.branches): before and after each capture, so that a captured graph's matrix products write workspaces
    made inside its capture, temporaries of its own memory like any other.

    torch keeps a workspace per handle (a thread's) and stream for the products after it, and frees every one of a stream
    when a graph captured on that stream is destroyed (CUDAGraph.reset). Every capture shares the two streams: a workspace
    that outlived its capture would be the next graphs' too, and one engine's graphs going (an engine closed in a
    process that keeps another) would free what the other engine's graphs still write. They are dropped the way a reset
    drops them, by resetting an empty capture on the stream: torch's own clear (torch._C._cuda_clearCublasWorkspaces)
    frees every stream's, a running step's among them."""
    import torch
    for stream in (capture_stream(device), side_stream(device)):
        empty = torch.cuda.CUDAGraph()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # torch warns that the capture is empty
            with torch.cuda.stream(stream):
                empty.capture_begin(capture_error_mode="thread_local")
                empty.capture_end()
        empty.reset()


def new_graph(reads=None):
    """A CUDA graph to capture into (torch.cuda.CUDAGraph) that Core's passes change before it is instantiated: the
    weights its products read ahead (`reads`: crit_plugins.read_ahead.Reads), and its copies and fills as launches
    (graph_copies.cu). A copy (a tensor's copy_ or clone, a result's copy to host memory) or a memset is a node of its own
    kind, which the device leaves the kernels' queue for: 4 bytes cost a round 3 to 12 us on an RTX 5090, where one small
    launch costs about one, and copies that follow one another become one launch. A graph keeps them with
    CRIT_GRAPH_COPIES=0 (read at each capture, so one process can capture a round each way), and stays as it was captured
    where the extension does not build and on a torch without capture-end hooks."""
    import torch
    graph = torch.cuda.CUDAGraph()
    copies = os.environ.get(GRAPH_COPIES, "1") != "0"
    if (copies or reads) and not getattr(torch.version, "hip", None) and hasattr(graph, "register_capture_end_hook"):
        module = core_extension("crit_graph_passes")

        def passes(captured):
            if reads:
                reads.launch(captured.raw_cuda_graph())   # first: a node it follows may be a copy
            if copies:
                module.launches(captured.raw_cuda_graph())
        if module is not None:
            graph.register_capture_end_hook(passes)
    return graph


__all__ = ["Captured", "Capturing", "CudaCapture", "EagerCapture", "capture_stream", "captured_at_once",
           "collect_before_capture", "drop_workspaces", "matrix_handle", "new_graph"]
