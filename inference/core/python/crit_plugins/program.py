"""The step program: a model's blocks say what a step computes, and Core decides what is launched.

A decode layer is a few matrix products, each between small element-wise functions of other slots, and its time goes as
much to the launches and the gaps between them as to the work. The plugins can do two neighbours' work in one launch
with the bits of the two calls (crit_plugins.fused, crit_plugins.quantized), but no plugin knows its neighbour, and a
model's blocks that asked each of them would be written around the launches of one engine. So the blocks only call the
slots' functions, one after another, as if each ran at once:

    low = ctx.mm(rows, mix.down)
    act, weights = norms.silu_gates(low, mix.rank, streams, 2.0)
    h = norms.stream_sum(normed, gate=ctx.mm(act, mix.up).view(normed.shape), activation="sigmoid", scale=1 / streams)

and the model runs them inside a run:

    h, feature = program.run(residual.forward, model, layers, x, ctx, prompt=ctx.prompt)

There a call of a function crit_plugins.calls names is recorded, not launched: it gives Values (crit_plugins.values),
which the block goes on computing with. When something needs rows, the program joins the calls it recorded so far
(crit_plugins.joins) and launches them in their order. What needs rows: an operation of torch's other than taking a view,
a function no table names (a pool's write, a recurrence, a block's own kernel), a question only the launched rows answer
(their address, an uncertain dtype), and the end of the run, which returns tensors.

So a block's rows are the same whatever is joined, and whatever plugins fill the slots: a plugin that joins nothing gets
the separate calls. CRIT_JOINS=0 launches every call apart (what joining is worth, and whether a difference is its).

Only a pass that a graph keeps is recorded: its Python runs once, its launches at every replay. A pass outside a capture
(an offload engine's prompt chunks, a constrained row's step, a score) waits for its Python each time, and recording a
call takes longer than joining it saves the GPU, so there each call is made as the block comes to it, in line.
CRIT_JOINS=1 records those passes too. So are the eager runs that prepare a capture (rehearsing(), crit_plugins.graphs):
they launch what the capture will, on the streams it will, so the buffers its calls keep are there when it runs.

Two streams. A step's independent work may run beside the rest (`beside`): its calls are launched on a second stream, in
lane 1 (crit_plugins.branches), which waits for the calls recorded before it; the main stream waits for it where it first
reads what that work gives, or advances rows in place. In line for prompt rows, off CUDA, and where a slot the work calls
does not keep its buffers a lane apart.

A Program is one model's. `faces` are the plugins as its blocks call them; outside a run they are the plugins.
"""

from contextlib import contextmanager
import operator
import os
import sys
import threading

import torch

from . import branches
from .calls import CALLS, OPTIONAL, product
from .device import capturing
from .fused import attention_fusable, experts_fusable, fusable
from .joins import Plan, usable
from .row_groups import RowGroups
from .observe import unwrap
from .values import SINGLE, Cell, Value, launched, values_in

_REHEARSAL = threading.local()   # .runs: this thread is in a rehearsing() block


@contextmanager
def rehearsing():
    """A block whose runs are recorded as a capture's are, outside one: the eager runs that prepare it."""
    before, _REHEARSAL.runs = getattr(_REHEARSAL, "runs", False), True
    try:
        yield
    finally:
        _REHEARSAL.runs = before


class Call:
    """A recorded call: a slot's function, the caller's arguments, the same by name (`given`, crit_plugins.calls), the
    Values among them, its tensors with the versions they had (`held`), the argument it advances in place, its lane, and
    where the block makes it."""

    __slots__ = ("function", "args", "kwargs", "given", "values", "held", "written", "lane", "forks", "where")

    def __str__(self):
        return f"{self.function}, called at {self.where[0].co_filename}:{self.where[1]}"


class Function:
    """A slot's function as a model's blocks call it. entry: what a call of it gives (crit_plugins.calls), None for one
    that is launched at once; rule: the join that may put it into another's launch or another into its (crit_plugins.joins),
    None where the engine's plugins have none."""

    __slots__ = ("face", "slot", "name", "entry", "own", "rule")

    def __init__(self, face, name):
        self.face, self.slot, self.name = face, face._slot, name
        self.entry, self.own = CALLS.get((self.slot, name)), OPTIONAL.get((self.slot, name))
        self.rule = face._program.rules.get((self.slot, name))

    def __str__(self):
        return f"{self.slot}.{self.name}"

    def __call__(self, *args, **kwargs):
        program = self.face._program
        if not program.open:
            if not (_HOLDS.isdisjoint(map(type, args)) and _HOLDS.isdisjoint(map(type, kwargs.values()))):
                args, kwargs = _plain(args, program.arrive), _plain(kwargs, program.arrive)
            return self.plugins()(*args, **kwargs)
        found = None if self.entry is None else self.entry(*args, **kwargs)
        if found is not None and (found[2] is None or type(found[2]) is Value):
            return program.record(self, args, kwargs, *found, sys._getframe(1))
        if program.lane and self.slot != "norms":
            raise RuntimeError(f"{self} beside the step: such work calls the projections and the norms alone")
        return program.compute(self.plugins(), args, kwargs, writes=True)   # it may write rows it is given

    @property
    def __wrapped__(self):   # inspect.signature() is the plugin's function's
        return self.plugins()

    def plugins(self):
        """The plugin's own function, or Core's arithmetic for one it leaves out (crit_plugins.calls)."""
        plugin, own = self.face._plugin, self.own
        if own is not None and not own[1](plugin):
            return lambda *args, **kwargs: own[0](plugin, *args, **kwargs)
        return getattr(plugin, self.name)

    def launch(self, given, args, kwargs):
        """The plugin's function of a recorded call's arguments (`given`: the same by name), as tensors."""
        return self.plugins()(*args, **kwargs)


class Load(Function):
    """The projections' load(): a matrix has as many outputs as its weight has rows, so its products have a shape before
    they are launched."""

    __slots__ = ()

    def __call__(self, tensors, *args, **kwargs):
        matrix = super().__call__(tensors, *args, **kwargs)
        if "weight" in tensors:   # a format with another layout: known from the matrix' first product on
            self.face._program.loaded(matrix, tensors["weight"].shape[0])
        return matrix


class Product(Function):
    """The projections' matmul as Program.matmul records it: of rows x, over the step's row groups."""

    __slots__ = ()

    def launch(self, given, args, kwargs):
        return self.face._program.rows.matmul(args[0], given["matrix"], given["groups"], given["out_dtype"], **kwargs)


class Face:
    """A slot's plugin (or an object it made: a pool) as a model's blocks call it: its attributes are the plugin's, its
    functions are the program's to record or to launch with tensors."""

    def __init__(self, program, slot, plugin):
        self.__dict__.update(_program=program, _slot=slot, _plugin=plugin)

    def __getattr__(self, name):
        if (self._slot, name) not in OPTIONAL:
            found = getattr(self._plugin, name)
            if not callable(found) or isinstance(found, type):
                return found
        function = self.__dict__[name] = Function(self, name)   # found without this method from the next call on
        return function

    def __setattr__(self, name, value):
        setattr(self._plugin, name, value)

    def __repr__(self):
        return f"Face({self._slot}: {self._plugin!r})"


_HOLDS = frozenset((Value, Face, tuple, list, dict))   # what _plain may change


def _plain(value, tensor):
    """`value` with its Values by `tensor` and its Faces by their plugins, in tuples, lists and dicts too: one that holds
    none is the same object, which a plugin may keep."""
    kind = type(value)
    if kind in SINGLE:
        return value
    if kind is Value:
        return tensor(value)
    if kind is Face:
        return value._plugin
    if kind in (tuple, list):
        made = [_plain(v, tensor) for v in value]
        return value if all(map(operator.is_, made, value)) else kind(made)
    if kind is dict:
        made = {k: _plain(v, tensor) for k, v in value.items()}
        return value if all(map(operator.is_, made.values(), value.values())) else made
    return value


class Program:
    """A model's step program over the plugins of its slots ({slot: plugin}; projections and norms at least). facts(slot)
    gives a slot's facts; beside: whether independent work may run on a second stream."""

    def __init__(self, slots, facts, device, beside=False):
        self.slots = {slot: plugin for slot, plugin in slots.items() if plugin is not None}
        self.device = torch.empty(0, device=device).device
        self.rows = RowGroups(self.slots["projections"])
        self.outputs = {}   # a loaded matrix's id -> (the matrix, its outputs)
        norms = self.slots["norms"]
        joins = os.environ.get("CRIT_JOINS")
        self.joins, self.eager = joins != "0", joins == "1"   # eager: runs that no graph keeps are recorded too
        self.forms = tuple(getattr(norms, "quantize", ()) or ())   # the activation forms the norms write their rows in
        self.fusable = fusable(norms, facts("projections"))
        self.attention_fusable = attention_fusable(norms, facts("attention")) if "attention" in self.slots else ()
        self.experts_fusable = experts_fusable(norms, facts("experts")) if "experts" in self.slots else ()
        self.rules = usable(self)
        self.faces = {slot: self.face(slot, plugin) for slot, plugin in self.slots.items()}
        projections = self.faces["projections"]
        projections.__dict__["load"] = Load(projections, "load")
        self.product = Product(projections, "matmul")
        self.lanes = (beside and self.device.type == "cuda"
                      and all(f"{slot}:lanes" in facts(slot) for slot in ("projections", "norms")))
        self.log = None    # a list: each launch's (slot, function, the functions it joins, matrix, rows, lane)
        self.again = 0     # the calls made apart after their rows had gone into another launch
        self.open, self.current = False, 0
        self._close()

    def face(self, slot, plugin):
        return None if plugin is None else Face(self, slot, plugin)

    def loaded(self, matrix, rows):
        """A matrix of the projections slot gives `rows` outputs."""
        matrix = unwrap(matrix)
        self.outputs[id(matrix)] = matrix, int(rows)

    # -- a run ------------------------------------------------------------------------------------------------------------
    def _close(self):
        if self.current:
            self._enter(0)
        self.open = self.prompt = False
        self.calls = []            # [(call, its outputs' cells)] recorded and not launched
        self.lane = 0              # the lane the block's code records for; `current`: the one whose stream is torch's
        self.count, self.seen = [0, 0], [0, 0]   # a lane's launches; how many of the other lane's it waited for
        self.forked = False        # the second stream waited for the main one since the last flush
        self.streams, self._like = None, {}

    def run(self, function, *args, prompt=False):
        """function(*args), a model's code over its blocks, with the tensors among the arguments as Values where a graph
        keeps the pass, or the pass prepares one (rehearsing()); what it returns as tensors. prompt: the step has prompt
        rows. A run inside a run is part of it."""
        if self.open or not (self.eager or getattr(_REHEARSAL, "runs", False) or capturing()):
            return function(*args)
        self.open, self.prompt = True, bool(prompt)
        try:
            found = function(*(self._value(arg) for arg in args))
            self.flush(values_in(found))
            if self.count[1] > self.seen[0]:
                self._wait(0)
            return _plain(found, self.arrive)
        finally:
            self._close()

    def _value(self, found, known=()):
        """What a computation gave, its tensors as Values: an argument's own Value where it is that tensor."""
        if isinstance(found, torch.Tensor):
            for value in known:
                if launched(value) is found:
                    return value
            return Value(self, Cell(None, 0, found.shape, found.dtype, True, found, self.lane, self.count[self.lane]))
        if isinstance(found, (tuple, list)) and any(isinstance(v, torch.Tensor) for v in found):
            made = [self._value(v, known) for v in found]
            return type(found)(*made) if hasattr(found, "_fields") else type(found)(made)
        return found

    def meta(self, shape, dtype):
        """The stand-in of rows to come (crit_plugins.values)."""
        found = self._like.get((shape, dtype))
        if found is None:
            found = self._like[shape, dtype] = torch.empty(shape, dtype=dtype, device="meta")
        return found

    # -- what the blocks do -----------------------------------------------------------------------------------------------
    def matmul(self, x, matrix, groups, out_dtype=None):
        """The projections' product of rows x and a matrix over the step's row groups (crit_plugins.row_groups)."""
        if not self.open:
            return self.rows.matmul(x, matrix, groups, out_dtype)
        rows = self.outputs.get(id(unwrap(matrix)))
        found = product(x, matrix, groups, out_dtype, None if rows is None else rows[1], self.prompt)
        return self.record(self.product, (x,), {}, *found, sys._getframe(2))

    def beside(self, function, *args):
        """function(*args), whose calls depend on nothing the step computes after them, on the second stream beside what
        follows. It may call the projections and the norms."""
        if not self.open or not self.lanes or self.prompt:
            return function(*args)
        if self.lane:
            raise RuntimeError("work beside work that runs beside the step: there are two streams")
        if self.streams is None:
            self.streams = torch.cuda.current_stream(self.device), branches.side_stream(self.device)
        self.lane, before = 1, len(self.calls)
        try:
            found = function(*args)
        finally:
            self.lane = 0
        if len(self.calls) > before:
            self.calls[before][0].forks = True
        return found

    def record(self, function, args, kwargs, given, outs, written, frame):
        """A call of a Function, to be launched when rows are asked for: its outputs as Values."""
        call, values, held = Call(), [], []
        for value in (*args, *kwargs.values()) if kwargs else args:
            kind = type(value)
            if kind is Value:
                values.append(value)
            elif isinstance(value, torch.Tensor):
                held.append((value, value._version))
            elif kind not in SINGLE:
                values += values_in(value)
        call.function, call.args, call.kwargs, call.given, call.values, call.held = function, args, kwargs, given, values, held
        call.written, call.lane, call.forks, call.where = written, self.lane, False, (frame.f_code, frame.f_lineno)
        cells = [None if out is None else Cell(call, i, *out) for i, out in enumerate(outs)]
        self.calls.append((call, cells))
        if len(cells) == 1 and written is None:
            return Value(self, cells[0])
        found = [None if cell is None else Value(self, cell) for cell in cells]
        if written is not None:
            found.append(written)
        return found[0] if len(found) == 1 else tuple(found)

    def compute(self, function, args, kwargs, writes=None):
        """A computation on rows that are Values, run on their tensors after everything recorded before it. writes: whether
        it may write rows of its arguments (torch's functions in place by their name)."""
        values = values_in(args, kwargs)
        if not self.open:
            return function(*_plain(args, self.arrive), **_plain(kwargs, self.arrive))
        self.flush(values)
        if writes is None:
            name = function.__name__
            writes = "out" in kwargs or (name.endswith("_") and not name.endswith("__")) or name == "__setitem__" \
                or name.startswith("__i") and name not in ("__int__", "__index__", "__invert__")
        args, kwargs = self._ready(self.lane, args, kwargs, writes)
        found = function(*args, **kwargs)
        if self.current:
            self._enter(0)
        return self._value(found, values)

    # -- launching --------------------------------------------------------------------------------------------------------
    def flush(self, wanted=()):
        """Launch every recorded call, joined; then the rows asked for (`wanted`, Values) are there."""
        calls, self.calls = self.calls, []
        self.forked = False
        if calls:
            plan = Plan(calls)
            if self.joins:
                plan.join(self, {id(value._cell) for value in wanted})
            launches, lent = plan.launches, []
            del plan, calls
            for at, launch in enumerate(launches):
                if launch is not None:
                    launches[at] = None   # what only this launch reads goes with it
                    self._start(launch, lent)
            for cell, call in lent:
                cell.tensor, cell.call = None, call
        for value in wanted:
            if value._cell.tensor is None:
                self._apart(value._cell)
        if self.current:
            self._enter(0)

    def _start(self, launch, lent):
        """Launch one call of a plan and give its outputs to their cells."""
        function, lane, calls, given = launch.function, launch.lane, launch.calls, launch.call.given
        for call in calls:
            if call.held:
                _unchanged(call)
            if call.forks:
                self.forked = False
        args, kwargs = self._ready(lane, launch.args, launch.kwargs, launch.writes)
        try:
            found = function.launch(given, args, kwargs)
        except Exception as error:
            error.add_note(f"in {function} for " + "; ".join(map(str, calls)))
            raise
        if self.log is not None:
            self.log.append((function.slot, function.name, tuple(call.function.name for call in calls), given.get("matrix"),
                             args[0].shape[0] if hasattr(args[0], "shape") else None, lane))
        if launch.writes:   # a kernel's write does not move the version torch keeps of a tensor's writes
            for call in calls:
                if call.written is not None:
                    torch.autograd.graph.increment_version(launched(call.written))
        if function is self.product and launch.cells[0].shape is None and "epilogue" not in kwargs:
            self.loaded(given["matrix"], found.shape[1])
        for cell, out in zip(launch.cells, found if isinstance(found, tuple) else (found,)):
            if cell is not None:
                self._fill(cell, out, launch)
        if len(calls) > 1 or launch.lent is not None:   # what a call made apart later must still find
            for call in calls:
                call.held = [(v, v._version) for v in (
                    *(launched(value) for value in call.values if value._cell.tensor is not None),
                    *(tensor for tensor, _ in call.held)) if isinstance(v, torch.Tensor)]
        if launch.lent is not None and (function.name != "stream_add_norm" or hasattr(launch.cells[0].tensor, "normed")):
            lent.append((launch.cells[0], launch.lent))

    def _ready(self, lane, args, kwargs, writes):
        """The arguments of a launch as tensors, and its lane's stream the current one, behind what the launch depends
        on."""
        if self.streams is not None:
            self._enter(lane)
            if lane and not self.forked:
                self._wait(1)
                self.forked = True
            elif writes and self.count[1 - lane] > self.seen[lane]:
                self._wait(lane)
        arrive = self.arrive
        args = [arrive(v) if type(v) is Value else v if type(v) in SINGLE else _plain(v, arrive) for v in args]
        if kwargs:
            kwargs = {name: arrive(v) if type(v) is Value else v if type(v) in SINGLE else _plain(v, arrive)
                      for name, v in kwargs.items()}
        if lane:   # rows the block's own code made on the main stream: not its allocator's again before this has read them
            for tensor in (*args, *kwargs.values()):
                if isinstance(tensor, torch.Tensor):
                    tensor.record_stream(self.streams[lane])
        self.count[lane] += 1
        return args, kwargs

    def _enter(self, lane):
        """The lane whose stream torch's calls go to: 0 whenever a block's code runs."""
        if lane != self.current:
            torch.cuda.set_stream(self.streams[lane])
            self.current = branches._LANE[0] = lane

    def _wait(self, lane):
        """A lane's stream waits for the other lane's launches so far."""
        self.streams[lane].wait_stream(self.streams[1 - lane])
        self.seen[lane] = self.count[1 - lane]

    def arrive(self, value):
        """A Value's tensor, for a call on the current lane's stream."""
        cell = value._cell
        if cell.tensor is None:
            self._apart(cell)
        tensor = launched(value)
        if self.streams is not None and cell.lane != self.current:
            if cell.at > self.seen[self.current]:
                self._wait(self.current)
            tensor.record_stream(self.streams[self.current])
        return tensor

    def arrived(self, *values):
        """The rows an epilogue asks for when it needs them (crit_plugins.fused's EXPERT_HOOKS)."""
        return tuple(_plain(value, self.arrive) for value in values)

    def _fill(self, cell, out, launch):
        """An output's tensor to its cell, held to what the call was said to give."""
        if isinstance(out, torch.Tensor):
            shape, dtype = out.shape, out.dtype
            if cell.shape is not None and shape != cell.shape or cell.sure and dtype != cell.dtype:
                raise RuntimeError(f"{launch.function} gave {tuple(shape)} {dtype} where the step program expects "
                                   f"{None if cell.shape is None else tuple(cell.shape)} {cell.dtype} "
                                   f"({cell.call}; crit_plugins.calls)")
            cell.shape, cell.dtype = shape, dtype
        cell.tensor, cell.lane, cell.at, cell.call = out, launch.lane, self.count[launch.lane], None

    def _apart(self, cell):
        """Make a call apart whose rows went into another launch and are read after all, from the rows it read then."""
        call, before = cell.call, self.current
        self.again += 1
        _unchanged(call)
        args, kwargs = self._ready(call.lane, call.args, call.kwargs, False)
        found = call.function.launch(call.given, args, kwargs)
        cell.tensor = found[cell.index] if isinstance(found, tuple) else found
        cell.shape, cell.dtype = cell.tensor.shape, cell.tensor.dtype
        cell.lane, cell.at, cell.call = call.lane, self.count[call.lane], None
        self._enter(before)


def _unchanged(call):
    for tensor, version in call.held:
        if tensor._version != version:
            raise RuntimeError(f"{call}: a tensor it reads was written before the call was launched. Inside a run a "
                               "block's own writes in place go to rows the run gave it (crit_plugins.program)")
