"""The joins: which of a step's recorded calls share a launch (crit_plugins.program).

A plan is the launches of the calls the program recorded, in their order. Each rule below sees one call of it and the
calls before it, and puts two of them into one launch where the plugins on both sides do that with the separate calls'
bits (crit_plugins.fused, crit_plugins.quantized: the plugins say so, call by call):

    a product, then the function that reads its outputs      the product finishes them itself (epilogue=)
    a gated product, then the product that reads it          the product makes its rows as it loads them (prologue=)
    the experts' rows, then the add that joins them          the experts' combine adds (epilogue=)
    an attention's output, then its gate                     the attention's last launch gates it (epilogue=)
    a row added to residual streams, then their norm         one stream_add_norm, which also combines the experts'
                                                             routes where the row is theirs (Routes)
    a layer's queries and keys normed or rotated alike       one call for the pair
    a norm, then the products that read its rows             the norm writes them quantized as the products read them

A rule joins only what cannot be told apart from the separate calls: the rows that go from one call into the other are
read by nothing else recorded and asked by nobody; both calls run on one stream; and the first, which now runs in the
second's place, passes no call that writes rows in place. A model's code may still read such rows later: the program
then makes the call apart (Program.again counts those).
"""
from functools import partial

import torch

from .calls import expected
from .fused import PROLOGUES, gated_hook
from .values import Value, half, whole

BF16 = torch.bfloat16
QUANTIZES = frozenset({"rms_norm", "gated_rms_norm", "silu_mul", "gelu_mul", "sigmoid_mul", "relu_square",
                       "stream_sum", "silu_gates", "stream_add_norm"})   # the norms' functions that take quantize=
PAIRS = {"rms_norm_rope": "rms_norm_rope_pair", "rope": "rope_pair"}


class Launch:
    """One launch of a plan: a slot's function (crit_plugins.program's Function) with its arguments, the cells its outputs
    fill, the recorded call it is and all those it makes (`calls`, more than one where a rule joined them). writes: whether
    one of them advances rows in place; lent: the call to make the first output again by, where the launch leaves it in a
    form only its readers here read. Its arguments are the call's own, which a rule replaces and never alters."""

    __slots__ = ("function", "args", "kwargs", "cells", "call", "calls", "lane", "writes", "lent")

    def __init__(self, call, cells):
        self.function, self.args, self.kwargs, self.lane = call.function, call.args, call.kwargs, call.lane
        self.cells, self.call, self.calls, self.writes = cells, call, (call,), call.written is not None
        self.lent = None

    def reads(self, cell):
        return any(value._cell is cell for call in self.calls for value in call.values)

    def asked(self, **more):
        """With these keywords besides."""
        self.kwargs = {**self.kwargs, **more}


class Plan:
    """The launches of `recorded` [(call, cells)], each call its own until join()."""

    def __init__(self, recorded):
        self.recorded = recorded
        self.launches = [Launch(call, cells) for call, cells in recorded]

    def join(self, program, wanted=()):
        """The launches joined by the program's rules. wanted: the ids of the cells whose rows are asked for."""
        self.program, self.wanted = program, wanted
        self.made = {id(cell): at for at, (_, cells) in enumerate(self.recorded) for cell in cells if cell is not None}
        self.readers = readers = {}   # a cell's id -> the calls that read it and the Value each reads it by
        for call, _ in self.recorded:
            for value in call.values:
                readers.setdefault(id(value._cell), []).append((call, value))
        for at, launch in enumerate(self.launches):   # a rule never touches a later launch
            if launch is not None and launch.function.rule is not None:
                launch.function.rule(self, at, launch, launch.call.given)
        if program.forms:
            for launch in self.launches:
                if launch is not None and launch.function.name in QUANTIZES:
                    _written_quantized(self, launch)

    # -- what the rules ask -----------------------------------------------------------------------------------------------
    def maker(self, value, slot, *names):
        """(place, launch) of the launch to come that gives a Value's rows by one of these functions, or (None, None)."""
        at = self.made.get(id(value._cell)) if type(value) is Value else None
        found = None if at is None else self.launches[at]
        if found is None or found.function.slot != slot or found.function.name not in names:
            return None, None
        return at, found

    def only(self, value, call):
        """Whether `call` alone reads the rows, and nobody asks for them."""
        cell = value._cell
        return id(cell) not in self.wanted and all(reader is call for reader, _ in self.readers.get(id(cell), ()))

    def can_wait(self, first, last):
        """Whether the launch at `first` may run in the place of the one at `last`."""
        return (self.launches[first].lane == self.launches[last].lane
                and not any(found is not None and found.writes for found in self.launches[first + 1:last]))

    def merge(self, first, last, launch, cells):
        """`launch` runs at `last` with the work of the two there and at `first`, and fills `cells`."""
        one, other = self.launches[first], self.launches[last]
        launch.calls, launch.writes, launch.cells = one.calls + other.calls, one.writes or other.writes, cells
        self.launches[first], self.launches[last] = None, launch
        self.made.update((id(cell), last) for cell in cells if cell is not None)

    def products(self, cell):
        """The products that read a cell's rows whole."""
        return [call for call, value in self.readers.get(id(cell), ())
                if call.function.slot == "projections" and value is call.given["x"] and whole(value)]

    def form(self, product):
        """The activation form a product reads its rows in, where the norms write it and the product would quantize them
        in a launch of its own: a kernel that does it as it loads the rows gains nothing by theirs."""
        matrix, groups, rows = product.given["matrix"], product.given["groups"], self.program.rows
        form = rows.form(matrix, groups)
        return form if form in self.program.forms and rows.prepass(matrix, groups) else None

    def prepasses(self, cell):
        """Whether the norms' call spares a product of the cell's rows a launch: joining the call into another launch then
        trades one launch for another."""
        return any(map(self.form, self.products(cell))) if self.program.forms else False


# -- the rules: rule(plan, the place of a call that may be joined, its launch, its arguments by name) ------------------------
def _finished(plan, at, launch, value, epilogue, ask=None):
    """The product that gives `value` finishes its outputs by `epilogue`, the work of `launch`."""
    first, product = plan.maker(value, "projections", "matmul")
    if product is None or product.kwargs:
        return
    given, program, ask = product.call.given, plan.program, ask or epilogue[0]
    if (expected(given["x"])[0] == BF16 and given["out_dtype"] in (None, BF16)
            and plan.only(value, launch.call) and plan.can_wait(first, at)
            and program.rows.fuses(given["matrix"], ask, given["groups"]) and not plan.prepasses(launch.cells[0])):
        product.asked(epilogue=epilogue)
        plan.merge(first, at, product, launch.cells)


def _low_rank_gates(plan, at, launch, given):
    if type(given["x"]) is Value and whole(given["x"]) and launch.cells[0].dtype == BF16:
        _finished(plan, at, launch, given["x"], ("silu_gates", given["rank"], given["divisor"], given["scale"]))


def _gated_product(plan, at, launch, given):
    if (type(given["x"]) is Value and whole(given["x"]) and given["up"] is None and given["layout"] == "halves"
            and launch.cells[0].dtype == BF16):
        activation = "silu" if launch.function.name == "silu_mul" else "gelu_tanh" if given["approximate"] == "tanh" else "gelu"
        _finished(plan, at, launch, given["x"], ("act_mul", activation))


def _gated_sum(plan, at, launch, given):
    x, gate = given["x"], given["gate"]
    if (type(gate) is Value and gate.shape == x.shape and whole(gate) and expected(x)[0] == BF16
            and launch.cells[0].dtype == BF16):
        _finished(plan, at, launch, gate, ("stream_sum", x, given["activation"], given["scale"]),
                  ("stream_sum", x.shape[1]))


def _decay(plan, at, launch, given):
    x, gate = given["x"], given["gate"]
    if (type(x) is Value and type(gate) is Value and x._cell is gate._cell and half(gate) == 0 and half(x) == 1
            and launch.cells[0].dtype == torch.float32):
        _finished(plan, at, launch, x, ("softplus_decay", given["bias"], given["rate"]))


def _makes_its_rows(plan, at, launch, given):
    """The gated product a product reads, made as the product loads its rows."""
    first, gated = plan.maker(given["x"], "norms", "silu_mul", "gelu_mul")
    if gated is None or not whole(given["x"]):
        return
    made = gated.call.given
    hook = gated_hook("silu" if gated.function.name == "silu_mul" else "gelu", made.get("approximate", "none"))
    if (hook in plan.program.fusable and made["up"] is None and made["layout"] == "halves"
            and expected(made["x"])[0] == BF16 and plan.only(given["x"], launch.call) and plan.can_wait(first, at)
            and plan.program.rows.fuses(given["matrix"], hook, given["groups"])):
        launch.args, launch.kwargs = (made["x"], *launch.args[1:]), {"prologue": hook}
        plan.merge(first, at, launch, launch.cells)


def _joined_rows(plan, at, launch, given):
    """The experts' combine adds the rows their block's are joined to, waited for as the combine needs them."""
    program, value, gate = plan.program, given["x"], given["gate"]
    first, experts = plan.maker(value, "experts", "forward")
    if (experts is not None and value._source is None and "epilogue" not in experts.kwargs
            and given["activation"] == ("none" if gate is None else "sigmoid")
            and plan.only(value, launch.call) and plan.can_wait(first, at)
            and program.slots["experts"].fuses(experts.call.given["layer"], "gated_add", program.prompt)):
        experts.asked(epilogue=("gated_add", partial(program.arrived, given["y"], gate), given["activation"],
                                launch.cells[0].dtype))
        plan.merge(first, at, experts, launch.cells)


def _gated_heads(plan, at, launch, given):
    """The attention's last launch multiplies its output by its gate."""
    program, value = plan.program, given["x"]
    first, attention = plan.maker(value, "attention", "forward")
    if (attention is not None and value._source is None and not attention.call.given["options"].get("latent")
            and launch.cells[0].dtype == expected(attention.call.given["queries"])[0]
            and plan.only(value, launch.call) and plan.can_wait(first, at)
            and program.slots["attention"].fuses("sigmoid_mul", program.prompt)):
        attention.asked(epilogue=("sigmoid_mul", given["gate"]))
        plan.merge(first, at, attention, launch.cells)


def _added_and_normed(plan, at, launch, given):
    """A row added to the streams, then the streams' norm: one call. It combines an experts block's routes itself where
    the row is theirs and the experts hand them over."""
    program, streams = plan.program, given["x"]
    if type(streams) is not Value or given["residual"] is not None or given["bias"] is not None:
        return
    first = next((i for i in range(at - 1, -1, -1) if plan.launches[i] is not None
                  and (plan.launches[i].writes or plan.launches[i].reads(streams._cell))), None)
    add = None if first is None else plan.launches[first]
    if (add is None or str(add.function) != "norms.stream_add" or not _same(add.call.written, streams)
            or add.call.given["keep"] is not None or not plan.can_wait(first, at)):
        return
    row = add.call.given["x"]
    launch.function = program.faces["norms"].stream_add_norm
    launch.args = (streams, row, add.call.given["weights"], given["weight"], given["eps"])
    launch.kwargs = {name: given[name] for name in ("offset", "out_dtype", "quantize") if given[name] is not None}
    place, experts = plan.maker(row, "experts", "forward")
    if (experts is not None and row._source is None and "epilogue" in experts.kwargs and not program.prompt
            and "routes" in program.experts_fusable and plan.only(row, add.call)
            and not any(found is not None and found.function.slot == "experts" for found in plan.launches[place + 1:at])
            and program.slots["experts"].fuses(experts.call.given["layer"], "routes", False)):
        experts.asked(epilogue=("routes", *experts.kwargs["epilogue"][1:]))
        experts.lent = experts.calls[-1]
    plan.merge(first, at, launch, launch.cells)


def _pair(plan, at, launch, given):
    """A layer's queries and keys, normed and rotated (or rotated) by one table at the same positions."""
    first = next((i for i in range(at - 1, -1, -1) if plan.launches[i] is not None and (
        plan.launches[i].writes or plan.launches[i].function is launch.function)), None)
    other = None if first is None else plan.launches[first]
    if other is None or other.function is not launch.function:
        return
    before = other.call.given
    a, b = before["x"], given["x"]
    if (len(a.shape) == len(b.shape) == 3 and a.shape[0] == b.shape[0] and a.shape[2] == b.shape[2]
            and expected(a) == expected(b) and (before.get("weight") is None) == (given.get("weight") is None)
            and all(_same(before[name], given[name]) for name in given if name not in ("x", "weight"))
            and plan.can_wait(first, at) and not any(found is not None and found.reads(other.cells[0])
                                                     for found in plan.launches[first + 1:at + 1])):
        weights = (before["weight"], given["weight"], given["eps"]) if "weight" in given else ()
        launch.function = getattr(plan.program.faces["norms"], PAIRS[launch.function.name])
        launch.args = (a, b, *weights, given["positions"], given["freqs"])
        launch.kwargs = {name: given[name] for name in ("offset", "rotary_dim", "style", "scale", "out_dtype")
                         if name in given}
        plan.merge(first, at, launch, other.cells + launch.cells)


def _same(a, b):
    """Whether two arguments are the same rows or the same number."""
    if a is b:
        return True
    if type(a) is Value and type(b) is Value:
        return a._cell is b._cell and a._source is b._source is None
    return not any(isinstance(v, (Value, torch.Tensor)) for v in (a, b)) and a == b


def _written_quantized(plan, launch):
    """The norm's rows also as the products that read them take them: the codes alone, the rows themselves left out,
    where nothing else is read of them (crit_plugins.quantized's fp8_codes)."""
    cell = launch.cells[0]
    form = launch.kwargs.get("quantize") or next(filter(None, map(plan.form, plan.products(cell))), None)
    if form is None:
        return
    launch.asked(quantize=form)
    readers = plan.readers.get(id(cell), ())
    if (launch.function.name == "stream_add_norm" and form == "fp8_codes" and id(cell) not in plan.wanted
            and readers and all(_reads_codes(plan, call, value) for call, value in readers)):
        launch.asked(rows=False)
        launch.lent = launch.call


def _reads_codes(plan, call, value):
    """Whether a reader of normed rows needs their codes alone: a product of them, or a sum of the streams they norm, which
    makes them again in a launch of its own."""
    if value is not call.given.get("x"):
        return False
    if call.function.slot == "projections":
        return whole(value) and plan.form(call) == "fp8_codes"
    return call.function.name == "stream_sum" and value._source is None and not any(
        launch is not None and len(launch.calls) > 1 and call in launch.calls for launch in plan.launches)


def _finishes(hook):
    return lambda program: hook in program.fusable


def _has(name):
    return lambda program: hasattr(program.slots["norms"], name)


# (slot, function) -> (the rule asked of each such call, whether an engine's plugins have the joined form at all)
RULES = {
    ("norms", "silu_gates"): (_low_rank_gates, _finishes("silu_gates")),
    ("norms", "silu_mul"): (_gated_product, _finishes("act_mul")),
    ("norms", "gelu_mul"): (_gated_product, _finishes("act_mul")),
    ("norms", "stream_sum"): (_gated_sum, _finishes("stream_sum")),
    ("norms", "softplus_decay"): (_decay, _finishes("softplus_decay")),
    ("norms", "gated_add"): (_joined_rows, lambda program: "gated_add" in program.experts_fusable),
    ("norms", "sigmoid_mul"): (_gated_heads, lambda program: "sigmoid_mul" in program.attention_fusable),
    ("norms", "rms_norm"): (_added_and_normed, _has("stream_add_norm")),
    ("norms", "rms_norm_rope"): (_pair, _has("rms_norm_rope_pair")),
    ("norms", "rope"): (_pair, _has("rope_pair")),
    ("projections", "matmul"): (_makes_its_rows, lambda program: any(hook in program.fusable for hook in PROLOGUES)),
}


def usable(program):
    """{(slot, function): rule} of the rules that can join anything in a program's engine."""
    return {key: rule for key, (rule, can) in RULES.items() if can(program)}
