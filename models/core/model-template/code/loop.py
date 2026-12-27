"""Loop: how a looped decoder's passes follow each other, from what its config and its layout state.

A looped decoder runs spans of its layers several times over the same weights (the config's layer passes:
crit_models.config). Three things say everything about a loop, and each has one place:

    schedule   which layers run how often, in order: the config (Shape.sources: one layer application a pass)
    seam       what happens to the rows where a pass starts and ends: a technique the layout's `loop` names
    state      what a later pass's layers keep and read: the mixers the layout's `loop` gives the later passes

    "loop": {"block": the seam (models/techniques/seams; none: the rows of a pass go into the next as they are),
             ...the seam's own fields,
             "later": {layer kind: fields of its mixer entry that differ in every pass after the first},
             "requires": {config key: the value the layout computes, where the config states one}}

A pass of a layer is a layer application of its own, with its own KV and windows over weights loaded once, so a loop
needs nothing of the pools, the passes over a prompt (passes.py), the rounds or the prompt cache: they follow layer
applications. A config that loops needs a layout that states a `loop`, and one whose loop has a setting the layout
does not name (Architecture.loop_settings) is refused, since either would run another model.

A seam is a class a technique gives under SEAMS, made as Class(model, spec), over the base Seam: `cross` is called
once ahead of the first layer application of every pass and once after a span's last (Crossing), with the residual's
state and the seam's own tensors, which travel in the state a layer leaves the next (residual.py). Most seams change
one row a token: they give `rows`, and the residual takes the new row (`replace(layers, i, row)`: its state before
layer application i with that running row). One that joins rows inside the layers too gives `join`, and says so
(`joins`): a residual that takes it (its own `joins`) runs the layer's inputs through it."""
from collections import namedtuple

FIELDS = {"block", "later", "requires"}   # the loop's fields that are the core's; the others are its seam's

# Where the rows stand between two layer applications. at: the application that runs next (len(layers): none does);
# left: the pass that ended here, entered: the pass that starts here (None: neither; passes count from 0). Between
# two passes of a span both are given; a span that starts where another ended is crossed twice, the ending first.
Crossing = namedtuple("Crossing", "at left entered")


class Seam:
    """What a seam gives; the base changes nothing."""
    name, tensors, joins = "none", 0, False   # tensors: the tensors it carries between layers (None before it has them)

    def __init__(self, model, spec):
        self.m = model

    def names(self, prefix):
        """The tensors it reads outside the layers (prefix: the decoder's)."""
        return []

    def load(self, prefix):
        pass

    def layer(self, prefix):
        """What it keeps for a checkpoint layer inside a span, loaded once for all its passes."""
        return None

    def carry(self, itemsize):
        """The bytes a token of its own tensors."""
        return self.tensors * self.m.hidden * itemsize

    def rows(self, x, held, crossing, ctx):
        """(the running row after the crossing, the seam's tensors): x [tokens][hidden]. Its result is a tensor of
        its own where it changes the row, and what it keeps of x is a copy: a residual may add into its stream."""
        return x, held

    def cross(self, layers, state, held, crossing, ctx):
        """(the residual's state, the seam's tensors) after the crossing."""
        residual = self.m.residual
        x = residual.row(state)
        found, held = self.rows(x, held, crossing, ctx)
        return (state if found is x else residual.replace(layers, crossing.at, found)), held

    def join(self, layer, i, held, ctx):
        """The joiner of layer application i's inputs (None: they go in as they are): `mixer(rows)` and `ffn(row)`,
        which a residual that `joins` runs a layer's inputs through."""
        return None


class Loop:
    """The loop of a model: its schedule by layer application, its seam and the mixers of its later passes."""

    def __init__(self, model, stated, seams):
        """model: the Shape; stated: the layout's `loop`; seams: {name: class} (blocks.seam_blocks())."""
        spec = dict(stated)
        self.later = {kind: dict(fields) for kind, fields in (spec.get("later") or {}).items()}
        self.spans = model.config.layer_passes
        for key, want in (spec.get("requires") or {}).items():
            found = model.config.get(key)
            if found is not None and found != want:
                raise ValueError(f"model-template: the layout computes a loop whose {key} is {want!r}, and this "
                                 f"checkpoint's is {found!r}")
        named = _strings(spec)
        for key, value in model.config.loop_settings:
            if key not in named:
                raise ValueError(f"model-template: the config states {key} {value!r} of its loop, which the layout's "
                                 "loop does not name: its passes would join another way than the checkpoint's")
        # Each application's (pass, place in its span), None outside the spans; and the crossings ahead of it
        self.passed, self.crossings, self.first, seen = [], {}, [], {}
        for i, source in enumerate(model.sources):
            span = next((s for s in self.spans if s[0] <= source < s[1]), None)
            self.first.append(seen.setdefault(source, i))
            self.passed.append(None if span is None else ((i - self.first[i]) // (span[1] - span[0]),
                                                          source - span[0]))
        for start, end, passes in self.spans:
            at = self.first[start]
            for p in range(passes):
                self.crossings.setdefault(at + p * (end - start), []).append(Crossing(at + p * (end - start),
                                                                                      p - 1 if p else None, p))
            stop = at + passes * (end - start)
            self.crossings.setdefault(stop, []).insert(0, Crossing(stop, passes - 1, None))
        name = spec.get("block")
        if name is not None and name not in seams:
            raise ValueError(f"model-template: no seam {name!r} (seams: {', '.join(sorted(seams)) or 'none mounted'})")
        # The seam as a model that has one crosses it, or None: a pass's rows go into the next as they are
        self.seam = seams[name](model, spec) if name is not None else None
        residual = model.residual
        if self.seam is not None and self.seam.joins and not getattr(residual, "joins", False):
            raise ValueError(f"model-template: the seam {name} joins rows inside the layers, and the {residual.name} "
                             "residual has no place for it (joins)")
        if self.seam is not None and type(self.seam).cross is Seam.cross and not hasattr(residual, "replace"):
            raise ValueError(f"model-template: the seam {name} changes the running row, and the {residual.name} "
                             "residual keeps no single row it could replace (replace)")
        self.kept = {}   # a checkpoint layer inside a span -> what the seam keeps for it (load_layer)

    @property
    def joins(self):
        return self.seam is not None and self.seam.joins

    def looped(self, i):
        """Whether layer application i is a pass of a looped layer."""
        return self.passed[i] is not None

    def fields(self, i, kind, name=None):
        """The mixer fields of layer application i that differ from its layer kind's: a later pass's."""
        if self.passed[i] is None or not self.passed[i][0]:
            return {}
        return self.later.get(name) or self.later.get(kind) or {}

    def load_layer(self, i, source, prefix):
        """The seam's own part of layer application i, loaded once a checkpoint layer."""
        if self.seam is None or self.passed[i] is None:
            return None
        if source not in self.kept:
            self.kept[source] = self.seam.layer(prefix)
        return self.kept[source]


def _strings(value):
    # Every string a JSON value holds, its objects' keys among them.
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        return set(value) | {s for v in value.values() for s in _strings(v)}
    return {s for v in value for s in _strings(v)} if isinstance(value, (list, tuple)) else set()


def problems(spec, seams):
    """What is wrong with a layout's `loop` ([]: nothing)."""
    if not isinstance(spec, dict) or (spec.get("block") is not None and spec["block"] not in seams) or not all(
            isinstance(spec.get(key, {}), dict) for key in ("later", "requires")):
        return [f"loop is {{block, later, requires}}: block the seam between its passes "
                f"({', '.join(sorted(seams)) or 'none mounted'}; none: nothing happens there), later the fields of a "
                "layer kind's mixer that differ after the first pass, requires the config values it computes"]
    if spec.get("block") is None and set(spec) - FIELDS:
        return [f"loop has no seam that reads {', '.join(sorted(set(spec) - FIELDS))}"]
    return [f"loop.later.{kind} gives fields of its mixer" for kind, fields in (spec.get("later") or {}).items()
            if not isinstance(fields, dict)]


def loop_of(model, layout, seams):
    """The Loop of a Shape whose config loops, None for a plain decoder; a looped checkpoint under a layout that
    states no loop is refused."""
    spans = model.config.layer_passes
    if not spans:
        return None
    if layout.get("loop") is None:
        if all(passes == 1 for _, _, passes in spans):
            return None
        raise ValueError(f"model-template: the checkpoint runs layers {list(spans[0][:2])} {spans[0][2]} times, and "
                         "the layout states no loop: what happens between the passes is the family's (loop.py)")
    return Loop(model, layout["loop"], seams)
