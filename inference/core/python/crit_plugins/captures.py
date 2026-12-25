"""Captured graphs of any pass a model plugin runs over fixed buffers: Core's general capture helper, for passes the
round driver (crit_plugins.rounds) and the prompt graphs (crit_plugins.prompt_graphs) do not shape. A model plugin
that decodes its own way (no drafts and no verify, state in a layout of its own with no bind, unbind or commit_round),
a layer group it replays on its own, a step of fixed shape: each is a capture-safe `forward(key)` over buffers at
fixed addresses, and Captures captures one graph per key (a row count, a token bucket, any hashable shape the plugin
names) and replays it.

    captures = Captures(forward, device=device, keys=(1, 2, 4), parts=parts, uses=("projections", "norms"),
                        extra_parts=[my_state])
    captures.prepare()             # at load: capture every key where the selection can (else nothing)
    out = captures.run(rows)       # the key's graph, replayed; the eager forward(key) where it is not captured

Before any capture the selection is checked (capture_problems: every slot of `uses` provides the fact the capture needs,
`rounds:<slot>` by default, and none gives a round_problems() reason of its own). The captures are Core's
(crit_plugins.graphs), as the round driver's, with every part's reset_capture() before each run and after the last, so
what the runs changed is put back. What the helper does not do is the plugin's: naming the key of its largest pass first
(the others fit the buffers it leaves), putting a step's inputs into the fixed
buffers before run(), reading the output (a tensor of the graph's own, overwritten by the next run) after it.

EagerCapture as the `backend` tests a plugin's capture logic (keys, resets, refusals, counts) on a host without CUDA: it
records the pass and replays it by running it again into the captured outputs. A replay of a CUDA graph gives what the
eager forward gives over the same buffers; that only holds on a GPU, where a plugin's tests check it.
"""
from .contracts import called_slots
from .graphs import Capturing, CudaCapture, EagerCapture
from .manifest import PluginError
from .rounds import _method, _own_problems, round_fact


class CapturesRefused(PluginError):
    """A selection whose plugins cannot run inside a captured graph: the plugin runs its pass eagerly."""


def capture_problems(parts, uses=None, fact=round_fact, calls="the captured pass", form="device form"):
    """Why a captured pass over the plugins of `parts` (a factory's parts) cannot be captured, or []: each slot of
    `uses` (the slots the pass calls; by default every filled computing slot) provides fact(slot) (round_fact: the
    rounds:<slot> a plugin's device form provides when it runs inside a captured graph), and each of those plugins that
    has round_problems() (the reasons its configuration keeps it out of a captured graph) gives none. `calls` and
    `form` name the pass and the plugins' form in the reasons."""
    problems = []
    for slot in dict.fromkeys(called_slots(parts, uses)):
        plugin = parts.plugin(slot)
        if plugin is None:
            problems.append(f"no plugin fills {slot}, which {calls} calls")
        elif fact(slot) not in parts.facts(slot):
            problems.append(f"{plugin} in {slot} does not provide {fact(slot)}: its {form} is not known to run inside "
                            "a captured graph")
        else:
            problems += [f"{plugin} in {slot} cannot run inside a captured graph as configured: {reason}"
                         for reason in _own_problems(parts, slot, plugin, prompt=fact(slot).startswith("prompts:"))]
    return problems


class Captures:
    """Captured graphs of forward(key), one per key (the module's docstring). forward: a capture-safe pass over
    buffers at fixed addresses, its output tensors (a tensor, or a tuple, list or dict of them) its own; keys: the
    keys prepare() captures; parts (the model factory's) and uses (the slots forward calls) check the selection's
    facts (capture_problems with `fact`, rounds:<slot> by default), give the placement plugin the captures' memory and
    the loader's call counter the replays; extra_parts: objects whose reset_capture() puts back what a run changed (the
    plugin's own state: its pools, its positions); name: the captures' name in memory pools, plans ("<name>:captures")
    and telemetry; share_pool as crit_plugins.rounds' (None: the engine's pool where it has one; False: each key its
    own); backend: CudaCapture by default, EagerCapture to test the logic without CUDA."""

    def __init__(self, forward, *, device, keys=(), parts=None, uses=None, fact=round_fact, extra_parts=(),
                 name="captures", share_pool=None, backend=None):
        import torch
        if not isinstance(name, str) or not name or ":" in name:
            raise ValueError("a captures' name is a word, with no colon")
        self.torch, self.forward, self.device = torch, forward, torch.device(device)
        self.keys, self.name = list(dict.fromkeys(keys)), name
        self.capturing = Capturing(self.device, name, parts, called_slots(parts, uses), share_pool, CapturesRefused,
                                   backend)
        found = {}
        for part in extra_parts:
            if part is not None:
                found.setdefault(id(part), part)
        self.parts = list(found.values())
        self._checked = (parts, uses, fact)
        self.problems = self._problems()
        self.graphs = {}   # key -> its Captured (graph, output, the slots it calls, the bytes it took)
        self.counts = {"replays": 0, "eager": 0}

    def _problems(self):
        parts, uses, fact = self._checked
        return [] if parts is None else capture_problems(parts, uses, fact)

    # Running ----------------------------------------------------------------------------------------------------------

    def captured(self, key):
        return key in self.graphs

    def run(self, key):
        """The pass of `key`: its graph replayed (its output tensors, the graph's own: read or copy them before the
        next run), or the eager forward(key) where the key is not captured. A replay counts as a call of every slot
        its capture called while Core's loader counts them."""
        if key not in self.graphs:
            self.counts["eager"] += 1
            return self.forward(key)
        found = self.graphs[key]
        found.graph.replay()
        self.capturing.replayed(found.slots)
        self.counts["replays"] += 1
        return found.output

    def telemetry(self):
        """Replays and eager runs so far, the keys captured and the device bytes their captures took."""
        return {"captures": {self.name: {**self.counts, "keys": [repr(k) for k in self.graphs],
                                         "captured_bytes": self.captured_bytes}}}

    # Capturing --------------------------------------------------------------------------------------------------------

    def prepare(self, keys=None):
        """Capture each key (default the driver's keys) where the selection can (a capturable device, no problems);
        returns the keys captured."""
        self.problems = self._problems()
        if self.problems or not self.capturing.backend.capturable(self.device):
            return []
        for key in (self.keys if keys is None else keys):
            if key not in self.graphs:
                self.capture(key)
        return [key for key in self.graphs]

    def capture(self, key):
        """Capture the pass of `key` (crit_plugins.graphs.Capturing), every part's reset_capture() before each run and
        after the last, so the parts' state is what it was. Refuses (CapturesRefused) a selection with problems."""
        self.problems = self._problems()
        if self.problems:
            raise CapturesRefused(f"the {self.name} cannot be captured: " + "; ".join(self.problems))
        if not self.capturing.backend.capturable(self.device):
            raise ValueError(f"{self.device} has no captured graphs")
        if key not in self.graphs:
            self.graphs[key] = self.capturing.capture(repr(key), lambda: self.forward(key), self._reset)
            self._reset()
        return self.graphs[key].graph

    @property
    def captured_bytes(self):
        return self.capturing.bytes

    def _reset(self):
        for part in self.parts:
            reset = _method(part, "reset_capture")
            if reset is not None:
                reset()


__all__ = ["Captures", "CapturesRefused", "CudaCapture", "EagerCapture", "capture_problems"]
