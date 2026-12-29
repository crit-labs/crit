"""Short prompt chunks as captured graphs: Core's driver a model plugin runs a sequence's prompt chunk through, so that
the chunk's whole forward (every layer's plugin calls) is one graph replay instead of each kernel's launch and the
Python around it.

A chunk of N tokens runs in the smallest captured bucket of at least N tokens (BUCKETS by default, the model's to
choose): its real tokens first, then padding that changes no state, in a crit_plugins.device.PromptBatch at fixed
addresses. The model gives the chunk's forward(batch) -> its output (the last real token's logits, say; a tensor, or
several in a tuple or list: every one stays at its address and the next run overwrites it), the same
prompt arithmetic its eager path runs over its plugins, and every plugin it calls provides prompts:<slot>
(DEVICE_EXTENSIONS): its prompt form reads the batch's device tensors only and its padding writes nothing a sequence
keeps. Pools stage the chunk's sequence into their fixed buffers before each replay (stage_prompt) and settle it
after (commit_prompt). Each bucket is captured once at load (crit_plugins.graphs), the largest first, and the memory the
captures take is planned through the placement plugin (the entry "prompts:captures").

Core chooses the bucket by the chunk's length alone, never by a time: the smallest captured bucket that holds it. A
replay computes the padded chunk, whose bits need not be the unpadded eager path's (below), so the length must decide
which arithmetic a chunk runs, in every process alike. A chunk past the largest bucket, a selection whose plugins
cannot run inside a captured graph (prompt_problems: a slot's plugin lacks prompts:<slot>, or its round_problems()
gives a reason) and a host device run the eager path; a model that wants its prompt chunks eager captures no buckets.

The output equals the eager prompt path's over the same padded batch exactly (the same plugins' calls, replayed); it
equals the unpadded eager path's where every plugin's prompt form is row-invariant (a row's result independent of the
rows beside it and of the token count), which plugins promise per slot.
"""
from .captures import capture_problems
from .device import PromptBatch
from .contracts import called_slots
from .graphs import Capturing
from .manifest import PluginError
from .rounds import _method

BUCKETS = (16, 64, 128, 512)
# The buckets of a prefill chunk where the model leaves them to Core (buckets_of): each twice the one before and half a step
# between from 512 up, so a long prompt's last chunk carries little padding.
STEPS = (64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096)
PHASE = "prefill"
IDENTITY = ("prompt-graphs",)
# The slots only decoding calls: a prompt chunk's forward never does.
DECODE_SLOTS = ("sampler", "drafter", "verifier")


class PromptsRefused(PluginError):
    """A selection whose plugins cannot run a prompt chunk inside a captured graph: the model runs it eagerly."""


def buckets_of(asked, chunk):
    """The token counts a model captures for prompt chunks of up to `chunk` tokens, from its option: comma-separated
    counts, none for an empty one, and for "auto" Core's: STEPS below the chunk and the chunk itself, where the engine
    asks its prompt rows no more than repeatable (a padded chunk's rows may round otherwise than the eager chunk's)."""
    if str(asked).strip() != "auto":
        return [int(b) for b in str(asked).split(",") if b.strip()]
    from .kernels import asks
    if asks("prompt") not in (None, "repeatable"):
        return []
    return [b for b in STEPS if b < chunk] + [int(chunk)]


def prompt_fact(slot):
    """The fact a slot's plugin provides when its prompt form runs inside a captured prompt chunk."""
    return "prompts:" + slot


def prompt_problems(parts, uses=None):
    """Why a prompt chunk over the plugins of `parts` (a factory's parts) cannot be captured, or []: each slot of `uses`
    (the slots the model's prompt forward calls; by default every filled computing slot but the decoding ones) provides
    prompts:<slot>, and each of those plugins that has round_problems() (the reasons its configuration keeps it out of
    a captured graph) gives none."""
    return capture_problems(parts, called_slots(parts, uses, DECODE_SLOTS), prompt_fact, "the prompt chunk",
                            "prompt form")


class PromptGraphs:
    """Captured prompt chunks for a model plugin (the module's docstring). forward(batch) -> its output: the chunk's
    forward over a PromptBatch, capture-safe, its output at fixed addresses (the last real token's row, batch.last_t);
    buckets: the token counts captured; pools and extra_parts: the objects that stage and settle a chunk's sequence
    (stage_prompt(batch) before, commit_prompt(batch) after each run) and put back what a capture's runs changed
    (reset_capture()); parts (the model factory's) and uses (the slots forward calls) check the selection's prompt facts
    (prompt_problems) and give the placement plugin the captures' memory. share_pool: the buckets share one graph memory pool, the engine's where Core's loader
    assembled the engine (its rounds capture into it too: crit_plugins.rounds' rule for the plugins holds), else
    one of the driver's own; None (the default) shares where the engine has a pool, False gives each bucket its
    own. history: the ids of the sequence before a chunk that the batch carries (PromptBatch's history: run()'s
    `before`), for a forward that reads each token's ids with the ones before it. next_pools: the pools of a draft
    layer, which writes a prompt position's rows from the token after it: the driver keeps a second batch, `next`, of the
    same bucket and frontier whose tokens are the ones after the chunk's (as many as run() was given), which stages and
    settles these pools and which the forward reads for them; None: no such batch. needs: the most device bytes a chunk
    of so many rows takes (crit_plugins.steps.StepBudget.bytes), by which a capture made once the engine serves
    (crit_plugins.rounds.captures "background") leaves the device's step arena and headroom free (capture)."""

    def __init__(self, forward, *, device, buckets=BUCKETS, parts=None, uses=None, pools=(), extra_parts=(),
                 share_pool=None, history=0, next_pools=None, needs=None):
        import torch
        self.torch, self.forward, self.device = torch, forward, torch.device(device)
        buckets = sorted({int(b) for b in buckets})
        if not buckets or buckets[0] < 1:
            raise ValueError("prompt buckets are token counts of one or more")
        self.buckets, self.needs = buckets, needs
        self.batch = PromptBatch(buckets[-1], self.device, history=history)
        self.next = None if next_pools is None else PromptBatch(buckets[-1], self.device)
        found, after = {}, {}
        for part in (*pools, *extra_parts):
            if part is not None:
                found.setdefault(id(part), part)
        for part in next_pools or ():
            after.setdefault(id(part), part)
        self.parts, self.next_parts = list(found.values()), list(after.values())
        self._checked = (parts, uses)
        self.problems = self._problems()
        self._record()
        self.graphs = {}      # bucket -> its Captured (graph, output, the slots it calls, the bytes it took)
        self.capturing = Capturing(self.device, "prompts", parts, called_slots(parts, uses, DECODE_SLOTS), share_pool,
                                   PromptsRefused)
        self.counts = {"graph_chunks": 0, "eager_chunks": 0, "tokens": 0, "padding": 0}

    def _problems(self):
        parts, uses = self._checked
        return [] if parts is None else prompt_problems(parts, uses)

    # Choosing ---------------------------------------------------------------------------------------------------------

    def bucket_for(self, count):
        """The smallest captured bucket of at least `count` tokens, or None."""
        return next((b for b in self.buckets if b >= count and b in self.graphs), None)

    def choose(self, count):
        """The bucket a chunk of `count` tokens runs in, or None for the model's eager path: the smallest captured
        bucket that holds the chunk, where the selection's plugins run inside a captured graph."""
        if self.problems or not 1 <= count:
            return None
        return self.bucket_for(count)

    # Running ----------------------------------------------------------------------------------------------------------

    def run(self, sequence, frontier, tokens, before=(), after=None):
        """The chunk `tokens` of `sequence` from position `frontier` as a captured graph: its output (the graph's
        own, overwritten by the next run: read or copy it first), or None when it runs on the model's eager path
        instead (choose). Every part stages the sequence before the replay and settles it after. While Core's loader
        counts the calls each slot gets (parts.observer), the replay counts as a call of every slot its capture
        called. before: the sequence's ids ahead of the chunk, for a batch with a history; after: the id that follows
        the chunk where the sequence has one yet (its prompt goes on), for a driver with a `next` batch."""
        bucket = self.choose(len(tokens))
        if bucket is None:
            self.counts["eager_chunks"] += 1
            return None
        found = self.graphs[bucket]
        self._stage(bucket, sequence, frontier, tokens, derive=False, before=before, after=after)   # the graph derives
        found.graph.replay()
        self.capturing.replayed(found.slots)
        self._settle()
        self.counts["graph_chunks"] += 1
        self.counts["tokens"] += len(tokens)
        self.counts["padding"] += bucket - len(tokens)
        return found.output

    def run_eager(self, sequence, frontier, tokens, bucket, before=(), after=None):
        """The same padded chunk run eagerly (the plugins' calls the graph replays, made one by one): what run() gives
        for it, for tests and for a device without graphs."""
        self._stage(bucket, sequence, frontier, tokens, before=before, after=after)
        output = self.forward(self.batch)
        self._settle()
        return output

    def _staged(self):
        """[(batch, the parts it stages and settles)]: the chunk's, then its following tokens'."""
        return [(self.batch, self.parts)] + ([] if self.next is None else [(self.next, self.next_parts)])

    def _stage(self, bucket, sequence, frontier, tokens, derive=True, before=(), after=None):
        self.batch.fill(bucket, sequence, frontier, tokens, derive=derive, before=before)
        if self.next is not None:
            self.next.fill(bucket, sequence, frontier, list(tokens[1:]) + ([] if after is None else [after]),
                           derive=derive)
        for batch, parts in self._staged():
            for part in parts:
                stage = _method(part, "stage_prompt")
                if stage is not None:
                    stage(batch)

    def _settle(self):
        for batch, parts in self._staged():
            for part in parts:
                commit = _method(part, "commit_prompt")
                if commit is not None:
                    commit(batch)

    def telemetry(self):
        """Chunks run as graphs and eagerly, and the real and padding tokens the graphs ran (host counters)."""
        return {"prompt_graphs": {**self.counts, "buckets": sorted(self.graphs)}}

    # Capturing --------------------------------------------------------------------------------------------------------

    def _record(self):
        """On a GPU, a selection with prompt_problems runs its chunks through the model's step(): a fallback, recorded
        with the problems (crit_plugins.policy.record_plain_steps)."""
        if self.problems and self.device.type == "cuda":
            from .policy import record_plain_steps
            record_plain_steps("prompts", self.problems)

    def prepare(self):
        """Capture every bucket where the selection can (a GPU, no prompt_problems); returns the buckets captured."""
        self.problems = self._problems()
        self._record()
        if self.problems or self.device.type != "cuda":
            return []
        for bucket in reversed(self.buckets):   # the largest pass first (crit_plugins.graphs)
            if bucket not in self.graphs:
                self.capture(bucket)
        return sorted(self.graphs)

    def capture(self, bucket):
        """Capture the chunk of `bucket` tokens (crit_plugins.graphs.Capturing): the batch's derive() and the forward,
        every run around the capture over padding alone, which changes no state. A graph keeps its memory for good:
        once Core has sized the step arena, one that would take the arena's or the headroom's bytes is refused
        (PromptsRefused; the chunk then runs eager, in the arena), or the engine's next large step would find none."""
        self.problems = self._problems()
        if self.problems:
            raise PromptsRefused("the prompt chunk cannot be captured: " + "; ".join(self.problems))
        if self.device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA device")
        if bucket not in self.buckets:
            raise ValueError(f"{bucket} is none of the buckets {self.buckets}")
        self._leave_the_arena(bucket)

        def padding():
            self._reset()
            self._stage(bucket, None, 0, [], derive=False)

        def chunk():
            batches = [batch for batch, _ in self._staged()]
            for batch in batches:
                batch.derive()
            output = self.forward(self.batch)
            for batch in batches:
                batch.release()
            return output
        found = self.graphs[bucket] = self.capturing.capture(f"{bucket} tokens", chunk, padding)
        self._reset()
        return found.graph

    def _leave_the_arena(self, bucket):
        from .memory import of
        memory = of(self.device)
        if self.needs is None or not memory.arena:   # the load's own captures, before the arena is sized
            return
        needs = int(self.needs(bucket))
        memory.need(needs)
        free, kept = memory.free(release=True), memory.keeps()
        if free is not None and free - needs < kept:
            raise PromptsRefused(f"a captured {bucket}-token prompt chunk takes up to {needs / 2**20:,.0f} MiB for good, "
                                 f"and of the {free / 2**20:,.0f} MiB free the engine's steps and the headroom need "
                                 f"{kept / 2**20:,.0f} MiB")

    @property
    def captured_bytes(self):
        return self.capturing.bytes

    def _reset(self):
        for part in (*self.parts, *self.next_parts):
            reset = _method(part, "reset_capture")
            if reset is not None:
                reset()


__all__ = ["BUCKETS", "buckets_of", "PromptGraphs", "PromptsRefused", "prompt_fact", "prompt_problems"]
