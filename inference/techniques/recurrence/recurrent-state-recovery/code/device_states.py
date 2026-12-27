"""The gated-delta recurrence of many sequences on a device, with the causal convolution before it and the device
commit of a speculative round's accepted prefix: the recurrence slot's device form (crit_plugins.device), in torch, over
crit's kernel recurrent-scans where it builds for the GPU.

Each token decays the state (exp(log_decay) per value head), takes the beta-weighted delta of its value against the
state's prediction for its key, and reads the result with its query: reference.py's formula over [heads][keys][values]
FP32 states, keys and queries L2-normalized (x / sqrt(sum x^2 + epsilon)) when the geometry says so. Value head h reads
key head h // (heads / key_heads), so a model passes grouped keys and queries as they come out of its projections.

A StatePool keeps, per layer and sequence, the live state, and for rows of up to `widest + 1` tokens (decode tokens,
verify windows) a stash of each token's normalized key, decay and delta; with `conv` the window of the last kernel - 1
inputs of a causal depthwise convolution and a stash of the row's inputs. A row reads its sequence's live state and
window and writes neither: its stash says what it would add, and a commit picks how much of it to keep.

- step() rows (host-driven): accept(sequence, count) records the count, which the sequence's next row (or a flush)
  applies from the stash on the device (deferred commit, recurrent-state-recovery's Strategy C); a row of more tokens
  (a prompt chunk) keeps its final state and window, which accept(sequence, its tokens) makes live (0 drops them).
- captured rounds (crit_plugins.device.RoundBatch): bind(slot, sequence) points round slot `slot` at the sequence in
  a device table the round reads, and commit_round(view) keeps each row's first view.n_emitted columns on the device,
  by the pool's commit strategy: "deferred" records the count (the next row applies it), "checkpoints" has the row write
  the state before and after every column and selects one, "recompute" has the row keep its start state and replays the
  stashed prefix into the live state. The window is always deferred. A commit can run again with a smaller count before
  the sequence's next row (a host truncation), and before a flush: flush(), state(), window() and fork() apply a
  deferred commit, which makes it final (checkpoints and recompute stay rerunnable until the next round). A round row
  of an unbound slot reads and writes no sequence and outputs zeros.
- captured prompt chunks (crit_plugins.device.PromptBatch, prompts:recurrence): stage_prompt(batch) puts the chunk's
  sequence and length in fixed device rows before each replay; the chunk continues the live state and window in place
  (its real tokens only; the padding takes no step and outputs zeros) and commit_prompt(batch) settles it after, with
  no accept. Padding alone (a capture's runs) changes no sequence.
- the prompt cache's host and disk tiers (crit_plugins.prompt_tiers.PromptTiers): tier_views(sequence) gives a
  sequence's committed state and windows as device views (a flush first; in the chunk form the boundary and the
  chunk's held tokens), which the tiers copy out of a kept place and into an opened sequence of a pool of the same
  export_identity(), so a recurrent model's kept places leave the device and come back with their bits.

The arithmetic (the column scan with its stash, checkpoints and replay; the convolution) is recurrent-scans' pool rows
when the plugin found the kernel (crit_plugins.kernels.load_kernel), and this module's torch formula otherwise; the
commit's bookkeeping (counts, the checkpoint select) is torch's here in both cases. Prompt rows up to the pool's
scan_rows tokens run the scan with the step's decode rows (one launch a layer); longer ones fla's chunked kernel or
recurrent-scans' chunked prefill (on tensor cores or in FP32, the pool's prefill), by the plugin's choice. The scan and a chunked kernel give other bits, so
which one a prompt row runs follows from its length and the configuration only, never from a timing: the pool's
scan_rows (an eager call) and scan_rows_captured (inside a captured graph) are the plugin's exact_rows option, the same
value for both (DEFAULT_EXACT_ROWS when a pool is made without a plugin). scan_rows() measures where a chunked kernel
overtakes the scan on a shape and device, to recommend a value for the configuration; nothing calls it at load. fla's
chunked kernel runs on stated tiles too (FLA_TILES): fla autotunes its Triton kernels by timing, and some of their tiles
give other bits, so every kernel on its path is pinned to one. Every
operation on rows and commits takes fixed shapes from the batch and reads sequences through device tensors, so a
captured round replays it; a step's row tables reach the device by asynchronous copies from pinned host memory.
"""

import heapq
import itertools
import math
import time

from crit_plugins.arithmetic import ALONE, CALL, kept
from crit_plugins.device import PREFILL, StepBatch, capturing

STASH, CHECKPOINTS, RECOMPUTE, FINAL, FLUSH = 0, 1, 2, 3, 4   # recurrent-scans' row kinds
REPLAY, FLUSH_PENDING = 2, 3                                  # and its replay modes
COMMITS = ("deferred", "checkpoints", "recompute")
ROUND_KINDS = {"deferred": STASH, "checkpoints": CHECKPOINTS, "recompute": RECOMPUTE}
META = 5                                                      # a row table's columns: first, tokens, sequence, kind, slot
UPLOADS = 4                                                   # pinned host tables in flight
# Prompt rows of up to this many tokens run the scan where neither the plugin nor the caller states a value: 512, the
# largest of crit_plugins.prompt_graphs' default buckets, so every captured bucket and every eager chunk of up to 512
# tokens has the bits of decoding its tokens one by one, and a chunk of a longer prompt cut at 1,024 tokens or more runs
# the chunked kernel like the full chunks before it whenever it is longer than 512 tokens. On an RTX 5090 the scan
# stays the cheaper path in an eager call up to 860-1,190 tokens over the gated-delta shapes measured (host launches
# included) and in GPU time up to 106-246 (scan_rows()).
DEFAULT_EXACT_ROWS = 512


def conv_shape(conv):
    """(channels, kernel, dilation) of a pool's conv argument: (channels, kernel) or (channels, kernel, dilation)."""
    found = tuple(int(x) for x in conv)
    if len(found) not in (2, 3):
        raise ValueError("conv is (channels, kernel) or (channels, kernel, dilation)")
    channels, width, dilation = (*found, 1) if len(found) == 2 else found
    if channels < 1 or not 2 <= width <= 8 or dilation < 1:
        raise ValueError("conv is (channels, kernel[, dilation]): one channel or more, a kernel of 2 to 8 inputs, a "
                         "dilation of 1 or more")
    return channels, width, dilation


class StatePool:
    """Every sequence's recurrent state per layer (module docstring). layers: the layer ids; heads: value heads, each a
    [keys][values] state; key_heads: heads of the queries and keys (heads by default); sequences: open at once; widest:
    the widest verify window's drafts (rows of up to widest + 1 tokens commit any prefix); conv: (channels, kernel) or
    (channels, kernel, dilation) for the causal convolution (its window: the last (kernel - 1) * dilation inputs of each
    channel), or None; rows: round slots (sequences by default; given for the checkpoints and recompute
    strategies, which keep a state per slot); commit: a round's strategy; kernels: recurrent-scans' module, or None for
    the torch formula. elastic: the states in a paged range of the device's memory (crit_plugins.memory, listed
    there as owner/states): a sequence's state of every layer is backed when the sequence opens, the device's
    givers (an expert cache) making room first, and goes back once the sequences past it closed (one sequence's
    room kept, with none open the room past sequence 0), so a pool sized for every sequence an engine may serve at
    once takes device memory for those that are open; sequence 0, which a padding prompt chunk reads and writes
    back, and the spare sequence stay backed.
    Where the driver has no virtual memory API the pool is one allocation as before.
    decay_keys: each token's decay is a vector over the state's key rows ([tokens][heads][keys] log decays, a
    channel-wise forget gate) instead of one value a head: the state's rows decay each by its own
    factor before the delta rule reads them. Such a pool runs the torch formula (recurrent-scans' rows decay per head)
    and its long prompt rows the chunked form in torch (chunked_kind "kda"); its stash keeps each token's decay
    vector."""

    def __init__(self, layers, heads, keys, values, device, sequences=None, widest=0, conv=None, key_heads=None,
                 rows=None, commit="deferred", kernels=None, elastic=False, owner="recurrent-state-recovery",
                 decay_keys=False):
        import torch
        if commit not in COMMITS:
            raise ValueError(f"commit is one of {', '.join(COMMITS)}, not {commit!r}")
        if commit != "deferred" and rows is None:
            raise ValueError(f"the {commit} commit keeps a state per round slot: give the round's rows")
        key_heads = heads if key_heads is None else int(key_heads)
        if heads < 1 or keys < 1 or values < 1 or key_heads < 1 or heads % key_heads:
            raise ValueError("a state of keys x values per value head, value heads a multiple of key heads")
        if widest < 0:
            raise ValueError("widest is the drafts of the widest verify window: zero or more")
        self.torch = torch
        self.layers = {layer: i for i, layer in enumerate(layers)}
        self.heads, self.key_heads, self.keys, self.values = heads, key_heads, keys, values
        self.device = torch.device(device)
        self.sequences = 64 if sequences is None else int(sequences)
        self.widest, self.capacity, self.commit = int(widest), int(widest) + 1, commit
        self.decay_keys = bool(decay_keys)
        self.kernels = kernels if self.device.type == "cuda" and not self.decay_keys else None
        self.round_rows = self.sequences if rows is None else int(rows)
        count, n = len(self.layers), self.sequences
        # The spare sequence (index n) where the round rows of unbound slots write: the counts' always (the commit
        # scatters them), the states' where the commit scatters them too (checkpoints) or the torch formula runs a row.
        spare = int(self.kernels is None)
        self.spare = n
        f32 = dict(dtype=torch.float32, device=self.device)
        i32 = dict(dtype=torch.int32, device=self.device)
        if self.kernels is not None:   # the kernel's layout: per-block counts and parities, a two-half stash
            self.blocks = self.kernels.pool_blocks(heads, values)
            self.half = self.kernels.pool_half_floats(key_heads, heads, keys, values, self.capacity)
            halves, conv_blocks = 2, self.kernels.pool_conv_blocks(int(conv[0])) if conv else 0
        else:                          # the torch formula's: one count, one half
            self.blocks = 1
            self.half = self.capacity * (key_heads * keys + heads * (keys if self.decay_keys else 1) + heads * values)
            halves, conv_blocks = 1, 1
        slots, unit = n + max(spare, int(commit == "checkpoints")), heads * keys * values * 4
        self.channels = self.width = self.span = 0
        self.dilation = 1
        if conv is not None:
            self.channels, self.width, self.dilation = conv_shape(conv)
            self.span = (self.width - 1) * self.dilation   # the window: each channel's last span inputs, oldest first
        channels = self.channels
        # What a sequence keeps beside its states, per layer: the stash, and with a convolution its window and the
        # convolution's stash. With the kernels (which reach an entry by the tensors' strides) an elastic pool keeps
        # each sequence's layers together and backs them with its states.
        beside = {"stash": (halves * self.half,)}
        if conv is not None:
            beside.update(windows=(channels, self.span), conv_stash=(self.capacity, channels))
        floats = {name: math.prod(shape) for name, shape in beside.items()}
        self.elastic, paged = None, {}
        if elastic and self.device.type == "cuda":
            from crit_plugins.memory import of
            memory = of(self.device)
            if memory.elastic_ranges:   # a plane a layer: [slots] states of `unit` bytes, the open sequences' backed
                planes = [(layer * slots * unit, unit, n) for layer in range(count)]
                kept = [(layer * slots * unit + n * unit, (layer + 1) * slots * unit) for layer in range(count)
                        if slots > n]
                end = count * slots * unit
                if self.kernels is not None:   # then a plane a kind: [sequences] of its [layers] entries
                    for name, entry in floats.items():
                        paged[name] = end
                        planes.append((end, count * entry * 4, n))
                        end += n * count * entry * 4
                self.elastic = memory.paged(owner, "states", end, planes, kept)
                if not self.elastic.back(1):
                    raise MemoryError("the device has no memory for one sequence's recurrent state")
        if self.elastic is not None:
            self.states = self.elastic.tensor[:count * slots * unit].view(torch.float32).view(
                count, slots, heads, keys, values)
        else:
            self.states = torch.zeros(count, slots, heads, keys, values, **f32)

        def kept_beside(name):   # [layers][sequences][...]: its own tensor, or the view of the paged plane
            if name not in paged:
                return torch.zeros(count, n + spare, *beside[name], **f32)
            first = paged[name]
            plane = self.elastic.tensor[first:first + n * count * floats[name] * 4].view(torch.float32)
            return plane.view(n, count, *beside[name]).transpose(0, 1)
        self.stash = kept_beside("stash")
        self.control = torch.zeros(count, n + 1, 2 * self.blocks, **i32)
        if conv is not None:
            width = self.width
            self.windows = kept_beside("windows")
            self.conv_stash = kept_beside("conv_stash")
            self.conv_pending = torch.zeros(count, n + 1, conv_blocks, **i32)
            self._conv_none = (torch.zeros(0, channels, **f32), torch.zeros(0, channels, **f32),
                               torch.zeros(channels, width, **f32))
        self.table = torch.full((self.round_rows,), -1, **i32)
        # The commit's own tables, kept beside the table so a captured commit launches no conversions: each round
        # slot's sequence as an index (the spare sequence where none is bound), the rows' counts as the kernels and
        # the counts' scatter take them (int32), and the bounds a count is clamped to (0 .. columns, as tensors: a
        # clamp of tensor bounds writes another dtype in its one launch).
        self.targets = torch.full((self.round_rows,), self.spare, dtype=torch.int64, device=self.device)
        self._counts = torch.zeros(self.round_rows, **i32)
        self._bounds = torch.arange(self.capacity + 1, dtype=torch.int64, device=self.device)
        self.slot_ids = torch.arange(self.round_rows, dtype=torch.int64, device=self.device)
        size = heads * keys * values
        self.checkpoints = (torch.zeros(count, self.round_rows, self.capacity + 1, size, **f32)
                            if commit == "checkpoints" else None)
        self.starts = torch.zeros(count, self.round_rows, size, **f32) if commit == "recompute" else None
        self.free = list(range(n))   # a heap: the lowest free sequence first, so the open ones stay at the front
        self.index, self.bound = {}, {}
        self.last = {}            # sequence -> (tokens of its last row, prompt row) since its last accept
        self.finals, self.final_windows = {}, {}   # sequence -> {layer index: state / window after its prompt row}
        self.final_units = {}     # sequence -> the free pool unit that holds its prompt row's final states till accept
        self._plans = None        # the last StepBatch's plan (the same for every layer of a step)
        # Prompt rows up to this many tokens run the scan (forward): in an eager call, and inside a captured graph. The
        # plugin that makes the pool sets both from its exact_rows option; never measured here.
        self.scan_rows = self.scan_rows_captured = DEFAULT_EXACT_ROWS
        # Whether every prompt row runs the pairs' kernel where that is the chunked one, whatever its length (crossover();
        # the plugin's exact_rows -1).
        self.pairs_always = False
        # recurrent-scans' chunked prefill for prompt rows past scan_rows: "fp32" (its two-pass prefill in FP32,
        # structure delta-prefill-rb), "tensor_pairs" (structure delta-prompt-pairs: BF16 rows on tensor cores, every
        # FP32 operand in two BF16 parts) or "tensor_cores" (structure delta-prefill-tc: FP16 operands, FP32 accumulation
        # and state), the plugin's prefill option.
        self.prefill = "fp32"
        # recurrent-scans' structure for the pool rows: pool-delta (False) or pool-delta-pipe (True: the same bits on
        # another schedule, staged state tiles), the plugin's scan option.
        self.pipelined = False
        # The prompt chunk stage_prompt put in the pool's fixed buffers (a captured chunk reads them): its row table
        # (the scan's, kind FINAL, writing the final state and window over the live ones), its flush row (the pending
        # count applied, before a chunked kernel), its sequence's index (padding alone: the spare sequence where the
        # pool keeps one, else sequence 0, which is then written its own values) and whether one is staged.
        self.prompt_meta = torch.tensor([[0, 0, -1, FINAL, -1]], dtype=torch.int32, device=self.device)
        self.prompt_flush = torch.tensor([[0, 0, -1, FLUSH, -1]], dtype=torch.int32, device=self.device)
        self.prompt_index = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.prompt_real = torch.zeros(1, dtype=torch.bool, device=self.device)
        self.prompt_sequence = None
        self._uploads, self._upload = [None] * UPLOADS, 0   # pinned host tables and the copy event of each
        # The chunk-aligned exact form (chunk_states.ChunkState, the plugin's decode option chunk), or None: the scan.
        self.chunk = None

    # -- sequences ------------------------------------------------------------------------------------------------------
    def open(self, sequence):
        if sequence in self.index:
            raise ValueError(f"sequence {sequence!r} is open already")
        if not self.free:
            raise MemoryError(f"the state pool's {self.sequences} sequences are all open")
        held = set(self.final_units.values())   # units a prompt row's final states wait in: not this sequence's
        skipped = []
        while self.free and self.free[0] in held:
            skipped.append(heapq.heappop(self.free))
        i = heapq.heappop(self.free) if self.free else None
        for unit in skipped:
            heapq.heappush(self.free, unit)
        if i is None:
            raise MemoryError(f"the state pool's {self.sequences} sequences are open or hold a prompt row's states")
        if self.elastic is not None and not self.elastic.back(i + 1):   # the givers of the device make room first
            heapq.heappush(self.free, i)
            raise MemoryError(f"the device has no memory to back sequence {i + 1} of the state pool")
        self.index[sequence] = i
        self.states[:, i].zero_()
        self.control[:, i].zero_()
        if self.chunk is not None:
            self.chunk.open(i)
        if self.channels:
            self.windows[:, i].zero_()
            self.conv_pending[:, i].zero_()

    def discard(self):
        """The pool is over (its engine closes): an elastic pool's range goes back to the device now. The device's
        registry of ranges (crit_plugins.memory.DeviceMemory.ranges) holds a range until it is closed, so without this
        the pool's backed states would outlive the engine and an engine opened next in the process would start with
        less free device memory. Nothing reads the pool afterwards."""
        elastic, self.elastic = self.elastic, None
        if elastic is not None:
            elastic.close()

    def close(self, sequence):
        i = self.index.pop(sequence, None)
        if i is None:
            return
        for slot in [s for s, held in self.bound.items() if held == sequence]:
            self.unbind(slot)
        heapq.heappush(self.free, i)
        for held in (self.last, self.finals, self.final_windows, self.final_units):
            held.pop(sequence, None)
        if self.elastic is not None:   # what lies past the highest open sequence goes back, one sequence's room kept
            # A free unit that holds another sequence's prompt row's final states till its accept (final_units)
            # stays backed: its accept copies them from there. With no sequence open the room kept is the one past
            # sequence 0 (default 0), which stays backed for the padding chunk: the next sequence opens in sequence 0
            # and its prompt row keeps its final states in that room, so requests that come one after another map
            # and unmap nothing.
            self.elastic.trim(max([*self.index.values(), *self.final_units.values()], default=0) + 2)

    def fork(self, sequence, new):
        """A new sequence with the sequence's committed state and window (a flush first)."""
        self.flush(sequence)
        source = self._index(sequence)
        self.open(new)
        target = self.index[new]
        self.states[:, target].copy_(self.states[:, source])
        if self.chunk is not None:
            self.chunk.fork(source, target)
        if self.channels:
            self.windows[:, target].copy_(self.windows[:, source])

    # -- host and disk tiers (crit_plugins.prompt_tiers.PromptTiers) ----------------------------------------------------
    def export_identity(self):
        """The storage format of what tier_views() gives: a copy restores only into a pool of the same one."""
        form = "chunk" if self.chunk is not None else "live"
        return (f"states:{len(self.layers)}:{self.heads}:{self.key_heads}:{self.keys}:{self.values}:{self.channels}:"
                f"{self.width}:{self.dilation}:{form}")

    def tier_views(self, sequence):
        """The sequence's committed state as device views, in one order for every sequence (a flush first): every
        layer's states, its convolution windows, and in the chunk form the boundary is the states and the chunk's
        held tokens follow (their count and the buffers' rows of them, the whole room), so a restored sequence keeps
        its 64-aligned chunks and its bits. The tiers copy them out of a kept place and into an opened sequence."""
        self.flush(sequence)
        i = self._index(sequence)
        views = [self.states[:, i]]
        if self.channels:
            views.append(self.windows[:, i])
        if self.chunk is not None:
            views += self.chunk.views(i)
        return views

    def state(self, layer, sequence):
        """The sequence's committed state of a layer: [heads][keys][values] (a flush first). In the chunk form a new
        tensor: the chunk's prefill over the held tokens from the boundary."""
        self.flush(sequence)
        if self.chunk is not None:
            return self.chunk.live_state(self.layers[layer], self._index(sequence), 1.0)
        return self.states[self.layers[layer], self._index(sequence)]

    def window(self, layer, sequence):
        """The sequence's committed convolution window of a layer: [channels][kernel - 1], oldest input first (a flush
        first)."""
        self.flush(sequence)
        return self.windows[self.layers[layer], self._index(sequence)]

    def accept(self, sequence, count):
        """Commit the first `count` tokens of the sequence's row in the last step, every layer (and window): any prefix
        of a row of up to widest + 1 tokens, all or none of a longer one."""
        tokens, prompt = self.last.pop(sequence, (0, False))
        finals, windows = self.finals.pop(sequence, {}), self.final_windows.pop(sequence, {})
        self.final_units.pop(sequence, None)
        if count == 0:
            if self.chunk is not None:
                self.chunk.drop_prompt(sequence)
            return
        i = self._index(sequence)
        if prompt:
            if count != tokens:
                raise ValueError(f"a prompt row of {tokens} tokens keeps its final state only, not {count}")
            if self.chunk is not None:
                self.chunk.accept_prompt(sequence, i)
            for li, final in finals.items():
                self.states[li, i].copy_(final)
            for li, window in windows.items():
                self.windows[li, i].copy_(window)
            return
        if not 0 < count <= tokens:
            raise ValueError(f"the sequence's last row held {tokens} tokens, not {count}")
        if self.chunk is not None:
            torch = self.torch
            self.chunk.commit(torch.tensor([i], device=self.device), torch.tensor([count], device=self.device))
        else:
            self.control[:, i, :self.blocks].fill_(count)
        if self.channels:
            self.conv_pending[:, i].fill_(count)

    def flush(self, sequence=None):
        """Apply the pending commit of the sequence (every open one by default) to its live state and window. A
        deferred commit is final from here: commit_round may run again with a smaller count only before a flush."""
        indices = [self._index(sequence)] if sequence is not None else sorted(self.index.values())
        if not indices:
            return
        meta = self._meta([[0, 0, i, FLUSH, -1] for i in indices])
        if self.kernels is not None:
            if self.chunk is None:   # (the chunk form keeps nothing pending in its states)
                self.kernels.pool_delta_replay(self.states, self.stash, self.control, None, None, meta=meta,
                                               rows=len(indices), capacity=self.capacity, key_heads=self.key_heads,
                                               mode=FLUSH_PENDING)
            if self.channels:
                out, x, weight = self._conv_none
                self.kernels.pool_conv(out, self.windows, self.conv_stash, self.conv_pending, None, x, weight, None,
                                       meta=meta, rows=len(indices), kind=FLUSH, layer=0, layers=len(self.layers),
                                       capacity=self.capacity, silu=False)
            return
        index = meta[:, 2].long()
        for r in range(len(indices)):
            for li in range(len(self.layers)):
                _torch_state(self, li, index[r:r + 1], FLUSH)
                if self.channels:
                    _torch_window(self, li, index[r:r + 1])

    # -- captured prompt chunks (crit_plugins.prompt_graphs) ------------------------------------------------------------
    def stage_prompt(self, batch):
        """The PromptBatch's sequence (batch.sequence; None: padding alone, which changes no state) in the pool's fixed
        prompt buffers, so the chunk's forward and convolve read and write its state and window on the device: its
        batch.count real tokens continue the live state and window, the padding takes no step. Before each replay."""
        sequence = batch.sequence
        i = -1 if sequence is None else self._index(sequence)
        self._meta([[0, batch.count, i, FINAL, i], [0, 0, i, FLUSH, -1]], into=(self.prompt_meta, self.prompt_flush))
        self.prompt_index.fill_(i if i >= 0 else self.spare if self.states.shape[1] > self.spare else 0)
        self.prompt_real.fill_(i >= 0)
        self.prompt_sequence = sequence
        if sequence is not None:   # the chunk follows whatever the sequence's last step left
            self.last.pop(sequence, None)
            self.finals.pop(sequence, None)
            self.final_windows.pop(sequence, None)
            self.final_units.pop(sequence, None)

    def commit_prompt(self, batch):
        """The sequence's state and window now cover batch.frontier + batch.count positions: the chunk wrote them in
        place (no accept follows a captured chunk). After the replay."""
        if batch.sequence != self.prompt_sequence:
            raise ValueError(f"the pool staged {self.prompt_sequence!r}'s prompt chunk, not {batch.sequence!r}'s")
        if self.chunk is not None and batch.sequence is not None:
            self.chunk.commit_captured(self._index(batch.sequence), batch.count)
        self.prompt_sequence = None

    # -- captured rounds ------------------------------------------------------------------------------------------------
    def bind(self, slot, sequence):
        """Round slot `slot` holds `sequence`'s state and window."""
        if not 0 <= slot < self.round_rows:
            raise ValueError(f"round slot {slot} is outside the pool's {self.round_rows}")
        index = self._index(sequence)
        self.table[slot:slot + 1].fill_(index)
        self.targets[slot:slot + 1].fill_(index)
        self.bound[slot] = sequence

    def unbind(self, slot):
        if 0 <= slot < self.round_rows:
            self.table[slot:slot + 1].fill_(-1)
            self.targets[slot:slot + 1].fill_(self.spare)
        self.bound.pop(slot, None)

    def move(self, source, target):
        """The sequence of round slot `source` moves to slot `target`."""
        sequence = self.bound.get(source)
        self.unbind(source)
        if sequence is not None:
            self.bind(target, sequence)

    def commit_round(self, view):
        """Keep each round row's first view.n_emitted columns (state and window) on the device; capture-safe, and again
        with smaller counts before the rows' next round (a truncation) and, for the deferred commit, before a flush."""
        torch = self.torch
        rows, columns = view.rows, view.width + 1
        self._round_rows(rows)
        if columns > self.capacity:
            raise ValueError(f"a round of {columns} columns in a pool of verify rows up to {self.capacity} (widest)")
        count = torch.clamp(view.n_emitted[:rows], self._bounds[0], self._bounds[columns], out=self._counts[:rows])
        rows_at = self.targets[:rows]   # unbound rows write the spare sequence
        slots = self.slot_ids[:rows]
        counts = count[None, :, None]
        if self.chunk is not None:
            self.chunk.commit(rows_at, count.long())
        elif self.commit == "deferred":
            self.control[:, rows_at, :self.blocks] = counts
        elif self.commit == "checkpoints":
            chosen = self.checkpoints[:, slots, count.long()]
            self.states[:, rows_at] = chosen.view(len(self.layers), rows, self.heads, self.keys, self.values)
        elif self.kernels is not None:
            accepted = view.n_emitted[:rows]
            if accepted.dtype != torch.int64 or accepted.stride(0) != 1:
                accepted = accepted.to(torch.int64).contiguous()
            self.kernels.pool_delta_replay(self.states, self.stash, self.control, self.starts, accepted, slots=slots,
                                           table=self.table, rows=rows, columns=columns, capacity=self.capacity,
                                           key_heads=self.key_heads, mode=REPLAY)
        else:
            for r in range(rows):
                _torch_recompute(self, rows_at[r:r + 1], r, count[r].long())
        if self.channels:
            self.conv_pending[:, rows_at] = counts

    # -- internals ------------------------------------------------------------------------------------------------------
    def _index(self, sequence):
        try:
            return self.index[sequence]
        except KeyError:
            raise ValueError(f"sequence {sequence!r} is not open") from None

    def _round_rows(self, rows):
        if not 1 <= rows <= self.round_rows:
            raise ValueError(f"a round of {rows} rows in a pool of {self.round_rows} round slots (rows)")

    def _meta(self, table, into=None):
        """A row table [rows][META] int32 on the device: copied asynchronously from pinned host memory on CUDA (a ring
        of UPLOADS host buffers, each reused once its last copy is done). into: the device buffers that take the
        table's rows, one a row ([1][META] each: the pool's fixed prompt buffers), where no tensor is made for the
        table (a staged prompt chunk takes nothing from its step's memory)."""
        torch = self.torch
        if self.device.type != "cuda":
            meta = torch.tensor(table, dtype=torch.int32, device=self.device).view(-1, META)
            for row, buffer in enumerate(into or ()):
                buffer.copy_(meta[row:row + 1])
            return None if into else meta
        values = torch.tensor(table, dtype=torch.int32).view(-1)
        k = self._upload
        self._upload = (k + 1) % UPLOADS
        found = self._uploads[k]
        if found is None or found[0].numel() < values.numel():
            host = torch.empty(max(values.numel(), 64 * META), dtype=torch.int32, pin_memory=True)
        else:
            host, event = found
            event.synchronize()   # the copy that last read this buffer is done (long ago, a step back)
        host[:values.numel()].copy_(values)
        rows, meta = host[:values.numel()].view(-1, META), None
        if into:
            for row, buffer in enumerate(into):
                buffer.copy_(rows[row:row + 1], non_blocking=True)
        else:
            meta = torch.empty(rows.shape, dtype=torch.int32, device=self.device)
            meta.copy_(rows, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._uploads[k] = (host, event)
        return meta

    def _plan(self, batch):
        """A StepBatch's rows, the same for every layer of a step: {"rows": (sequence, index, first, tokens) each,
        "prompts": the rows the batch marks as prompt chunks (its phase, PREFILL, whatever their length: a short prompt
        chunk keeps its final state as a long one does), "conv": the convolution's row table, "index": each row's
        sequence index on the device}, and the state's row tables by how prompt rows run (delta_rows). A decode row (a
        verify window) is committed by prefix (STASH) and holds at most widest + 1 tokens."""
        if self._plans is not None and self._plans[0] is batch:
            return self._plans[1]
        rows, conv, prompts = [], [], []
        for r in range(batch.rows):
            sequence, first, count, _ = batch.row(r)
            i = self._index(sequence)
            prompt = batch.prompt_row(r)
            if not prompt and count > self.capacity:
                raise ValueError(f"a decode row of {count} tokens in a pool of verify rows up to {self.capacity} "
                                 "(widest + 1): a longer row is a prompt chunk, which the batch marks so")
            rows.append((sequence, i, first, count))
            conv.append([first, count, i, FLUSH if prompt else STASH, -1])
            if prompt:
                prompts.append(r)
            self.last[sequence] = (count, prompt)
        meta = self._meta(conv)
        plan = {"rows": rows, "prompts": prompts, "conv": meta, "index": meta[:, 2].long(), "delta": {}}
        self._plans = (batch, plan)
        return plan

    def delta_rows(self, plan, exact_rows, chunked):
        """(row table, kinds, scratch slots, in the pool) of the state's rows: a prompt row runs the scan keeping
        its last state (FINAL, in a scratch slot of its own) when it is at most exact_rows tokens or no chunked
        kernel runs, else the chunked kernel after a flush (FLUSH). in the pool: the scratch slots are free units of
        the pool itself (final_units: a sequence's states that no sequence holds, backed for the step), so the
        final states wait for their accept where states live and the step allocates none; where the pool has no
        free unit for every FINAL row (or no memory to back them), they are slots of a scratch the step makes."""
        key = (exact_rows, chunked)
        if key not in plan["delta"]:
            prompts = set(plan["prompts"])
            kinds = [STASH if r not in prompts else FINAL if count <= exact_rows or chunked is None else FLUSH
                     for r, (_, _, _, count) in enumerate(plan["rows"])]
            finals = [sequence for (sequence, _, _, _), kind in zip(plan["rows"], kinds) if kind == FINAL]
            units = sorted(self.free)[:len(finals)]
            pooled = bool(finals) and len(units) == len(finals) and (
                self.elastic is None or self.elastic.back(units[-1] + 1))
            if pooled:
                self.final_units.update(zip(finals, units))
            slots, table = [], []
            for (sequence, i, first, count), kind in zip(plan["rows"], kinds):
                slot = -1
                if kind == FINAL:
                    slot = self.final_units[sequence] if pooled else len([s for s in slots if s >= 0])
                slots.append(slot)
                table.append([first, count, i, kind, slot])
            plan["delta"][key] = (self._meta(table), kinds, slots, pooled)
        return plan["delta"][key]


# -- the device form -------------------------------------------------------------------------------------------------
# The update rules the torch scan (_torch_state) computes and those recurrent-scans' chunked prompt kernel does (the
# torch and chunked tiers of crit_plugins.primitives' recurrence rules)
RULES = ("delta", "linear")
CHUNKED_RULES = ("delta",)


def linear_rule(geometry):
    """Whether the geometry asks the decayed linear recurrence (rule "linear": Mamba-2's state-space scan, delta =
    beta v) rather than the delta rule (rule "delta", the default: delta = beta (v - e k . S)): the rule's kernel id
    in crit_plugins.primitives' table, recurrent-scans' linear flag."""
    from crit_plugins.primitives import rule, rule_id
    if rule(geometry) not in RULES:
        raise ValueError(f"recurrent-state-recovery computes the rules {', '.join(RULES)}, not {rule(geometry)!r}")
    return bool(rule_id(geometry))


def _normal(torch, x, epsilon, enabled):
    if not enabled:
        return x
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + epsilon)


def _grouped(pool, x, name):
    """x [tokens][key heads][keys], its rows contiguous."""
    if x.dim() != 3 or x.shape[1] != pool.key_heads or x.shape[2] != pool.keys:
        raise ValueError(f"{name} is [tokens][{pool.key_heads} key heads][{pool.keys}], not {list(x.shape)}")
    return x if x.stride(2) == 1 else x.contiguous()


# Every Triton kernel fla's chunk_gated_delta_rule runs forward, (module, kernel) -> its stated tile (meta-parameters,
# warps, stages). fla autotunes each by timing its configs at the first call of a shape (and keeps the pick in Triton's
# cache across processes), and some tiles give other bits: measured on an RTX 5090 at a gated-delta shape of 16 key
# heads and 48 value heads of 128, l2norm_fwd_kernel's 8-row blocks on 8 or 16 warps and 16-row blocks on 16 warps against its
# other tiles, and chunk_fwd_kernel_o's 64-key block against its 32- or 128-key ones. Pinned, a prompt row gets these
# tiles' bits under any load and on every run. Each is one of fla's own configs for the kernel on every NVIDIA GPU, and
# one its autotuner picked for FP32 rows (the plugin's chunk_fp32 default) at that shape; with BF16 rows they take about
# 3% more kernel time than its picks at 2,048 tokens.
FLA_TILES = {
    ("fla.modules.norm.l2norm", "l2norm_fwd_kernel"): ({"BT": 16}, 4, 3),
    ("fla.ops.utils.cumsum", "chunk_local_cumsum_scalar_kernel"): ({}, 2, 3),
    ("fla.ops.gated_delta_rule.chunk_fwd", "chunk_gated_delta_rule_fwd_kkt_solve_kernel"): ({"BK": 64}, 1, 3),
    ("fla.ops.gated_delta_rule.wy_fast", "recompute_w_u_fwd_kernel"): ({}, 8, 2),
    ("fla.ops.common.chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"): ({"BV": 32}, 2, 2),
    ("fla.ops.common.chunk_o", "chunk_fwd_kernel_o"): ({"BK": 32, "BV": 32}, 2, 3),
}
_FLA = {}   # "pinned": whether fla's kernels hold FLA_TILES, decided once a process


def fla_pinned():
    """Whether fla is installed and its chunked kernels run on FLA_TILES: each kernel's autotuner holds its stated
    config as its only one, which Triton's autotuner runs without timing anything. Pinned once a process, for every
    caller of those fla kernels in it. False without fla, or with an fla whose kernels are not where FLA_TILES names
    them (the tiles were stated for another fla): its chunked kernel then does not run."""
    if "pinned" not in _FLA:
        _FLA["pinned"] = _pin_fla()
    return _FLA["pinned"]


def _pin_fla():
    import importlib
    try:
        import triton
        from triton.runtime.autotuner import Autotuner
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
        tuners = []
        for module, kernel in FLA_TILES:
            tuner = getattr(importlib.import_module(module), kernel, None)
            while tuner is not None and not isinstance(tuner, Autotuner):   # through triton.heuristics' wrapper
                tuner = getattr(tuner, "fn", None)
            if tuner is None:
                return False
            tuners.append(tuner)
    except ImportError:
        return False
    for tuner, (meta, warps, stages) in zip(tuners, FLA_TILES.values()):
        tuner.configs = [triton.Config(dict(meta), num_warps=warps, num_stages=stages)]
    return True


def chunked_kind(pool, geometry, prompt, dtype=None):
    """The chunked kernel prompt rows run through: "fla" (prompt "fla", fla installed and pinned to FLA_TILES, its
    normalization), else recurrent-scans' chunked prefill by the pool's prefill: "tensor_pairs" (prefill "tensor_pairs",
    keys 64 or 128, values a multiple of 8, rows of BF16: dtype, the rows' own; None: a layer whose projections give
    it), "tensor_cores" (prefill "tensor_cores", keys 64 or 128, values a multiple of 16), "two_pass" (its FP32 prefill,
    values a multiple of 64), or None (the scan: also every row with prompt "scan", the plugins' prompt_rows)."""
    from crit_plugins.primitives import rule
    if getattr(pool, "decay_keys", False):   # a decay a key row: the chunked form in torch, on any device
        return None if prompt == "scan" or rule(geometry) not in CHUNKED_RULES else "kda"
    if pool.device.type != "cuda" or prompt == "scan" or rule(geometry) not in CHUNKED_RULES:
        return None   # a rule with no chunked kernel here (the linear rule, Mamba-2): its prompt rows run the scan
    if prompt == "fla" and geometry["normalize_keys"] == geometry["normalize_queries"] and geometry["epsilon"] == 1e-6:
        if fla_pinned():
            return "fla"
    if pool.kernels is not None and pool.keys in (64, 128):
        asked = getattr(pool, "prefill", "fp32")
        if (asked == "tensor_pairs" and dtype in (None, pool.torch.bfloat16)
                and pool.kernels.pool_delta_prompt_supported(pool.key_heads, pool.heads, pool.keys, pool.values)):
            return "tensor_pairs"
        if asked == "tensor_cores" and pool.values % 16 == 0:
            return "tensor_cores"
        if pool.values % 64 == 0:
            return "two_pass"
    return None


def crossover(pool, chunked, captured):
    """The longest prompt row the scan runs, longer ones the `chunked` kernel: the pool's scan_rows (scan_rows_captured
    inside a captured graph), or 0 for the pairs' kernel where the pool gives it every prompt row (pairs_always)."""
    if chunked == "tensor_pairs" and getattr(pool, "pairs_always", False):
        return 0
    return pool.scan_rows_captured if captured else pool.scan_rows


def asked_prompt(prompt_rows, prompt, pinned=False):
    """The plugins' prompt_rows option as forward() and chunked_kind() take it. scan: every prompt row the column
    scan, whatever its length ("scan"); chunked: the scan up to exact_rows tokens and the chunked kernel past it
    (`prompt` as it is); auto follows the level the engine asks of its prompt rows (crit_plugins.kernels.asks, the
    configuration's exactness): chunked where it asks repeatable or nothing, scan where it asks more, since a chunked
    row's bits follow the prompt's length and chunking and a scanned row's are those of decoding its tokens one by
    one. pinned: an option of the plugin names the chunked kernel (sequential-recurrence's fla), which auto keeps."""
    if prompt_rows == "scan":
        return "scan"
    if prompt_rows == "auto" and not pinned:
        from crit_plugins.kernels import asks
        if asks("prompt") not in (None, "repeatable"):
            return "scan"
    return prompt


def asked_prefill(prefill):
    """The plugins' prefill option as a pool takes it: auto (the default) is tensor_pairs, the chunked prefill on tensor
    cores with every FP32 operand in two BF16 parts, at the FP32 prefill's accuracy (rows it does not take, not BF16 or
    of another shape, run fp32, the two-pass prefill in FP32 on CUDA cores); tensor_cores rounds the operands to FP16
    once a chunk, a precision lever a configuration names (on a 35B hybrid MoE NVFP4 engine, RTX 5090: 15 of 254 rows of
    a 255-token prefix chose another top-1 than the whole 583-token prompt, over crit smoke's causal share, where fp32
    kept 10)."""
    return "tensor_pairs" if prefill == "auto" else prefill


def prompt_exactness(prompts):
    """The level a recurrence plugin's rows keep, from its pools' prompt records (a plugin's exactness() returns it;
    crit_plugins.exactness): decode and verify rows row-exact; prompt rows exact where every pool's run the scan
    (the bits of decoding their tokens one by one) and repeatable where a pool's long rows reach a chunked kernel,
    whose sums follow the prompt's length and chunking. Nothing before a pool is made (the plugin states its host
    form's then: slot.RecurrenceSlot.HOST_EXACTNESS)."""
    if not prompts:
        return {}
    chunked = any(pool["chunked"] is not None and pool.get("decode") != "chunk" for pool in prompts)
    return kept(ALONE, CALL if chunked else ALONE)


STANDARD = {"epsilon": 1e-6, "normalize_keys": True, "normalize_queries": True}   # the models' normalization
SCAN_AGREEMENT = "the state after the prompt, its window and its outputs: the bits of decoding its tokens one by one"
CHUNKED_AGREEMENT = ("the state after the prompt and its outputs within 2e-3 + 2e-2 |x| of the scan's, the window the "
                     "same bits (fla in FP32 on its stated tiles, the two-pass prefill in FP32 or on tensor cores: another "
                     "summation order and rounding; a prompt row's bits follow the prompt's length and chunking)")
# What each chunked kernel computes in (the facts' pools say which one a pool's prompt rows past scan_rows take).
CHUNKED_ARITHMETIC = {
    "fla": "fla's chunked gated-delta kernel on its stated tiles (FP32 inputs with chunk_fp32: TF32 tensor-core dots)",
    "two_pass": "recurrent-scans' two-pass prefill (delta-prefill-rb): FP32 on CUDA cores",
    "tensor_pairs": "recurrent-scans' chunked WY prefill on tensor cores in pairs (delta-prompt-pairs): BF16 keys, "
                    "queries and values multiplied exactly, every FP32 operand as two BF16 parts, FP32 accumulation and "
                    "state; two_pass for rows that are not BF16",
    "tensor_cores": "recurrent-scans' chunked WY prefill on tensor cores (delta-prefill-tc): FP16 operands rounded once a "
                    "chunk, FP32 accumulation and state; values and states within FP16's range",
    "kda": "the chunked delta rule with a decay a key row (the WY form, chunks of 64) in torch, FP32",
    "chunk_rows": "recurrent-scans' chunk-aligned exact form (delta-chunk-rows) for every row, decode and verify too: "
                  "delta-prefill-tc's arithmetic over each sequence's tokens since its last 64-aligned position, so "
                  "a prompt row has the bits of decoding its tokens",
}
CAPTURED = ("a captured prompt chunk (prompts:recurrence, a padded bucket): in a bucket of up to scan_rows_captured "
            "tokens the "
            "scan over its real tokens, the bits of the step's scan rows; in a larger one the chunked kernel over the "
            "bucket, the padding's decay 1 and beta 0, within the chunked tolerance; padding changes no state or window")
PROBE_TOKENS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)   # prompt lengths the crossovers are looked for at
_CROSSOVERS = {}   # (shape, device, kernels, chunked kernel, chunk_fp32) -> the measured crossovers
WAYS = ("eager", "captured")


def scan_rows(pool, prompt, chunk_fp32=True):
    """{"eager": rows, "captured": rows}: the longest prompt row the scan runs (one launch a layer, the bits of decode
    rows) before the chunked kernel (chunked_kind) costs less, measured on the pool's shape and device at each of
    PROBE_TOKENS until the chunked kernel is the cheaper both ways, each crossover interpolated between the two lengths
    around it. An eager call costs the longer of its host time (Python and launches, which the stream waits for when the
    host is behind, as in a short prompt) and its GPU time; a call inside a captured graph costs its GPU time. Without
    a chunked kernel (or off CUDA) every prompt row runs the scan. Measured once a process for a shape, a GPU, the
    scan's kernel and the chunked kernel.

    A recommendation for the plugins' exact_rows option, which a configuration states: the two paths give other bits
    and the measurement moves with the machine's load (on one RTX 5090 at one shape, eager 861 to 1,044 tokens from one
    process to the next), so no pool calls this when it is made or runs."""
    import torch
    geometry = {"keys": pool.keys, "values": pool.values, "query_scale": pool.keys ** -0.5, **STANDARD}
    chunked = chunked_kind(pool, geometry, prompt)
    if chunked is None:
        return dict.fromkeys(WAYS, 1 << 30)
    key = (pool.key_heads, pool.heads, pool.keys, pool.values, str(pool.device),
           torch.cuda.get_device_name(pool.device), pool.kernels is not None, chunked, chunk_fp32, pool.pipelined)
    if key in _CROSSOVERS:
        return _CROSSOVERS[key]
    probe = StatePool([0], pool.heads, pool.keys, pool.values, pool.device, 1, 0, None, pool.key_heads, None,
                      "deferred", pool.kernels)
    probe.prefill = pool.prefill
    probe.pipelined = pool.pipelined
    probe.open(0)
    g = torch.Generator(device="cpu").manual_seed(0)
    last, found = None, {}
    for tokens in PROBE_TOKENS:
        q, k = (torch.randn(tokens, pool.key_heads, pool.keys, generator=g).to(pool.device, torch.bfloat16)
                for _ in range(2))
        v = torch.randn(tokens, pool.heads, pool.values, generator=g).to(pool.device, torch.bfloat16)
        log_decay = (-torch.rand(tokens, pool.heads, generator=g) * 0.5).to(pool.device)
        beta = torch.rand(tokens, pool.heads, generator=g).to(pool.device)
        batch = StepBatch.build([(0, 0, tokens, PREFILL)], pool.device)

        def run(exact):
            forward(0, q, k, v, log_decay, beta, probe, batch, geometry, exact, chunk_fp32, prompt)
            probe.last.clear()
            probe.finals.clear()
        scan, chunk = _costs(torch, lambda: run(1 << 30)), _costs(torch, lambda: run(0))
        times = {"eager": (max(scan), max(chunk)), "captured": (scan[0], chunk[0])}
        for way in WAYS:
            s1, c1 = times[way]
            if way in found or c1 >= s1:
                continue
            if last is None:
                found[way] = tokens // 2
            else:   # where the two lines cross between the last length the scan won and this one
                t0, before = last
                s0, c0 = before[way]
                ahead, behind = max(c0 - s0, 0.0), s1 - c1
                found[way] = int(t0 + (tokens - t0) * ahead / (ahead + behind))
        if len(found) == len(WAYS):
            break
        last = (tokens, times)
    probe.close(0)
    _CROSSOVERS[key] = {way: max(found.get(way, PROBE_TOKENS[-1]), 1) for way in WAYS}
    return dict(_CROSSOVERS[key])


def _costs(torch, fn, reps=3):
    """(GPU ms, host ms) of fn, the least of reps: queued behind a spin kernel, so CUDA events time the GPU alone and
    the host's clock its Python and launches alone."""
    fn()
    torch.cuda.synchronize()
    gpu = host = None
    for _ in range(reps):
        torch.cuda._sleep(20_000_000)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        began = time.perf_counter()
        fn()
        launched = (time.perf_counter() - began) * 1e3
        end.record()
        end.synchronize()
        found = start.elapsed_time(end)
        gpu = found if gpu is None else min(gpu, found)
        host = launched if host is None else min(host, launched)
    return gpu, host


def _unbound_zero(torch, out, sequences, batch):
    """A round's outputs with the tokens of unbound slots (sequence -1) zero, capture-safe (a packed round's too)."""
    view = out.view(out.shape[0], -1)
    bound = (sequences >= 0).index_select(0, batch.rows_t)
    view.copy_(torch.where(bound[:, None], view, torch.zeros((), dtype=out.dtype, device=out.device)))


def _round_spans(batch):
    """(first token, tokens) of each row of a round for the torch formula, which runs them one by one at host offsets:
    rows x (width + 1), or a packed round's own counts (read from the device, so not inside a capture: the plugin's
    round_problems(packed=True) keeps a captured packed round off the torch formula)."""
    cols = batch.width + 1
    if not getattr(batch, "packed", False):
        return [(r * cols, cols) for r in range(batch.rows)]
    if capturing():
        raise RuntimeError("the recurrence's torch formula reads a packed round's rows on the host: it runs packed "
                           "rounds eagerly only (recurrent-scans runs them captured)")
    starts = [int(v) for v in batch.starts_t.tolist()]
    return [(starts[r], starts[r + 1] - starts[r]) for r in range(batch.rows)]


def forward(layer, query, key, value, log_decay, beta, pool, batch, geometry, exact_rows=None, chunk_fp32=True,
            prompt="fla", out=None):
    """Outputs [tokens][heads][values] FP32 of a StepBatch's or RoundBatch's rows, each from its sequence's committed
    state. A prompt row (more than widest + 1 tokens) of at most exact_rows tokens (None: the pool's crossover(), the
    plugin's exact_rows) runs the scan, one launch a
    layer with the step's decode rows, its state the
    bits of decoding its tokens one by one; a longer one the chunked kernel (chunked_kind), in FP32 with chunk_fp32
    where fla runs it: in BF16 its outputs part from the exact recurrence by up to tens of percent where a strong decay
    leaves them small against their neighbours, in FP32 by a few percent, at twice the kernel's time."""
    torch = pool.torch
    li = pool.layers[layer]
    q, k = _grouped(pool, query, "query"), _grouped(pool, key, "key")
    v = value if value.stride(2) == 1 else value.contiguous()
    if not q.dtype == k.dtype == v.dtype or q.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        q, k, v = q.float(), k.float(), v.float()
    g = log_decay if log_decay.dtype == torch.float32 and log_decay.stride(-1) == 1 else log_decay.float().contiguous()
    b = beta if beta.dtype == torch.float32 and beta.stride(-1) == 1 else beta.float().contiguous()
    tokens = v.shape[0]
    if out is None:
        out = torch.empty(tokens, pool.heads, pool.values, dtype=torch.float32, device=v.device)
    if pool.chunk is not None:
        return _chunk_forward(pool, li, q, k, v, g, b, batch, geometry, out)
    args = (geometry["epsilon"], geometry["query_scale"], geometry["normalize_keys"], geometry["normalize_queries"],
            linear_rule(geometry))
    if batch.prompt:
        return _prompt_state(pool, li, q, k, v, g, b, batch, geometry, chunk_fp32, prompt, out)
    if batch.round:
        cols = batch.width + 1
        pool._round_rows(batch.rows)
        if cols > pool.capacity:
            raise ValueError(f"a round of {cols} columns in a pool of verify rows up to {pool.capacity} (widest)")
        kind = ROUND_KINDS[pool.commit]
        scratch = pool.checkpoints[li] if kind == CHECKPOINTS else pool.starts[li] if kind == RECOMPUTE else None
        if pool.kernels is not None:
            pool.kernels.pool_delta(out, pool.states, pool.stash, pool.control, scratch, q, k, v, g, b,
                                    starts=batch.starts_t, slots=batch.slots_t, table=pool.table, rows=batch.rows,
                                    kind=kind, layer=li, capacity=pool.capacity, epsilon=args[0], scale=args[1],
                                    normalize_keys=args[2], normalize_queries=args[3], pipelined=pool.pipelined,
                                    linear=args[4])
            return out
        sequences = pool.table[:batch.rows].long()
        rows_at = torch.where(sequences < 0, pool.spare, sequences)
        for r, (first, count) in enumerate(_round_spans(batch)):
            _torch_state(pool, li, rows_at[r:r + 1], kind, first, count, (q, k, v, g, b), args, out, scratch, r)
        _unbound_zero(torch, out, sequences, batch)
        return out
    chunked = chunked_kind(pool, geometry, prompt, q.dtype)
    plan = pool._plan(batch)
    rows, prompts, index = plan["rows"], plan["prompts"], plan["index"]
    if exact_rows is None:   # the pool's stated crossover (the plugin's exact_rows)
        exact_rows = crossover(pool, chunked, capturing())
    meta, kinds, slots, pooled = pool.delta_rows(plan, exact_rows, chunked)
    finals = [r for r, kind in enumerate(kinds) if kind == FINAL]
    size = pool.heads * pool.keys * pool.values
    if pooled:     # FINAL's scratch slot j: the pool's free unit j of this layer
        scratch = pool.states[li].view(pool.states.shape[1], size)
    else:
        scratch = torch.empty(len(finals), size, dtype=torch.float32, device=pool.device) if finals else None
    if pool.kernels is not None:
        pool.kernels.pool_delta(out, pool.states, pool.stash, pool.control, scratch, q, k, v, g, b, meta=meta,
                                rows=batch.rows, kind=STASH, layer=li, capacity=pool.capacity, epsilon=args[0],
                                scale=args[1], normalize_keys=args[2], normalize_queries=args[3], pipelined=pool.pipelined,
                                    linear=args[4])
    else:
        for r, ((_, i, first, count), kind) in enumerate(zip(rows, kinds)):
            _torch_state(pool, li, index[r:r + 1], kind, first, count, (q, k, v, g, b), args, out, scratch, slots[r])
    shape = (pool.heads, pool.keys, pool.values)
    for r in finals:   # the scratch holds the FINAL rows' states only, each kept until accept
        pool.finals.setdefault(rows[r][0], {})[li] = scratch[slots[r]].view(shape)
    for r in prompts:
        sequence, i, first, count = rows[r]
        if kinds[r] != FLUSH:
            continue
        span = slice(first, first + count)
        state = pool.states[li, i]
        if chunked == "fla":
            final = _fla(torch, q[span], k[span], v[span], g[span], b[span], state, geometry, chunk_fp32, out[span])
        elif chunked == "kda":
            final = _kda(torch, q[span], k[span], v[span], g[span], b[span], state, geometry, out[span], pool)
        elif chunked == "tensor_pairs":
            final = torch.empty_like(state)
            _pairs(pool, q[span], k[span], v[span], g[span], b[span], state[None], final[None], geometry, out[span])
        else:
            final = _two_pass(pool, q[span], k[span], v[span], g[span], b[span], state, geometry, out[span],
                              chunked == "tensor_cores")
        pool.finals.setdefault(sequence, {})[li] = final
    return out


def _chunk_forward(pool, li, q, k, v, g, b, batch, geometry, out):
    """forward() in the chunk form (chunk_states): every row through gated_delta_chunk_rows from its sequence's
    boundary, nothing kept until its commit."""
    torch, chunk = pool.torch, pool.chunk
    eps, scale = geometry["epsilon"], geometry["query_scale"]
    q = _normal(torch, q.float(), eps, geometry["normalize_queries"]).contiguous()
    k = _normal(torch, k.float(), eps, geometry["normalize_keys"]).contiguous()
    v, g, b = v.float().contiguous(), g.float().contiguous(), b.float().contiguous()
    if batch.prompt:   # a captured chunk: the staged sequence (padding alone: no real token, nothing changes)
        if v.shape[0] != batch.bucket:
            raise ValueError(f"a prompt chunk of {batch.bucket} tokens (its bucket), not {v.shape[0]}")
        valid = batch.valid_t
        count = valid.sum().view(1).to(torch.int64)
        return chunk.captured_prompt(li, q, k, v, g, b, pool.prompt_index, count, valid, scale, out)
    if batch.round:
        cols = batch.width + 1
        pool._round_rows(batch.rows)
        if cols > pool.capacity:
            raise ValueError(f"a round of {cols} columns in a pool of verify rows up to {pool.capacity} (widest)")
        sequences = pool.table[:batch.rows].long()
        seq = torch.where(sequences < 0, chunk.spare, sequences)
        start = batch.starts_t.to(torch.int64)
        chunk.rows(li, q, k, v, g, b, seq, start, start[1:] - start[:-1], scale, out)
        _unbound_zero(torch, out, sequences, batch)
        return out
    plan = pool._plan(batch)
    rows = plan["rows"]
    prompts = set(plan["prompts"])
    window = [(r, i, first, count) for r, (_, i, first, count) in enumerate(rows) if r not in prompts]
    if window:
        idx = torch.cat([torch.arange(first, first + count, device=q.device) for _, _, first, count in window])
        counts = [count for _, _, _, count in window]
        seq = torch.tensor([i for _, i, _, _ in window], dtype=torch.int64, device=q.device)
        start = torch.tensor([0] + list(itertools.accumulate(counts)), dtype=torch.int64, device=q.device)
        found = torch.empty(idx.numel(), pool.heads, pool.values, dtype=torch.float32, device=q.device)
        chunk.rows(li, q[idx], k[idx], v[idx], g[idx], b[idx], seq, start, start[1:] - start[:-1], scale, found)
        out.index_copy_(0, idx, found)
    for r in plan["prompts"]:
        sequence, i, first, count = rows[r]
        span = slice(first, first + count)
        chunk.prompt(li, q[span], k[span], v[span], g[span], b[span], i, sequence, scale, out[span])
    return out


def _prompt_state(pool, li, q, k, v, g, b, batch, geometry, chunk_fp32, prompt, out):
    """A captured prompt chunk's rows (a PromptBatch staged by stage_prompt), from the live state after its pending
    count, the final state written over the live one; the padding takes no step and its outputs are zeros. A bucket of
    up to the pool's scan_rows_captured tokens (the crossover in GPU time: the chunk runs as a graph) runs the scan over
    the real tokens (its count the staged row table's, so the launch is the same for any chunk); a larger one the
    chunked kernel over the whole bucket, the padding's decay exp(0) = 1 and beta 0 (a step that leaves the state's
    bits)."""
    torch = pool.torch
    if v.shape[0] != batch.bucket:
        raise ValueError(f"a prompt chunk of {batch.bucket} tokens (its bucket), not {v.shape[0]}")
    args = (geometry["epsilon"], geometry["query_scale"], geometry["normalize_keys"], geometry["normalize_queries"],
            linear_rule(geometry))
    chunked = chunked_kind(pool, geometry, prompt, q.dtype)
    exact_rows = crossover(pool, chunked, True)
    if chunked is not None and exact_rows is not None and batch.bucket > exact_rows:
        return _prompt_chunked(pool, li, q, k, v, g, b, batch, geometry, chunk_fp32, chunked, args, out)
    out.zero_()
    if pool.kernels is not None:
        live = pool.states[li].view(pool.states.shape[1], -1)   # FINAL's scratch slot i: sequence i's live state
        pool.kernels.pool_delta(out, pool.states, pool.stash, pool.control, live, q, k, v, g, b, meta=pool.prompt_meta,
                                rows=1, kind=STASH, layer=li, capacity=pool.capacity, epsilon=args[0], scale=args[1],
                                normalize_keys=args[2], normalize_queries=args[3], pipelined=pool.pipelined,
                                    linear=args[4])
        return out
    # The torch formula steps through the bucket: a padding token's decay exp(0) = 1 and beta 0 leave the state's bits.
    valid = batch.valid_t[:, None]
    g, b = torch.where(valid.view(-1, *[1] * (g.dim() - 1)), g, 0.0), torch.where(valid, b, 0.0)
    final = torch.empty(1, pool.heads * pool.keys * pool.values, dtype=torch.float32, device=pool.device)
    _torch_state(pool, li, pool.prompt_index, FINAL, 0, batch.bucket, (q, k, v, g, b), args, out, final, 0)
    pool.states[li].index_copy_(0, pool.prompt_index, final.view(1, pool.heads, pool.keys, pool.values))
    out.copy_(torch.where(valid[:, :, None], out, 0.0))
    return out


def _prompt_chunked(pool, li, q, k, v, g, b, batch, geometry, chunk_fp32, chunked, args, out):
    """A captured prompt chunk through the chunked kernel: the staged sequence's pending count applied (its flush row),
    its live state gathered, the bucket run with the padding's decay and beta masked to a step that changes nothing, the
    final state scattered back (padding alone writes back what it read). The pairs' kernel reads the staged row itself:
    its real rows from the pool's live state, in place, and nothing else a launch."""
    torch = pool.torch
    valid = batch.valid_t[:, None]
    if chunked != "tensor_pairs":
        g, b = torch.where(valid.view(-1, *[1] * (g.dim() - 1)), g, 0.0), torch.where(valid, b, 0.0)
    if pool.kernels is not None:
        pool.kernels.pool_delta(out, pool.states, pool.stash, pool.control, None, q, k, v, g, b, meta=pool.prompt_flush,
                                rows=1, kind=STASH, layer=li, capacity=pool.capacity, epsilon=args[0], scale=args[1],
                                normalize_keys=args[2], normalize_queries=args[3], pipelined=pool.pipelined,
                                    linear=args[4])
    else:
        _torch_state(pool, li, pool.prompt_index, FLUSH)
    if chunked == "tensor_pairs":
        return _pairs(pool, q, k, v, g, b, pool.states[li], pool.states[li], geometry, out, pool.prompt_meta)
    state = pool.states[li].index_select(0, pool.prompt_index)[0]
    if chunked == "fla":
        final = _fla(torch, q, k, v, g, b, state, geometry, chunk_fp32, out)
    elif chunked == "kda":
        final = _kda(torch, q, k, v, g, b, state, geometry, out, pool)
    else:
        final = _two_pass(pool, q, k, v, g, b, state, geometry, out, chunked == "tensor_cores")
    final = torch.where(pool.prompt_real[:, None, None], final, state)
    pool.states[li].index_copy_(0, pool.prompt_index, final[None])
    out.copy_(torch.where(valid[:, :, None], out, 0.0))
    return out


def _fla(torch, q, k, v, g, b, state, geometry, chunk_fp32, out):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    q, k, v = (x[None].float() if chunk_fp32 else x[None] for x in (q, k, v))
    o, final = chunk_gated_delta_rule(q, k, v, g[None], b[None], scale=geometry["query_scale"],
                                      initial_state=state[None].contiguous(), output_final_state=True,
                                      use_qk_l2norm_in_kernel=geometry["normalize_keys"])
    out.copy_(o[0])
    return final[0].float()


KDA_CHUNK = 64        # the chunked form's chunk, in tokens
KDA_GROUP = 64 << 20  # the most bytes the chunked form's pairwise decays hold at once


def _kda(torch, q, k, v, g, b, state, geometry, out, pool):
    """A prompt row of a pool that decays each key row (decay_keys) in the chunked form: the delta rule with a decay
    vector a token over chunks of KDA_CHUNK tokens (the WY representation: within a chunk the pairwise decays
    exp(G_i - G_j) of the cumulative log decays G, never their parts, so nothing overflows; across chunks the state),
    all in FP32. q, k [tokens][key heads][keys], v [tokens][heads][values], g [tokens][heads][keys], b [tokens][heads];
    state [heads][keys][values] is not written. Returns the state after the row; the outputs go to out."""
    eps, ratio = geometry["epsilon"], pool.heads // pool.key_heads
    q = _normal(torch, q.float(), eps, geometry["normalize_queries"]) * geometry["query_scale"]
    k = _normal(torch, k.float(), eps, geometry["normalize_keys"])
    if ratio > 1:
        q, k = q.repeat_interleave(ratio, 1), k.repeat_interleave(ratio, 1)
    tokens, c = v.shape[0], KDA_CHUNK
    n = -(-tokens // c)
    pad = n * c - tokens

    def chunks(x):   # [tokens][heads][...] -> [heads][chunks][c][...]
        x = x.float().transpose(0, 1)
        if pad:
            x = torch.nn.functional.pad(x, (0, 0) * (x.dim() - 2) + (0, pad))
        return x.reshape(x.shape[0], n, c, *x.shape[2:])
    q, k, v, b = chunks(q), chunks(k), chunks(v), chunks(b[..., None])[..., 0]
    G = chunks(g).cumsum(dim=2)                                     # [heads][chunks][c][keys]
    heads, keys = G.shape[0], G.shape[-1]
    kb = k * b[..., None]
    lower = torch.tril(torch.ones(c, c, dtype=torch.bool, device=v.device), diagonal=-1)
    causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=v.device))
    A = torch.empty(heads, n, c, c, dtype=torch.float32, device=v.device)   # k_beta_i . k_j decayed, j < i
    Q = torch.empty_like(A)                                                  # q_i . k_j decayed, j <= i
    step = max(1, KDA_GROUP // (heads * c * c * keys * 4))
    for first in range(0, n, step):
        part = slice(first, min(first + step, n))
        Gp = G[:, part]
        decay = (Gp[:, :, :, None, :] - Gp[:, :, None, :, :]).masked_fill(~causal[..., None], float("-inf")).exp()
        kp = k[:, part][:, :, None, :, :] * decay
        A[:, part] = (kb[:, part][:, :, :, None, :] * kp).sum(-1).masked_fill(~lower, 0.0)
        Q[:, part] = (q[:, part][:, :, :, None, :] * kp).sum(-1).masked_fill(~causal, 0.0)
    eye = torch.eye(c, dtype=torch.float32, device=v.device)
    T = torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False, unitriangular=True)
    u = T @ (v * b[..., None])                                      # the chunk's values against its own keys
    w = T @ (kb * G.exp())                                          # and the keys that read the state before it
    S = state.float().clone()
    found = torch.empty(heads, n, c, v.shape[-1], dtype=torch.float32, device=v.device)
    for i in range(n):
        Gi = G[:, i]
        fresh = u[:, i] - w[:, i] @ S
        found[:, i] = (q[:, i] * Gi.exp()) @ S + Q[:, i] @ fresh
        last = Gi[:, -1]                                            # [heads][keys]
        S = S * last.exp()[:, :, None] + (k[:, i] * (last[:, None, :] - Gi).exp()).transpose(-1, -2) @ fresh
    out.copy_(found.reshape(heads, n * c, -1)[:, :tokens].transpose(0, 1))
    return S


def _pairs(pool, q, k, v, g, b, before, after, geometry, out, meta=None):
    """BF16 rows through pool_delta_prompt from the states `before` ([sequences][heads][keys][values]) into `after`:
    entry 0, or the staged row meta's sequence and count."""
    return pool.kernels.pool_delta_prompt(out, before, after, q, k, v, g, b, meta=meta, epsilon=geometry["epsilon"],
                                          scale=geometry["query_scale"], normalize_keys=geometry["normalize_keys"],
                                          normalize_queries=geometry["normalize_queries"])


def _two_pass(pool, q, k, v, g, b, state, geometry, out, tensor_cores=False):
    torch, eps = pool.torch, geometry["epsilon"]
    qn = _normal(torch, q.float(), eps, geometry["normalize_queries"]).contiguous()
    kn = _normal(torch, k.float(), eps, geometry["normalize_keys"]).contiguous()
    final = state.clone()
    found = torch.empty(out.shape, dtype=torch.float32, device=out.device)
    pool.kernels.gated_delta_prefill(qn, kn, v.float().contiguous(), g.contiguous(), b.contiguous(), final,
                                     scale=geometry["query_scale"], out=found, tensor_cores=tensor_cores)
    out.copy_(found)
    return final


def convolve(layer, x, weight, bias, pool, batch, activation="silu", out=None):
    """The causal depthwise convolution of each row of x ([tokens][channels]) over its sequence's window, then the
    activation (silu, or None): y[t][c] = act(bias[c] + sum_i weight[c][i] x[t - (kernel - 1 - i) * dilation][c]) at
    the pool's dilation (1 unless its conv says), inputs before the row from the window; y in x's dtype (out, when
    given, is not x). The window keeps the row's inputs pending, as the
    state's rows: accept and commit_round make the accepted prefix's inputs part of it (a prompt row's all of them)."""
    torch = pool.torch
    if not pool.channels:
        raise ValueError("the pool keeps no convolution window: pool(..., conv=(channels, kernel[, dilation]))")
    li = pool.layers[layer]
    weight = weight.reshape(pool.channels, pool.width)
    if weight.dtype != torch.float32 or not weight.is_contiguous():
        weight = weight.float().contiguous()
    if bias is not None and (bias.dtype != torch.float32 or not bias.is_contiguous()):
        bias = bias.float().contiguous()
    if activation not in ("silu", None):
        raise ValueError(f"the convolution's activation is silu or None, not {activation!r}")
    silu = activation == "silu"
    if x.dim() != 2 or x.shape[1] != pool.channels:
        raise ValueError(f"x is [tokens][{pool.channels}]")
    if x.stride(1) != 1 or x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        x = x.contiguous() if x.dtype in (torch.float32, torch.bfloat16, torch.float16) else x.float().contiguous()
    if out is None:
        out = torch.empty_like(x)
    elif x.numel() and out.data_ptr() == x.data_ptr():
        raise ValueError("the convolution writes its outputs beside its inputs: out must not be x")
    if batch.prompt:   # a captured prompt chunk: its real inputs from the live window, the window after them in place
        if x.shape[0] != batch.bucket:
            raise ValueError(f"a prompt chunk of {batch.bucket} tokens (its bucket), not {x.shape[0]}")
        if pool.kernels is not None:   # zeros for the padding, the window after the real inputs in place
            pool.kernels.pool_conv_prompt(out, pool.windows, pool.conv_stash, pool.conv_pending, x, weight, bias,
                                          meta=pool.prompt_meta, layer=li, capacity=pool.capacity, silu=silu)
            return out
        final = _torch_window(pool, li, pool.prompt_index, FINAL, 0, batch.bucket, x, weight, bias, silu, out,
                              batch.count_t)
        pool.windows[li].index_copy_(0, pool.prompt_index, final[None])
        out.copy_(torch.where(batch.valid_t[:, None], out, torch.zeros((), dtype=out.dtype, device=out.device)))
        return out
    if batch.round:
        cols = batch.width + 1
        pool._round_rows(batch.rows)
        if cols > pool.capacity:
            raise ValueError(f"a round of {cols} columns in a pool of verify rows up to {pool.capacity} (widest)")
        if pool.kernels is not None:
            pool.kernels.pool_conv(out, pool.windows, pool.conv_stash, pool.conv_pending, None, x, weight, bias,
                                   starts=batch.starts_t, slots=batch.slots_t, table=pool.table, rows=batch.rows,
                                   kind=STASH, layer=li, layers=1, capacity=pool.capacity, silu=silu)
            return out
        sequences = pool.table[:batch.rows].long()
        rows_at = torch.where(sequences < 0, pool.spare, sequences)
        for r, (first, count) in enumerate(_round_spans(batch)):
            _torch_window(pool, li, rows_at[r:r + 1], STASH, first, count, x, weight, bias, silu, out)
        _unbound_zero(torch, out, sequences, batch)
        return out
    plan = pool._plan(batch)
    rows, meta, prompts, index = plan["rows"], plan["conv"], plan["prompts"], plan["index"]
    if pool.kernels is not None:
        pool.kernels.pool_conv(out, pool.windows, pool.conv_stash, pool.conv_pending, None, x, weight, bias, meta=meta,
                               rows=batch.rows, kind=STASH, layer=li, layers=1, capacity=pool.capacity, silu=silu)
        if len(prompts) > 1 and hasattr(pool.kernels, "conv_segments_rows"):   # one launch, each row's bits
            found = [rows[r] for r in prompts]
            index = torch.tensor([i for _, i, _, _ in found], dtype=torch.int64, device=pool.device)
            windows = pool.windows[li].index_select(0, index).contiguous()
            finals = _final_store(pool, li, len(found), windows.dtype)
            starts = torch.tensor([[first, count] for _, _, first, count in found], dtype=torch.int32,
                                  device=pool.device)
            pool.kernels.conv_segments_rows(out, windows, finals, x, starts, weight, bias, silu=silu,
                                            widest=max(count for _, _, _, count in found))
            for r, (sequence, _, _, _) in enumerate(found):
                pool.final_windows.setdefault(sequence, {})[li] = finals[r]
            return out
        store = _final_store(pool, li, len(prompts), torch.float32)
        for k, r in enumerate(prompts):
            sequence, i, first, count = rows[r]
            span = slice(first, first + count)
            final = store[k]
            pool.kernels.conv_segments(out[span], pool.windows[li, i], final, x[span], weight, bias, silu=silu)
            pool.final_windows.setdefault(sequence, {})[li] = final
        return out
    marked = set(prompts)
    for r, (sequence, i, first, count) in enumerate(rows):
        prompt = r in marked   # the batch's phase (PoolStates._plan), never the row's length
        final = _torch_window(pool, li, index[r:r + 1], FINAL if prompt else STASH, first, count, x, weight, bias, silu,
                              out)
        if prompt:
            pool.final_windows.setdefault(sequence, {})[li] = final
    return out


def _final_store(pool, li, count, dtype):
    """[count][channels][span] of the pool's own store for layer li's prompt rows' final windows, held from the step to
    the commit (accept() copies them in): made once (grown where a step has more prompt rows), so no window a step made
    outlives it in Core's step pool."""
    torch = pool.torch
    store = getattr(pool, "_finals_store", None)
    if store is None or store.shape[1] < count or store.dtype != dtype:
        rows = max(count, 4, store.shape[1] if store is not None else 0)
        store = pool._finals_store = torch.empty(pool.windows.shape[0], rows, pool.channels, pool.span, dtype=dtype,
                                                 device=pool.device)
    return store[li, :count]


# -- the torch formula (the fallback, and the CPU's) -------------------------------------------------------------------
def _views(pool, half):
    """key [capacity][key heads][keys], decay [capacity][heads] ([capacity][heads][keys] where the pool decays a key
    row each: decay_keys), delta [capacity][heads][values] of a stash half."""
    c, kh, h = pool.capacity, pool.key_heads, pool.heads
    rows = pool.keys if getattr(pool, "decay_keys", False) else 1
    a, b = c * kh * pool.keys, c * h * rows
    decay = half[a:a + b].view(c, h, rows) if rows > 1 else half[a:a + b].view(c, h)
    return (half[:a].view(c, kh, pool.keys), decay, half[a + b:a + b + c * h * pool.values].view(c, h, pool.values))


def _replay(pool, torch, S, key, decay, delta, n):
    """S [.., heads, keys, values] after the first n (a device scalar) stashed steps: every step computed, kept where
    its column is below n, so the shapes are fixed."""
    ratio = pool.heads // pool.key_heads
    for c in range(pool.capacity):
        kc = key[..., c, :, :].repeat_interleave(ratio, dim=-2)
        d = delta[..., c, :, :]
        if getattr(pool, "decay_keys", False):   # each key row its own factor
            step = S * decay[..., c, :, :, None] + kc[..., :, :, None] * d[..., :, None, :]
        else:
            step = S * decay[..., c, :][..., :, None, None] + kc[..., :, :, None] * d[..., :, None, :]
        S = torch.where(n > c, step, S)
    return S


def _torch_state(pool, li, index, kind, first=0, count=0, inputs=None, args=None, out=None, scratch=None, slot=0):
    """One row of the torch formula (the kernel's semantics: pending applied, then the row's kind); index [1] int64 of
    its sequence, slot the row's place in the scratch."""
    torch = pool.torch
    states, stash, control = pool.states[li], pool.stash[li], pool.control[li]
    S = states.index_select(0, index)[0]
    row = stash.index_select(0, index)[0]
    key, decay, delta = _views(pool, row[:pool.half])
    pending = control.index_select(0, index)[0, 0].clamp(0, pool.capacity)
    S = _replay(pool, torch, S, key, decay, delta, pending)
    states.index_copy_(0, index, S[None])
    control.index_fill_(0, index, 0)
    if kind == FLUSH or count <= 0:
        return
    if kind == CHECKPOINTS:
        scratch[slot, 0] = S.reshape(-1)
    elif kind == RECOMPUTE:
        scratch[slot] = S.reshape(-1)
    q, k, v, g, b = inputs
    epsilon, scale, normalize_keys, normalize_queries = args[:4]
    linear = len(args) > 4 and args[4]
    ratio = pool.heads // pool.key_heads
    for t in range(count):
        at = first + t
        kv, qv = k[at].float(), q[at].float()
        ik = 1.0 / torch.sqrt((kv * kv).sum(-1) + epsilon) if normalize_keys else torch.ones_like(kv[:, 0])
        iq = (1.0 / torch.sqrt((qv * qv).sum(-1) + epsilon) if normalize_queries else torch.ones_like(qv[:, 0])) * scale
        kn = kv * ik[:, None]                                       # [key heads][keys]
        kh, qh = kn.repeat_interleave(ratio, 0), (qv * iq[:, None]).repeat_interleave(ratio, 0)
        e = torch.exp(g[at].double()).float()                       # [heads], or [heads][keys] (decay_keys)
        if e.dim() == 2:   # a decay a key row: the rows decayed first, then the delta rule over them
            S = S * e[:, :, None]
            x = (kh[:, :, None] * S).sum(1)
            d = b[at][:, None] * (v[at].float() if linear else v[at].float() - x)
            out[at] = (qh[:, :, None] * S).sum(1) + (qh * kh).sum(-1)[:, None] * d
            S = S + kh[:, :, None] * d[:, None, :]
            if kind in (STASH, RECOMPUTE) and t < pool.capacity:
                key[t], decay[t], delta[t] = kn, e, d
            if kind == CHECKPOINTS and t < pool.capacity:
                scratch[slot, t + 1] = S.reshape(-1)
            continue
        x = (kh[:, :, None] * S).sum(1)                             # k . S, [heads][values]
        y = (qh[:, :, None] * S).sum(1)
        d = b[at][:, None] * (v[at].float() if linear else v[at].float() - e[:, None] * x)
        out[at] = e[:, None] * y + (qh * kh).sum(-1)[:, None] * d
        S = S * e[:, None, None] + kh[:, :, None] * d[:, None, :]
        if kind in (STASH, RECOMPUTE) and t < pool.capacity:
            key[t], decay[t], delta[t] = kn, e, d
        if kind == CHECKPOINTS and t < pool.capacity:
            scratch[slot, t + 1] = S.reshape(-1)
    if kind in (STASH, RECOMPUTE):
        stash.index_copy_(0, index, row[None])
    if kind == FINAL:
        scratch[slot] = S.reshape(-1)


def _torch_recompute(pool, index, slot, n):
    """The recompute commit of one round row: its start state advanced by n stashed steps, every layer."""
    torch = pool.torch
    S = pool.starts[:, slot].view(len(pool.layers), pool.heads, pool.keys, pool.values)
    halves = pool.stash.index_select(1, index)[:, 0, :pool.half]
    views = [_views(pool, halves[li]) for li in range(len(pool.layers))]
    key, decay, delta = (torch.stack([v[j] for v in views]) for j in range(3))
    S = _replay(pool, torch, S, key, decay, delta, n)
    pool.states.index_copy_(1, index, S[:, None])


def _torch_window(pool, li, index, kind=FLUSH, first=0, count=0, x=None, weight=None, bias=None, silu=True, out=None,
                  real=None):
    """One row of the convolution in torch: pending inputs shifted in, then the row (STASH: its inputs stashed; FINAL:
    the window after it returned, after its first `real` inputs where real ([1] int64 on the device) is given)."""
    torch = pool.torch
    windows, stash, pending = pool.windows[li], pool.conv_stash[li], pool.conv_pending[li]
    window = windows.index_select(0, index)[0]
    inputs = stash.index_select(0, index)[0]
    n = pending.index_select(0, index)[0, 0].clamp(0, pool.capacity)
    for c in range(pool.capacity):
        window = torch.where(n > c, torch.cat([window[:, 1:], inputs[c][:, None]], 1), window)
    windows.index_copy_(0, index, window[None])
    pending.index_fill_(0, index, 0)
    if kind == FLUSH or count <= 0:
        return None
    xs = x[first:first + count].float()
    padded = torch.cat([window.T, xs])
    base = bias if bias is not None else torch.zeros_like(weight[:, 0])
    # A decode or verify row a token at a time: a token's bits are then those it has in any row (a CPU's vector math
    # rounds a tensor's tail elements its own way); a prompt row at once.
    spans = [(t, 1) for t in range(count)] if kind == STASH else [(0, count)]
    d = pool.dilation   # tap i of token t reads padded[t + i d]: x[t - (kernel - 1 - i) d]
    for t, tokens in spans:
        acc = base[None, :].expand(tokens, -1)
        for i in range(pool.width):
            acc = acc + weight[:, i] * padded[t + i * d:t + i * d + tokens]
        out[first + t:first + t + tokens] = (torch.nn.functional.silu(acc) if silu else acc).to(out.dtype)
    if kind == STASH:
        inputs[:count] = xs
        stash.index_copy_(0, index, inputs[None])
        return None
    if real is not None:   # the window after the row's real inputs: padded[real .. real + span - 1]
        at = real + torch.arange(pool.span, dtype=torch.int64, device=padded.device)
        return padded.index_select(0, at).T.contiguous()
    return padded[-pool.span:].T.contiguous()
