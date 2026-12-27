"""The gated DeltaProduct recurrence in the recurrence slot: each token takes `steps` gated delta-rule updates of its
sequence's state (a product of generalized Householder transforms), the decay on its first, its query read on its
last.

The arithmetic is recurrent-state-recovery's pooled gated-delta recurrence (device_states: the column scan, the
deferred commit, the chunked prefill, crit's kernel recurrent-scans where it builds) over a sequence of `steps` sub-tokens
a token: the model hands the recurrence `steps` rows a token (keys, values and betas of each update; the decay on the
first and 0 after it; the query on the last and zeros before it) and reads every `steps`-th output. What changes is the
bookkeeping around it, which counts tokens where the state counts sub-tokens:

- the state lives in a pool of its own whose rows hold `steps` times the tokens (a verify window of w + 1 tokens is a
  row of steps * (w + 1) sub-tokens), so accept(sequence, n) keeps steps * n of them and a round's commit keeps
  steps * n_emitted columns;
- the causal convolution before it reads real tokens, so its window lives in a second pool (one unit state, the
  convolution's channels) that counts tokens as the model does;
- each batch a forward reads is its sub-token twin (StepBatch rows, a round's rows x columns, a captured prompt chunk's
  bucket and count, each times `steps`), made once a step and shared by the layers.

A pool made without steps (a model's declared convolution windows, heads = keys = values = 1) is the plain pool."""
from functools import cached_property
from pathlib import Path

from crit_plugins.arithmetic import ALONE, kept
from crit_plugins.device import StepBatch
from crit_plugins.memory import lasting

from ..recurrence import chunked_prefill as recurrence
from ..recurrence import device_states
from ..recurrence.slot import RecurrenceSlot, check_state, geometry_of, steps_of

HERE = Path(__file__).resolve().parents[1]   # the plugin's folder


class _RoundRows:
    """A captured round's rows as the recurrence reads them, `steps` sub-tokens a token: rows x steps (width + 1)
    columns, its slots the round's. tables: each sub-token's row and each row's first sub-token."""
    round, prompt, packed = True, False, False

    def __init__(self, batch, steps, tables):
        self.rows, self.width = batch.rows, steps * (batch.width + 1) - 1
        self.slots_t = batch.slots_t
        self.rows_t, self.starts_t = tables


class _PromptRows:
    """A captured prompt chunk as the recurrence reads it: a bucket of steps x the chunk's, its count steps x the
    chunk's real tokens."""
    round, prompt = False, True

    def __init__(self, batch, steps):
        self.sequence, self.frontier = batch.sequence, batch.frontier * steps
        self.count, self.bucket = batch.count * steps, batch.bucket * steps
        self._valid, self._steps = batch.valid_t, steps

    @cached_property
    def valid_t(self):
        """Each sub-token valid where its token is, made where the chunk's pass first reads it."""
        return self._valid.repeat_interleave(self._steps)


def _step_rows(batch, steps):
    """A StepBatch's sub-token twin: each row's tokens steps times, its phase its own (a decode row stays a decode
    row: its prefix commits by sub-tokens)."""
    rows = []
    for r in range(batch.rows):
        sequence, first, count, position = batch.row(r)
        rows.append((sequence, steps * position, steps * count, batch.phases[r]))
    return StepBatch.build(rows, batch.device)


class _View:
    """A round's commit view in sub-tokens: steps x the accepted columns of steps x (width + 1)."""

    def __init__(self, view, steps):
        self.rows, self.width = view.rows, steps * (view.width + 1) - 1
        self.n_emitted = view.n_emitted * steps


class HouseholderPool:
    """Every sequence's DeltaProduct state (a StatePool of sub-tokens) and convolution window (a StatePool of tokens),
    opened, closed, forked and committed together: the recurrence slot's pool interface in the model's tokens."""

    def __init__(self, states, windows, steps):
        self.inner, self.win, self.steps = states, windows, steps
        self.layers = states.layers
        self.heads, self.key_heads, self.keys, self.values = states.heads, states.key_heads, states.keys, states.values
        self.device, self.sequences, self.torch = states.device, states.sequences, states.torch
        self.channels, self.width, self.dilation = windows.channels, windows.width, windows.dilation
        self.kernels = states.kernels
        self._tables = {}   # a round's (rows, columns) in sub-tokens -> its tables, constants of the shape

    def sub_tokens(self, batch):
        """The batch the state pool reads, made once a pass: the layers share it (StepBatch.shared)."""
        if self.steps == 1:
            return batch
        key = ("householder-recurrence", self.steps)
        found = batch.shared.get(key)
        if found is None:
            if batch.round:
                found = _RoundRows(batch, self.steps, self._round_tables(batch.rows, self.steps * (batch.width + 1)))
            elif batch.prompt:
                found = _PromptRows(batch, self.steps)
            else:
                found = _step_rows(batch, self.steps)
            batch.shared[key] = found
        return found

    def _round_tables(self, rows, columns):
        """Each sub-token's row and each row's first sub-token of a round of `rows` rows of `columns` sub-tokens."""
        found = self._tables.get((rows, columns))
        if found is None:
            with lasting():
                row = self.torch.arange(rows + 1, device=self.device)
                found = row[:rows].repeat_interleave(columns), (row * columns).to(self.torch.int32)
            self._tables[(rows, columns)] = found
        return found

    # the sequences: both pools in step (the same index a sequence in each)
    @property
    def free(self):
        return self.inner.free

    @property
    def index(self):
        return self.inner.index

    @property
    def round_rows(self):
        return self.inner.round_rows

    @property
    def elastic(self):
        return self.inner.elastic

    def open(self, sequence):
        self.inner.open(sequence)
        try:
            self.win.open(sequence)
        except Exception:
            self.inner.close(sequence)
            raise

    def close(self, sequence):
        self.inner.close(sequence)
        self.win.close(sequence)

    def discard(self):
        self.inner.discard()
        self.win.discard()

    def fork(self, sequence, new):
        self.inner.fork(sequence, new)
        self.win.fork(sequence, new)

    def accept(self, sequence, count):
        self.inner.accept(sequence, self.steps * count)
        self.win.accept(sequence, count)

    def flush(self, sequence=None):
        self.inner.flush(sequence)
        self.win.flush(sequence)

    def state(self, layer, sequence):
        return self.inner.state(layer, sequence)

    def window(self, layer, sequence):
        return self.win.window(layer, sequence)

    def export_identity(self):
        return f"householder:{self.steps}:{self.inner.export_identity()}:{self.win.export_identity()}"

    def tier_views(self, sequence):
        return list(self.inner.tier_views(sequence)) + list(self.win.tier_views(sequence))

    # captured prompt chunks
    def stage_prompt(self, batch):
        self.inner.stage_prompt(self.sub_tokens(batch))
        self.win.stage_prompt(batch)

    def commit_prompt(self, batch):
        self.inner.commit_prompt(self.sub_tokens(batch))
        self.win.commit_prompt(batch)

    # captured rounds
    def bind(self, slot, sequence):
        self.inner.bind(slot, sequence)
        self.win.bind(slot, sequence)

    def unbind(self, slot):
        self.inner.unbind(slot)
        self.win.unbind(slot)

    def move(self, source, target):
        self.inner.move(source, target)
        self.win.move(source, target)

    def commit_round(self, view):
        self.inner.commit_round(_View(view, self.steps))
        self.win.commit_round(view)


class HouseholderRecurrence(RecurrenceSlot):
    """recurrent-state-recovery's device form over sub-tokens (module docstring); the host form the token-by-token
    recurrence of the sub-tokens."""
    prompt = "two_pass"
    HOST_EXACTNESS = kept(ALONE, ALONE)

    def __init__(self, steps=1, exact_rows=device_states.DEFAULT_EXACT_ROWS, chunk_fp32=True, commit="deferred",
                 kernels=True, folder=HERE, prefill="auto", scan="pool-delta-pipe"):
        super().__init__("householder-recurrence", folder, exact_rows, commit, kernels, prefill, scan, chunk_fp32)
        self.steps = int(steps)

    def householder(self, steps):
        """The model's updates a token (its block's Householder updates a token), before its pools are made."""
        if int(steps) < 1:
            raise ValueError("a token takes one update or more")
        self.steps = int(steps)

    def prefill(self, state, steps, geometry):
        geometry = geometry_of(geometry)
        outputs, state = recurrence.sequential(check_state(state, geometry), steps_of(steps), geometry)
        return [list(o) for o in outputs], tuple(state)

    def pool(self, layers, heads, keys, values, device, sequences=None, widest=0, conv=None, key_heads=None, rows=None):
        if self.steps == 1 or (heads, keys, values) == (1, 1, 1) or conv is None:
            return super().pool(layers, heads, keys, values, device, sequences, widest, conv, key_heads, rows)
        states = super().pool(layers, heads, keys, values, device, sequences, self.steps * (widest + 1) - 1, None,
                              key_heads, rows)
        windows = super().pool(layers, 1, 1, 1, device, sequences, widest, conv, None, rows)
        return HouseholderPool(states, windows, self.steps)

    def round_problems(self, packed=False):
        found = super().round_problems(packed)
        if packed:
            found = found + ["a packed round's rows hold other counts a row; the sub-token twin of a round is made for "
                             "rectangular rounds"]
        return found

    def forward(self, layer, query, key, value, log_decay, beta, pool, batch, geometry, out=None):
        if isinstance(pool, HouseholderPool):
            return device_states.forward(layer, query, key, value, log_decay, beta, pool.inner,
                                         pool.sub_tokens(batch), geometry, None, self.chunk_fp32, self.prompt, out)
        return super().forward(layer, query, key, value, log_decay, beta, pool, batch, geometry, out)

    def convolve(self, layer, x, weight, bias, pool, batch, activation="silu", out=None):
        if isinstance(pool, HouseholderPool):
            pool = pool.win
        return device_states.convolve(layer, x, weight, bias, pool, batch, activation, out)
