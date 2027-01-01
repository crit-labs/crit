"""Block-sparse attention: an indexer scores the complete blocks of positions before a token and the token reads its best ones within a budget, and its own block.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `indexed_attention`
and composes the block indexed-attention a layout names (README.md)."""
from crit_plugins.arithmetic import ALONE, CALL, kept
from crit_plugins.fused import kernel_bits

from ..template.blocks import _tensor
from ..attention.attention import Attention


INDEXER = {"heads": "indexer_n_heads", "kv_heads": "indexer_kv_heads", "dim": "indexer_head_dim",
           "budget": "indexer_budget", "block": "indexer_compress_ratio"}


class _BlockPlan:
    """One step's block bookkeeping, shared by its indexed layers (they keep one pool, so one set of slots): the
    tokens that end a block (`at`: their indices, None for every token), the slots of each such block's earlier
    positions (`previous` [n][block - 1], oldest first; None where the model keeps them in a window), the position it
    starts at (`starts`), the pool's row its key is written at (`target`: the token's own; -1 where a round's or a
    captured chunk's token ends none), and what
    selection reads: per row of a step (first token, end, blocks complete after it, the rows of its blocks' keys),
    or for a round `keys` [rows][blocks] and `ends` [tokens], for a captured prompt chunk `keys` [blocks] and `ends`
    [tokens]."""
    __slots__ = ("at", "previous", "starts", "target", "rows", "keys", "ends")


class IndexedAttention(Attention):
    """Block-sparse softmax attention: an indexer picks the KV blocks each token reads. A captured round's selection
    reads the round's rows as rows x (width + 1) (_scores over [rows][blocks] keys), so where it selects its layers
    verify rectangular rounds only (packs_rounds False: model-template's round_problems(packed=True) names it).

    The sequence's positions lie in blocks of `block` positions from position 0. A token at position p reads the
    complete blocks an indexer picks for it, up to budget / block of them, and the block it lies in (its tail), so a
    token with no more complete blocks than that reads every position up to its own: plain causal attention below
    the budget. The indexer projects each token's row to index queries (several heads) and one raw index key; a
    complete block's key is the mean of its positions' raw keys, normed and rotated at the block's first position; a
    token scores a block by the sum over its index heads of relu(query . key) / sqrt(dim), queries normed and rotated
    at the token's position, and keeps its highest-scoring blocks (crit's canonical choice: ties to the lower block).

    Keys: the layers keep one pool of keys only (`pools`), which follows a sequence exactly as its KV does, through
    steps, rounds, forks and truncations: a block's key is rewritten whenever its last position is computed again. In
    a model with recurrent layers (`by_block`) it holds a row a block, its key, and the raw keys of the last
    block - 1 positions are a convolution window of the recurrence slot's (a block's mean is the causal convolution of
    `block` taps of 1 / block at its last position), which steps, rounds, forks and kept places carry as they carry
    the layers' states. Such a model resumes a sequence only where its states stand; another resumes one at any
    position, inside a block too, so there the pool holds a row a position: its raw key, and at a block's last
    position, once the block is complete, the block's key in its place (the raw key of a block's last position is read
    by nothing else).

    Selection runs on crit's kernel sparse-indexer where it loads and takes the indexer's shape (the keys read in
    place through their slots), else in torch a token at a time, so a token's blocks never depend on the tokens
    beside it. A prompt step's tokens are scored in groups whose scores fit `score_bytes` (a token's scores are one
    FP32 a block, and the choice works on a wider copy of them: a 4,096-token step over 50,000 blocks would hold
    gigabytes at once), which changes no choice: each token's is its own. A captured prompt chunk (Core's prompt
    graphs) plans its blocks on the device at the bucket's shapes, from the page table its pool staged, and scores
    every block the pool can hold with the kernel (a token's blocks are the ones before it, as in a step), so its
    launches are the same whatever the chunk's place in its sequence; without the kernel the model runs its chunks
    eager (`captures_prompts`). Exactness: the kernel scores a token and a block in an order of their own whatever
    the call holds, for decode and prompt rows alike. torch's product of a token's queries with its row's keys
    follows how many keys the row holds, so where the model's rows_alone (strict) every token of a step is scored
    against every block the pool can hold, as a round's are (a key past its blocks masked): one shape for decode,
    verify, round and prompt rows, so a prompt token has the bits of the same token decoded; else against its row's
    complete blocks. Where no sequence the engine serves can pass the budget (its KV pool holds no more blocks) the block is
    its base: no index keys, no block lists. Otherwise every token's attention reads a block list, below the budget
    too, so a row's arithmetic is one whatever shares its step. Config keys (the spec's `config` renames them):
    indexer_n_heads, indexer_kv_heads (1), indexer_head_dim, indexer_budget, indexer_compress_ratio; the spec's
    `indexer` is the indexer's tensor prefix under the attention's (indexer.)."""

    # Whether a token always reads its own block beside the picks, also where the token completes it, and so never
    # scores it (a family's rule). Off: a block a token completes competes with the others.
    keeps_own = False
    open = None              # the window pool of the last positions' raw keys, where the index holds a row a block
    score_bytes = 64 << 20   # the most a group of a step's tokens holds in scores and their sort keys at once

    @classmethod
    def _config(cls, model, spec):
        names = {**INDEXER, **(spec.get("config") or {})}
        found = {key: int(model.setting(name) or 0) for key, name in names.items()}
        if min(found.values()) < 1 or found["kv_heads"] != 1 or found["budget"] % found["block"]:
            raise ValueError("model-template: an indexed attention takes the config's " + ", ".join(
                f"{name}={found[key]}" for key, name in names.items()) + ": positive, one index key head, the budget "
                "a multiple of the block")
        found["sparse"] = model.kv_tokens // found["block"] > found["budget"] // found["block"]
        return found

    @classmethod
    def pools(cls, model, spec, layers):
        found = cls._config(model, spec)
        if not found["sparse"]:
            return []
        key = "index" if not spec.get("pool") else f"{spec['pool']}-index"
        keys = {"key": key, "kind": "keys", "layers": list(layers), "heads": 1, "dim": found["dim"]}
        if not cls.by_block(model, spec, found["block"]):
            return [keys]
        return [{**keys, "stride": found["block"]},
                {"key": f"{key}-open", "kind": "window", "layers": list(layers), "channels": found["dim"],
                 "kernel": found["block"]}]

    @staticmethod
    def by_block(model, spec, block):
        """Whether the index holds a row a block and a window the raw keys before it (the class's Keys): in a model
        whose recurrent layers fill the recurrence slot, over a kv_cache plugin with kv:stride, for blocks the
        convolutions take (2 to 8 taps). Not the draft layer's, whose rows are written from the token after."""
        return (not spec.get("pool") and "linear_attention" in model.kinds and 2 <= block <= 8
                and "kv:stride" in model.slot_facts("kv_cache"))

    def __init__(self, model, layer, prefix, spec):
        super().__init__(model, layer, prefix, spec)
        m = self.m
        if self.window:
            raise ValueError("model-template: an indexed attention reads block lists, never a sliding window")
        found = self._config(m, spec)
        self.sparse, self.block, self.top = found["sparse"], found["block"], found["budget"] // found["block"]
        self.index_heads, self.index_dim = found["heads"], found["dim"]
        self.captures_prompts = True
        self.packs_rounds = not self.sparse       # a round's selection reads its rows as rows x (width + 1)
        if not self.sparse:
            return
        for slot, fact in (("attention", "attention:blocks"), ("kv_cache", "kv:keys")):
            if fact not in m.parts.facts(slot):
                raise ValueError(f"model-template: layer {layer} attends the blocks an indexer picks, and the "
                                 f"{slot} plugin does not provide {fact}")
        ip = prefix + spec.get("indexer", "indexer.")
        if m.matrices.rows(ip + "index_qk_proj") != (self.index_heads + 1) * self.index_dim:
            raise ValueError(f"model-template: {ip}index_qk_proj has {m.matrices.rows(ip + 'index_qk_proj')} rows, "
                             f"{self.index_heads} index heads and a key of {self.index_dim} take "
                             f"{(self.index_heads + 1) * self.index_dim}")
        self.index_qk = m.matrices.load([ip + "index_qk_proj"], "index_qk")
        self.index_q_norm = _tensor(m, ip + "q_layernorm.weight").float()
        self.index_k_norm = _tensor(m, ip + "k_layernorm.weight").float()
        self.index = "index" if self.pool == "kv" else f"{self.pool}-index"
        if any(d["key"] == f"{self.index}-open" for d in m.declared):
            self.open = f"{self.index}-open"
            self.windows = (self.open,)   # the state pools that follow the layer (model-template's layer_states)
            self.taps = m.torch.full((self.index_dim, self.block), 1.0 / self.block, dtype=m.torch.float32,
                                     device=m.device)
        self._selection()

    def _selection(self):
        """What choosing blocks takes, once the layer has its index pool, heads, dim, block and top: the kernel where
        it takes the indexer's shape, and the plans' constants."""
        m = self.m
        self.index_scale = self.index_dim ** -0.5
        self.kernel = m.kernel("sparse-indexer") if self._kernel_shape() else None
        # A kernel package with own_block also scores without weights (every head's 1: no tensor of ones a call).
        self._own_block = getattr(self.kernel, "own_block", None)
        self._block_plan = getattr(self.kernel, "block_plan", None)
        self._pooled_keys = getattr(self.kernel, "pooled_keys", None)
        # A kernel package whose selects write own_block's list themselves (own=): no launch of own_block's
        self._own_selects = tuple(getattr(self.kernel, "OWN_BLOCK", ()))
        # The plans' constant positions, made once: a block's earlier positions as offsets back from its last, and the
        # last position of every block the pool can hold (a captured round's and prompt chunk's keys)
        long = dict(dtype=m.torch.int64, device=m.device)
        self._back = m.torch.arange(self.block - 1, 0, -1, **long)
        self._block_ends = m.torch.arange(m.kv_tokens // self.block, **long) * self.block + (self.block - 1)
        # torch's scores at one shape for every row (the class's exactness): every block the pool can hold
        self.full_scores = self.kernel is None and m.rows_alone
        # A captured chunk scores every block the pool holds for each of its tokens: the kernel's work, which torch's
        # a token at a time is not at a bucket's size.
        self.captures_prompts = self.kernel is not None

    def _kernel_shape(self):
        """Whether crit's kernel sparse-indexer takes this indexer: a power of two of heads up to 128 of 64, 128 or
        256 values, on a CUDA device (its keys are the pool's own BF16 rows)."""
        heads = self.index_heads
        return (self.m.device.type == "cuda" and heads <= 128 and heads & (heads - 1) == 0
                and self.index_dim in (64, 128, 256))

    # -- the step's blocks ---------------------------------------------------------------------------------------------
    def _plan(self, ctx):
        key = ("blocks", self.index, self.block, self.top)
        plan = ctx.shared.get(key)
        if plan is None:
            make = self._round_plan if ctx.batch.round else self._prompt_plan if ctx.batch.prompt else self._step_plan
            plan = ctx.shared[key] = make(ctx)
        return plan

    def _step_plan(self, ctx):
        m, torch, batch, size = self.m, self.m.torch, ctx.batch, self.block
        pool, plan = m.pools[self.index], _BlockPlan()
        at, previous, starts, plan.rows = [], [], [], []
        for r in range(batch.rows):
            sequence, first, count, position = batch.row(r)
            table, page = pool.table(sequence), pool.page
            done = (position + count) // size   # the blocks complete once the row's tokens are in
            for b in range(position // size, done):
                last = b * size + size - 1
                at.append(first + last - position)
                if self.open is None:
                    previous.append([table[q // page] * page + q % page for q in range(b * size, last)])
                starts.append(b * size)
            keys = None
            if done > self.top:   # past the budget: the row's tokens choose among its blocks' keys
                pages = torch.tensor(table, dtype=torch.int64, device=m.device)
                # every block the pool can hold where the scores take one shape (full_scores: a page past the
                # sequence's read as its last one, its keys masked), else the row's complete blocks
                blocks = m.kv_tokens // size if self.full_scores else done
                where = torch.arange(blocks, dtype=torch.int64, device=m.device) * size + (size - 1)
                keys = self._stored(pool, pages[(where // page).clamp(max=len(table) - 1)] * page + where % page)
            plan.rows.append((first, first + count, done, keys))
        long = dict(dtype=torch.int64, device=m.device)
        plan.at = torch.tensor(at, **long)
        plan.previous = torch.tensor(previous, **long).view(len(at), size - 1) if self.open is None else None
        plan.starts = torch.tensor(starts, **long)
        plan.target = self._stored(pool, ctx.slots[self.index].index_select(0, plan.at))
        plan.keys = plan.ends = None
        return plan

    def _stored(self, pool, slots):
        """The index pool's rows at position slots: the slots, or where it holds a row a block the block's."""
        return slots if self.open is None else pool.stored_rows(slots)

    def _round_plan(self, ctx):
        """A round's tokens at fixed shapes, on the device alone: every token is treated as the end of the block of
        positions up to it, and writes that block's key only where it does end one."""
        m, torch, batch, size = self.m, self.m.torch, ctx.batch, self.block
        pool, plan = m.pools[self.index], _BlockPlan()
        p, rows = ctx.positions, batch.rows
        plan.at = None
        if self._block_plan is not None:   # one launch of the kernel's, the same values
            earlier, plan.starts, plan.target, plan.ends = self._block_plan(p, ctx.slots[self.index], size)
        else:
            earlier = p[:, None] - self._back[None, :]
            plan.starts = (p - (size - 1)).clamp(min=0)
            plan.target = torch.where((p + 1) % size == 0, ctx.slots[self.index], -1)
            plan.ends = ((p + 1) // size).to(torch.int32)
        # each token's earlier positions through its row's round slot, and every row's block ends through its own
        # (the pool reads one slot for each group of positions: no slot repeated)
        plan.previous = pool.slots_at(batch.slots_t, earlier, rows=batch.rows_t) if self.open is None else None
        plan.target = self._stored(pool, plan.target)
        blocks = self._block_ends.shape[0]
        plan.keys = self._stored(pool, pool.slots_at(batch.slots_t[:rows],
                                                     self._block_ends[None, :].expand(rows, blocks)))
        plan.rows = None
        return plan

    def _prompt_plan(self, ctx):
        """A captured prompt chunk's tokens at the bucket's shapes, on the device alone: the tokens that end a block
        are every `block`-th from the first that does (found from the chunk's frontier; one more than may fit, and a
        padding token: those write nothing), each block's earlier positions and every block's key through the page
        table the pool staged."""
        m, torch, batch, size = self.m, self.m.torch, ctx.batch, self.block
        pool, plan = m.pools[self.index], _BlockPlan()
        long = dict(dtype=torch.int64, device=m.device)
        bucket = batch.bucket
        at = (size - 1 - batch.frontier_t) % size + torch.arange(-(-bucket // size), **long) * size
        last = batch.frontier_t + at   # the positions that end a block
        plan.at = at.clamp(max=bucket - 1)
        plan.previous = pool.slots_at(None, last[:, None] - self._back[None, :]) if self.open is None else None
        plan.starts = last - (size - 1)
        plan.target = self._stored(pool, torch.where(at < batch.count_t,
                                                     ctx.slots[self.index].index_select(0, plan.at), -1))
        plan.keys = self._stored(pool, pool.slots_at(None, self._block_ends))
        plan.ends = ((ctx.positions + 1) // size).to(torch.int32)
        plan.rows = None
        return plan

    def _index_rows(self, h, ctx):
        """(queries, raw): the indexer's queries [tokens][index heads][dim], normed and rotated at their positions,
        and the tokens' raw index keys [tokens][dim]."""
        m, t = self.m, h.shape[0]
        qk = ctx.mm(h, self.index_qk)
        width = self.index_heads * self.index_dim
        q = m.norms.rms_norm_rope(qk[:, :width].reshape(t, self.index_heads, self.index_dim), self.index_q_norm,
                                  m.eps, ctx.positions, m.rope.freqs, offset=m.norm_offset, scale=m.rope.scale)
        return q, qk[:, width:]

    def _write_index(self, raw, ctx):
        """The step's raw index keys into the window, or at their positions, then the keys of the blocks its tokens
        complete: the mean of the block's raw keys in position order (the earlier ones the window's, or read back from
        the pool), normed and rotated at the block's first position."""
        m, torch = self.m, self.m.torch
        pool, plan, size, dim = m.pools[self.index], self._plan(ctx), self.block, self.index_dim
        n = plan.target.shape[0]
        if self.open is not None:   # every token's mean of the block of positions up to it; the window moves on
            pooled = m.recurrence.convolve(self.layer, raw, self.taps, None, m.pools[self.open], ctx.batch, None)
            if n and plan.at is not None:
                pooled = pooled.index_select(0, plan.at)
        else:
            pool.write(self.layer, ctx.slots[self.index], raw.reshape(-1, 1, dim), None)   # the projection's columns
            pooled = self._pooled(pool, plan, raw) if n else None
        if not n:
            return
        if pooled is None:
            earlier, _ = pool.rows_at(self.layer, plan.previous, dtype=raw.dtype)
            own = raw if plan.at is None else raw.index_select(0, plan.at)
            group = torch.cat([earlier.view(n, size - 1, dim), own[:, None, :]], dim=1)
            pooled = m.norms.stream_sum(group, scale=1.0 / size, out_dtype=raw.dtype)
        key = m.norms.rms_norm_rope(pooled[:, None, :], self.index_k_norm, m.eps, plan.starts, m.rope.freqs,
                                    offset=m.norm_offset, scale=m.rope.scale)
        pool.write(self.layer, plan.target, key.contiguous(), None)

    def _pooled(self, pool, plan, raw):
        """The blocks' sums of _write_index in one launch of the kernel's pooled_keys (the earlier rows read where the
        pool stores them, the own rows as the projection gave them: no gathered copy, no stack), where that is the
        norms' stream_sum of the stack bit for bit: the norms plugin's stream_sum the kernel core's
        (crit_plugins.fused.kernel_bits) and the pool's rows the raw keys as written (its store in raw's dtype). Else
        None."""
        if self._pooled_keys is None or self.block < 2 or not kernel_bits(self.m.norms, "stream_sum"):
            return None
        store = pool.layer_pages(self.layer)[0]
        if store.dtype != raw.dtype or store.shape[-1] != self.index_dim:
            return None
        return self._pooled_keys(store.view(-1, self.index_dim), plan.previous, raw, 1.0 / self.block, raw.dtype,
                                 at=plan.at)

    # -- selection ---------------------------------------------------------------------------------------------------
    def _from(self, positions):
        """The positions the selection chooses from: the tokens' own, or with keeps_own the first of each token's
        block, from where its own block is incomplete, so every rule here lists it and none scores it."""
        return positions // self.block * self.block if self.keeps_own else positions

    def _ends(self, plan, positions):
        """The blocks each token chooses among: the plan's, those complete at the token, or with keeps_own (positions
        _from's) the ones before its own."""
        return (positions // self.block).to(self.m.torch.int32) if self.keeps_own else plan.ends

    def _own(self, call, positions):
        """The own= keyword of the kernel's `call` (topk or select) where it writes own_block's list itself (the
        picks, then the token's own block, in its last launch: _tail's list with no launch of its own), else {}."""
        return {"own": (positions, self.block)} if call in self._own_selects else {}

    def _picked(self, picked, positions, call):
        """The block lists of a kernel `call`'s result: as it is where the call wrote them (_own), else _tail's."""
        return picked if call in self._own_selects else self._tail(picked, positions)

    def _tail(self, picked, positions):
        """The attention's block list of each token, [tokens][top + 1] int32: its chosen blocks (`picked`, the
        kernel's: ascending, -1 past them) and the block it lies in where that one is not complete, in block order,
        -1 last. The token's own block comes after every complete one, so it goes right after the chosen ones: no
        sort. In one launch of the kernel's own_block where it has it, else in torch: the same list."""
        if self._own_block is not None:
            return self._own_block(picked, positions, self.block)
        torch, size = self.m.torch, self.block
        tail = torch.where((positions + 1) % size != 0, positions // size, -1).to(torch.int32)
        both = torch.cat([picked.to(torch.int32), torch.full_like(tail, -1)[:, None]], dim=1)
        return both.scatter_(1, (picked >= 0).sum(dim=1, keepdim=True), tail[:, None])

    def _workspace(self, device, blocks):
        """The kernel selection's FP32 scores buffer: score_bytes whatever the step holds, or one token's scores over
        its `blocks` where score_bytes holds fewer. Sized to the step's tokens and blocks (the kernel's own default)
        it took another size at every prompt chunk as the sequence grew, and Core's step pool kept a segment of each,
        so a long prompt's segments came to several times the tensors they held, past the step arena."""
        return self.m.torch.empty(max(self.score_bytes // 4, blocks), dtype=self.m.torch.float32, device=device)

    def _ones(self, tokens, device):
        """The kernel's head weights: every one 1, as None where the kernel takes that (no launch), else a tensor."""
        if self._own_block is not None:
            return None
        return self.m.torch.ones(tokens, self.index_heads, dtype=self.m.torch.float32, device=device)

    def _store(self, pool):
        """The pool's index keys in place for the kernel, [rows][dim]."""
        return pool.layer_pages(self.layer)[0].view(-1, self.index_dim)

    def _keys(self, pool, slots):
        """The index keys at `slots`, [..., dim]."""
        return pool.rows_at(self.layer, slots)[0].view(*slots.shape, self.index_dim)

    def _scores(self, q, keys, weights=None):
        """FP32 [tokens][blocks]: each token's scores of `keys` ([blocks][dim], or [rows][blocks][dim] for a round's
        rows of equal token counts), a token at a time and its heads summed in order, each times the token's weight
        of it where it has weights ([tokens][heads]), so a token's scores are its own."""
        torch = self.m.torch
        tokens = q.shape[0]
        run = tokens // keys.shape[0] if keys.dim() == 3 else 0
        q, keys = q.float(), keys.float()
        out = []
        for t in range(tokens):
            found = torch.relu(q[t] @ (keys[t // run] if run else keys).transpose(0, 1))
            total = found[0] if weights is None else found[0] * weights[t, 0]
            for head in range(1, found.shape[0]):
                total = total + (found[head] if weights is None else found[head] * weights[t, head])
            out.append(total * self.index_scale)
        return torch.stack(out)

    def _select(self, q, ctx, weights=None):
        """The block list of every token of the step ([tokens][top + 1] int32); weights: FP32 [tokens][heads], each
        token's weights of its heads' scores (None: every one 1)."""
        from crit_plugins.device import every_block, topk_blocks
        m, torch, size = self.m, self.m.torch, self.block
        pool, plan, p = m.pools[self.index], self._plan(ctx), self._from(ctx.positions)
        store = self._store(pool) if self.kernel is not None else None
        if self.kernel is not None and weights is None:
            weights = self._ones(q.shape[0], q.device)
        of = lambda first, end: None if weights is None else weights[first:end].contiguous()  # noqa: E731
        if ctx.batch.round:
            if self.kernel is not None:
                ends = self._ends(plan, p)
                scores = self.kernel.scores(q.contiguous(), store, weights, ends, slots=plan.keys, past=False)
                return self._picked(self.kernel.topk(scores, ends, self.top, **self._own("topk", p)), p,
                                    "topk")
            return topk_blocks(self._scores(q, self._keys(pool, plan.keys), weights), self.top, p, size)
        if ctx.batch.prompt:   # a captured chunk: every block the pool holds, a token's own the ones before it
            if self.kernel is None:
                raise RuntimeError("model-template: a captured prompt chunk's blocks are scored by crit's kernel "
                                   "sparse-indexer, which this indexer's shape or device does not take")
            picked = self.kernel.select(q.contiguous(), store, weights, self._ends(plan, p), self.top,
                                        slots=plan.keys, workspace=self._workspace(q.device, int(plan.keys.shape[0])),
                                        **self._own("select", p))
            return self._picked(picked, p, "select")
        found = []
        for first, end, done, slots in plan.rows:
            positions = p[first:end]
            if slots is None:   # no more blocks than the budget: every complete block, whatever its score
                found.append(every_block(positions, self.top, size))
            elif self.kernel is not None:
                ends = ((positions + 1) // size).to(torch.int32)
                picked = self.kernel.select(q[first:end].contiguous(), store, of(first, end), ends,
                                            self.top, slots=slots,
                                            workspace=self._workspace(q.device, int(slots.shape[0])),
                                            **self._own("select", positions))
                found.append(self._picked(picked, positions, "select"))
            else:
                keys = self._keys(pool, slots)
                # a token's scores and the choice's keys of them are 12 bytes a block: tokens in groups within the
                # bound, each token's choice its own whatever its group
                group = max(1, self.score_bytes // (12 * slots.shape[0]))
                for at in range(first, end, group):
                    stop = min(at + group, end)
                    found.append(topk_blocks(self._scores(q[at:stop], keys, of(at, stop)), self.top, p[at:stop],
                                             size))
        return found[0] if len(found) == 1 else torch.cat(found)

    def exactness(self):
        """The level of its block selection's scores (crit_plugins.exactness; the class's description): on the kernel
        or with full_scores, decode rows row-exact and prompt rows exact; torch's scores over a row's own blocks
        otherwise follow how many the row holds (a verify window's, a round's, a prompt chunk's): repeatable. A
        layer that never passes the budget selects nothing: None."""
        if not self.sparse:
            return kept()
        if self.kernel is not None or self.full_scores:
            # an attention plugin that reads the blocks neighbouring prompt tokens list once for all of them: a prompt
            # row's sums then follow the lists beside it
            shares = getattr(self.m.attention, "shares_prompt_blocks", None)
            shared = shares is not None and shares(self.m.pools[self.pool], self.heads,
                                                  self.m.torch.bfloat16)
            return kept(ALONE, CALL if shared else ALONE)
        return kept(CALL, CALL)

    def write(self, h, ctx):
        q, gate = super().write(h, ctx)
        if self.sparse:
            self._write_index(self._index_rows(h, ctx)[1], ctx)
        return q, gate

    def forward(self, h, ctx):
        if not self.sparse:
            return super().forward(h, ctx)
        q, gate = super().write(h, ctx)
        queries, raw = self._index_rows(h, ctx)
        self._write_index(raw, ctx)
        return self.attend(q, gate, self.m.pools[self.pool], ctx.batch, ctx, h.shape[0], h.dtype,
                           blocks=self._select(queries, ctx), block_size=self.block)


BLOCKS = {"indexed-attention": IndexedAttention}
