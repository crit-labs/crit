"""A drafter technique's own cache of the target's committed positions, which its draft head keeps per round slot: the
target's feature rows of each verify column (the tapped rows, then the final-normed row: residual.py), and per draft
layer the keys and values the drafter makes of the committed positions' rows (its `cache_rows`).

A layer that reads only a window of positions keeps a ring of R = window + block positions instead of every position,
each position written at p % R and p % R + R, so any span of up to R positions reads as one contiguous run of columns,
and one column more (2R) that no read reaches, where catch-up's unused columns land (`ring`, `columns`, `spots`,
`columns_at`, `beside`, `span`, `runs`). A prompt's rows are written as its chunks run (`prompt`), into the session,
and copied into the slot it decodes in (`seed_session`); each round's committed positions are written from the kept
feature rows (`catch_up`).

The drafter technique's head extends FeatureCache and gives `cache_rows(taps, positions, prompt=False, tokens=None)`:
per draft layer (k, v), each [n][kv heads][head dim] BF16, of the feature rows `taps` [n][width] at `positions` [n].
A head whose rows also read the token after each position (`next_token`: an autoregressive drafter's input pairs a
position's taps with the token that follows it) gets them as `tokens` [n]; a prompt's last position, whose next token
is not known yet, is written by the first round's catch-up instead.

Every other head's prompt rows are part of a captured prompt chunk: the model's chunk forward calls `cache_rows(taps,
positions, prompt=True)` over the bucket's rows inside the graph, so with prompt=True it reads its arguments' device
tensors alone (nothing on the host, no shape that follows a value) and a row's result is its own whatever rows stand
beside it; `keep` then places the chunk's real rows from the graph's outputs, with host slices alone."""


def ring(window, block, tokens):
    """The ring a layer that reads `window` positions before a block of `block` keeps (R = window + block), where its
    doubled ring is smaller than `tokens` positions, else 0 (the layer keeps every position)."""
    r = int(window) + int(block) if window else 0
    return r if r and 2 * r + 1 < tokens else 0


def columns(r, tokens):
    """A layer's cache columns a round slot: its ring twice and one no read reaches (r), else `tokens` positions."""
    return 2 * r + 1 if r else tokens


def spots(torch, r, tokens, positions):
    """The columns a layer keeps positions [n] at: its own (r == 0); in a ring p % r and p % r + r, the slot's last
    position (tokens - 1: catch-up's unused columns) the column no read reaches."""
    if not r:
        return (positions,)
    unused, at = positions == tokens - 1, positions % r
    return tuple(torch.where(unused, torch.full_like(at, 2 * r), at + o) for o in (0, r))


def columns_at(torch, r, tokens, positions):
    """spots() as one index tensor, [n] (r == 0) or [2][n] (a ring's two columns of each position): what put()
    writes a layer's rows at in one indexed write a tensor."""
    if not r:
        return positions
    at = positions % r
    return torch.where(positions == tokens - 1, 2 * r, torch.stack([at, at + r]))


def beside(slots, at):
    """The slots [n] of positions as the index put() writes with beside their columns `at` (columns_at): of at's
    shape, in memory of its own. An indexed write on CUDA copies an index whose strides are not the others' (slots
    broadcast over a ring's [2][n] columns) at every write; made here once, it serves every write at those
    positions."""
    return slots if slots.shape == at.shape else slots.expand_as(at).contiguous()


def runs(r, tokens, first, count):
    """Positions first .. first + count - 1 as a layer keeps them, in slices: [(its columns, the positions' rows
    counted from `first`)], the columns spots() gives each position. A ring holds the last r of them (distinct
    columns), each in both of its halves."""
    if not r:
        return [(slice(first, first + count), slice(0, count))]
    found, row, end = [], max(0, count - r), count
    if first + count == tokens:   # the slot's last position: the column no read reaches
        found.append((slice(2 * r, 2 * r + 1), slice(count - 1, count)))
        end -= 1
    start = (first + row) % r
    head = min(end - row, r - start)   # up to the ring's end, then on from its start
    for at, taken, n in ((start, row, head), (0, row + head, end - row - head)):
        if n > 0:
            found += [(slice(at + o, at + o + n), slice(taken, taken + n)) for o in (0, r)]
    return found


def span(r, first, last):
    """Positions first .. last (last - first < r) as the columns they are read at (a ring's: one contiguous span)."""
    if not r:
        return first, last
    shift = first - first % r
    return first - shift, last - shift


def positions_of(torch, r, first, last, count):
    """The position each of a slot's `count` columns holds within the span first .. last (both [rows]) read as
    span() gives it, -1 for a column outside it: [rows][count] (a mask over the columns of a span that differs per
    query, built from it)."""
    a, b = span(r, first, last)
    c = torch.arange(count, device=first.device)[None, :]
    inside = (c >= a[:, None]) & (c <= b[:, None])
    return torch.where(inside, first[:, None] + (c - a[:, None]), torch.full_like(c, -1))


def matmul(model, x, matrix, prompt=False):
    """x [n][in] times a matrix the projections slot holds: FP32 [n][out]. prompt: a prompt chunk's rows, one prompt
    call however few (a short chunk's rows the bits of the same rows in a longer one); else a round's draft rows, in
    one call too: a decode call where the matrix takes them in one, else a prompt call (the drafter's own rows: their
    bits change no verified token)."""
    rows, n = model.rows, x.shape[0]
    return rows.matmul(x.to(model.torch.bfloat16).contiguous(), matrix, [(0, n, prompt or n > rows.most(matrix))]).float()


def rotate(x, positions, freqs, scale):
    """x [n][heads][dim] turned at positions [n] by inverse frequencies `freqs` (the halves rotated, cos and sin
    scaled by the rope table's attention factor `scale`)."""
    import torch
    angle = positions.float()[:, None] * freqs
    cos, sin = (angle.cos() * scale)[:, None, :], (angle.sin() * scale)[:, None, :]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def rope_of(config, head_dim, device):
    """(inverse frequencies, attention factor) of the drafter's own rope parameters (attention-state's table)."""
    from .model import Rope
    from crit_core.model import parse_model_config
    from crit_models.config import architecture
    table = Rope(architecture(parse_model_config(config)), head_dim, device)
    return table.freqs, table.scale


def cache_bytes(rings, rows, tokens, kv_heads, head_dim):
    """Every layer's keys and values (`rings`: each layer's ring, 0 for every position), a round slot's columns each,
    BF16."""
    return int(sum(columns(r, tokens) for r in rings) * 2 * rows * kv_heads * head_dim * 2)


class FeatureCache:
    """The feature rows and per-layer cache of round slots 0 .. rows - 1 (`cols` verify columns a round, `width` feature
    values a column, `rings` each layer's ring, `tokens` positions a slot)."""

    def __init__(self, torch, device, rows, cols, width, kv_heads, head_dim, rings, tokens):
        self.torch, self.device, self.rows, self.cols, self.tokens = torch, device, rows, cols, tokens
        self.rings, self.kv_heads, self.head_dim = list(rings), kv_heads, head_dim
        bf16 = torch.bfloat16
        self.features = torch.zeros(rows, cols, width, dtype=bf16, device=device)
        shapes = [(rows, kv_heads, columns(r, tokens), head_dim) for r in self.rings]
        self.k = [torch.zeros(shape, dtype=bf16, device=device) for shape in shapes]
        self.v = [torch.zeros(shape, dtype=bf16, device=device) for shape in shapes]
        self.slots = torch.arange(rows, device=device)

    def session_bytes(self, tokens):
        """The device bytes a session's cache rows take until it holds a round slot (keep), for a prompt of `tokens`
        tokens: a full layer's grow with the prompt, made whole in the step of its first chunk."""
        return cache_bytes(self.rings, 1, tokens, self.kv_heads, self.head_dim)

    next_token = False   # whether cache_rows reads the token after each position

    def cache_rows(self, taps, positions, prompt=False, tokens=None):
        raise NotImplementedError

    def put(self, i, slots, positions, k, v, at=None):
        """Layer i's rows k, v [n][kv][dim] into the slots' cache at positions (both [n]); at: the columns of those
        positions (columns_at) where the caller holds them already (several layers of one ring written at the same
        positions), `slots` then best the slots beside them (beside), held with them. One indexed write a tensor: a
        ring's two columns of a position are one index [2][n], which the rows broadcast over, on the cache seen as
        [slots][columns][kv][dim] (the indices side by side)."""
        if at is None:
            at = columns_at(self.torch, self.rings[i], self.tokens, positions)
        slots = beside(slots, at)
        self.k[i].transpose(1, 2)[slots, at] = k
        self.v[i].transpose(1, 2)[slots, at] = v

    def write(self, slots, positions, rows):
        """rows (from cache_rows) into the slots' cache at positions (both [n]): the positions' columns, and the
        slots beside them, once a ring, whatever the layers that keep it."""
        held = {}
        for i, (k, v) in enumerate(rows):
            r = self.rings[i]
            if r not in held:
                at = columns_at(self.torch, r, self.tokens, positions)
                held[r] = beside(slots, at), at
            self.put(i, held[r][0], positions, k, v, held[r][1])

    def seed_feature(self, slot, hidden):
        self.features[slot, 0].copy_(hidden)

    def seed_session(self, slot, session):
        """The prompt's cache rows (prompt) into round slot `slot`."""
        found = getattr(session, "draft_rows", None)
        if found is not None:
            for i in range(len(self.rings)):   # a ring layer's whole ring, a full layer's prompt positions
                n = found[0][i].shape[1]
                self.k[i][slot, :, :n] = found[0][i]
                self.v[i][slot, :, :n] = found[1][i]
        session.draft_rows = None

    def prompt(self, rows, hidden):
        """The cache rows of prompt positions (`rows`: (session, first position, count, first row of `hidden`)), kept
        in the session until it takes a round slot."""
        torch = self.torch
        for s, first, count, at in rows:
            tokens = None
            if self.next_token:   # the token after each position: the prompt's, none yet after its last
                count = min(count, len(s.prompt) - 1 - first)
                tokens = torch.as_tensor(list(s.prompt[first + 1:first + 1 + max(count, 0)]), dtype=torch.int64,
                                         device=self.device)
            if count <= 0:
                continue
            positions = torch.arange(first, first + count, device=self.device)
            self.keep(s, first, count, self.cache_rows(hidden[at:at + count], positions, prompt=True, tokens=tokens))

    def keep(self, s, first, count, rows):
        """Cache rows (cache_rows': the rows of positions `first` on) into session `s`, their first `count` (a padded
        chunk's later rows are no position of the prompt), until it takes a round slot. Slices of the host's alone:
        nothing is made on the device but the session's rows at its first chunk."""
        if getattr(s, "draft_rows", None) is None:   # per layer [kv][columns][dim], a ring layer's as in a slot
            torch = self.torch
            shapes = [(self.kv_heads, columns(r, len(s.prompt)), self.head_dim) for r in self.rings]
            s.draft_rows = tuple([torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
                                  for shape in shapes] for _ in range(2))
        for i, pair in enumerate(rows):
            for at, taken in runs(self.rings[i], self.tokens, first, count):
                for held, new in zip(s.draft_rows, pair):
                    held[i][:, at] = new[taken].transpose(0, 1)

    def move(self, source, target):
        self.features[target].copy_(self.features[source])
        for k, v in zip(self.k, self.v):
            k[target].copy_(k[source])
            v[target].copy_(v[source])

    def keep_features(self, view, hidden):
        rows, cols = view.rows, view.width + 1
        held = (view.hold[:rows] > 0)[:, None, None]
        self.features[:rows, :cols] = self.torch.where(held, self.features[:rows, :cols], hidden)

    def catch_up(self, view):
        """The cache rows of the positions the last round committed: column c of row r at frontier - count + c, for
        c < count (the others land on the slot's last position, never read)."""
        torch = self.torch
        rows, cols = view.rows, self.cols
        count = view.catch_up_count[:rows]
        c = torch.arange(cols, device=count.device)[None, :]
        positions = torch.where(c < count[:, None], view.frontier[:rows, None] - count[:, None] + c, self.tokens - 1)
        slots = self.slots[:rows, None].expand(rows, cols).reshape(-1)
        tokens = view.catch_up_tokens[:rows, :cols].reshape(-1) if self.next_token else None
        self.write(slots, positions.reshape(-1), self.cache_rows(self.features[:rows].reshape(rows * cols, -1),
                                                              positions.reshape(-1), tokens=tokens))
