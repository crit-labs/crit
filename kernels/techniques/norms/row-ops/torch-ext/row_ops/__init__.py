"""Row operations around a model's blocks, one Triton launch a call (two where a reduction spans programs): what a
mixer or a residual computes on each row between its matmuls, where torch would take a chain of elementwise kernels.

    head_clip(x, threshold, scale, tau, round_bf16, out_dtype)   each head vector (times a learned scale) shortened to
                                                                  an L2 length, optionally times a per-token factor
    small_product(r, proj)                  each row's few values times a small matrix [R][E], BF16 rounding in and out
    sink_gate(a, lse, sink, gate)           a * sigmoid(lse - sink) * sigmoid(gate): a sink logit with no value and
                                            a sigmoid output gate on an attention's rows
    scaled_add(y, x, scale, out_dtype)      (y + x) * scale
    ngram_hash(windows, eos, multipliers, sizes, offsets)
                                            each token's hashed n-grams as table rows (integer arithmetic)
    root_gate(key, query, value, scale)     a value row times sigmoid of a signed square root of each of a token's
                                            rows' dot product with a key, in row_sum's order
    summary_mix(blocks, h, query)           softmax attention of learned queries over a token's normed summary rows
                                            and its own row, without a weight (residuals that attend over depth)
    pair_norm(x, message)                   [rms(x), rms(message)] in BF16, each without a weight
    gated_join(x, message, f, a)            (1 - tanh(f)) * x + tanh(a) * message
    low_rank_gates(x, message, down, up)    several gated joins at once with their low-rank gate products inside
    span_attention(q, k, v, first, last)    queries over a span of each row's cached positions, no causal mask
    dynamic_conv(h, dynamic, base, group)   a grouped causal convolution over a row's block of positions whose
                                            taps are a base kernel plus one computed value a group
    tap_join(back, own, static, x, scale)   a causal convolution whose taps a token computes, from its rows `lag`
                                            tokens back, joined to its own row
    gated_step(rows, state, table, ids, w)  one step of a gated recurrent state over a table's row, and the row its
                                            output reads
    capped_add(a, b, bias, cap)             a + b + bias, softly capped (cap * tanh(. / cap))

Inputs BF16, FP16 or FP32 on a CUDA device (the BF16 inputs a function names); FP32 inside. Each row's bits are
independent of the rows beside it and of the row count: a launch never specializes on the row count, and a row's
reduction order follows from its width and the structure's order knobs (looked up by the width alone). Nothing
synchronizes with the host and every allocation comes from torch's caching allocator, so CUDA graphs capture every
call once its shape has been compiled.

Knobs: each kernel's launch constants (blocks, chunks, warps) come from the build's tuning (_crit_tuning, written by
crit_kernels.build from a sweep's table or kernel.json's defaults). The structures whose programs reduce (head-clip,
summary-mix, pair-norm, low-rank-gates, span-attention, gated-step) look their knobs up by the shape alone, so a row's sums keep
one order at every row count; the elementwise ones (small-product, sink-gate, scaled-add, capped-add, gated-join,
dynamic-conv and tap-join, whose few taps add in tap order whatever the knobs), ngram-hash (integer arithmetic) and root-gate (its sum's pairwise
order written out) by the row count too, their knobs changing speed only. The references are the operations'
(operations.json of the model techniques that compute them, crit_kernels.contracts).
"""
import torch

from . import _crit_tuning, _triton

__all__ = ["capped_add", "dynamic_conv", "gated_join", "gated_step", "head_clip", "low_rank_gates", "ngram_hash", "pair_norm", "root_gate",
           "scaled_add", "sink_gate", "small_product", "span_attention", "summary_mix",
           "tap_join"]

EPS = 1e-6
_KNOBS = {}


def _knobs(structure, rows, **key):
    """A structure's knobs for a shape key and row count: the build's tuning, else kernel.json's defaults."""
    if getattr(_crit_tuning, "SELECTED", None):
        return _crit_tuning.knobs(structure, key, rows)
    at = (structure, rows, *key.values())
    found = _KNOBS.get(at)
    if found is None:
        if len(_KNOBS) > 4096:
            _KNOBS.clear()
        found = _KNOBS[at] = _crit_tuning.knobs(structure, key, rows)
    return found


def _launch(kernel, structure, rows, call, **key):
    """Launch a kernel on the knobs for its shape key and row count: call(knobs) gives (grid, arguments, options)."""
    return _crit_tuning.launch(kernel, structure, key, _knobs(structure, rows, **key), call)


def _pow2(n):
    return 1 << max(0, int(n) - 1).bit_length()


def _cdiv(a, b):
    return -(-a // b)


def _cuda(x, what):
    if not x.is_cuda:
        raise ValueError(f"{what} is a CUDA tensor, not one on {x.device}")


def head_clip(x, threshold, scale=None, tau=None, round_bf16=False, out_dtype=None):
    """x [t][heads][d] (a token's heads contiguous; tokens at any stride) out in out_dtype (FP32 by default): each
    head vector (times scale [heads][d] FP32) shortened to threshold where its L2 norm (+ 1e-6) is longer; with tau
    [t] FP32, times its token's tau (rounded to BF16 first with round_bf16)."""
    _cuda(x, "x")
    t, heads, d = x.shape
    if x.stride(2) != 1 or x.stride(1) != d:
        x = x.contiguous()
    out = torch.empty(t, heads, d, dtype=out_dtype or torch.float32, device=x.device)
    if t:
        def call(k):
            return ((t * heads,), (x, scale if scale is not None else x, tau if tau is not None else x, out,
                                   x.stride(0), heads, d, float(threshold)),
                    dict(SCALE=scale is not None, TAU=tau is not None, ROUND=bool(round_bf16), BLOCK=_pow2(d),
                         num_warps=k["WARPS"]))
        _launch(_triton.head_clip_kernel, "head-clip", 1, call, D=d)   # order knobs: by the width
    return out


def small_product(r, proj):
    """[t][heads][E] FP32 (values of BF16): r [t][heads][R] FP32 rounded to BF16, times proj [R][E] FP32 (sums in
    index order), rounded to BF16."""
    _cuda(r, "r")
    t, heads, R = r.shape
    E = proj.shape[1]
    out = torch.empty(t, heads, E, dtype=torch.float32, device=r.device)
    if t:
        r = r.contiguous()

        def call(k):
            return ((t * heads, _cdiv(E, k["BLOCK"])), (r, proj, out, E),
                    dict(R=R, BLOCK=k["BLOCK"], num_warps=k["WARPS"]))
        _launch(_triton.small_product_kernel, "small-product", t * heads, call, R=R, E=E)
    return out


def sink_gate(a, lse, sink, gate):
    """[t][heads * d] BF16: a [t][heads][d] times sigmoid(lse - sink) ([t][heads]; a sink logit with no value) times
    sigmoid(gate) [t][heads * d] (rows at any stride)."""
    _cuda(a, "a")
    t, heads, d = a.shape
    out = torch.empty(t, heads * d, dtype=torch.bfloat16, device=a.device)
    if t:
        a, lse = a.contiguous(), lse.contiguous()

        def call(k):
            return ((t * heads,), (a, lse, sink, sink.stride(0), gate, gate.stride(0), out, heads, d),
                    dict(BLOCK=_pow2(d), num_warps=k["WARPS"]))
        _launch(_triton.sink_gate_kernel, "sink-gate", t, call, D=d)
    return out


def scaled_add(y, x, scale=1.0, out_dtype=None):
    """(y + x) * scale in out_dtype (x's by default): y and x any float dtype, of one shape."""
    _cuda(x, "x")
    y, x = y.contiguous(), x.contiguous()
    out = torch.empty(x.shape, dtype=out_dtype or x.dtype, device=x.device)
    n = x.numel()
    if n:
        def call(k):
            return ((_cdiv(n, k["BLOCK"]),), (y, x, out, n, float(scale)),
                    dict(BLOCK=k["BLOCK"], num_warps=k["WARPS"]))
        _launch(_triton.scaled_add_kernel, "scaled-add", x.shape[0] if x.dim() else 1, call)
    return out


def ngram_hash(windows, eos, multipliers, sizes, offsets):
    """int64 [t][heads] table rows of each token's hashed n-grams, from its window of ids windows [t][size] (int64, the
    token's own id last, -1 before the sequence; the last dimension contiguous). An id below 0 reads as the end token
    eos. The n-gram of the token and the `back` ids before it (back 1 .. size - 1) is the XOR of each id times its
    multiplier (multipliers [size] int64, the token's own first; the products wrap in 64 bits), every id from the
    first end token back from the token on read as eos. Its per heads (heads = (size - 1) * per, the n-grams' heads in
    turn) take it modulo their size (sizes [heads] int64, torch.remainder: the divisor's sign) plus their offset
    (offsets [heads] int64). One program a token; torch's integer arithmetic, so torch's rows."""
    _cuda(windows, "windows")
    if windows.dim() != 2 or windows.dtype != torch.int64 or windows.shape[1] < 2:
        raise ValueError(f"windows are int64 [tokens][size], size at least 2, not {windows.dtype} "
                         f"{tuple(windows.shape)}")
    t, size = windows.shape
    heads = sizes.numel()
    if multipliers.numel() != size or heads % (size - 1) or offsets.numel() != heads:
        raise ValueError(f"{multipliers.numel()} multipliers, {heads} sizes and {offsets.numel()} offsets for "
                         f"windows of {size} ids (size multipliers, a multiple of size - 1 heads)")
    for x, what in ((multipliers, "multipliers"), (sizes, "sizes"), (offsets, "offsets")):
        if x.dtype != torch.int64 or x.device != windows.device:
            raise ValueError(f"{what} are int64 on {windows.device}, not {x.dtype} on {x.device}")
    if windows.stride(1) != 1:
        windows = windows.contiguous()
    per = heads // (size - 1)
    out = torch.empty(t, heads, dtype=torch.int64, device=windows.device)
    if t:
        m, s, o = multipliers.contiguous(), sizes.contiguous(), offsets.contiguous()

        def call(k):
            return ((t,), (windows, m, s, o, out, windows.stride(0), int(eos)),
                    dict(SIZE=size, PER=per, BP=_pow2(per), num_warps=k["WARPS"]))
        _launch(_triton.ngram_hash_kernel, "ngram-hash", t, call, SIZE=size, PER=per)
    return out


def root_gate(key, query, value, scale, out_dtype=None):
    """[t][n][H] in out_dtype (value's by default): for each of a token's n rows, the token's value row value [t][H]
    times sigmoid(g) (the kernel core's act_mul: fused-norms' sigmoid_mul), g = sign(d) * sqrt(max(|d|, 1e-6)) and d
    = scale * the sum of key * query [t][n][H] in FP32 in row_sum's order (each product rounded, then adjacent pairs
    added, then the pairs' sums, an odd value joining the next level): the bits of torch's casts, product, row_sum,
    abs, clamp_min, sqrt and sign and sigmoid_mul's. Any float dtypes, the last dimensions contiguous, tokens and rows
    at any stride. One program a token's row."""
    _cuda(key, "key")
    if key.dim() != 3 or query.shape != key.shape or value.dim() != 2 or value.shape[0] != key.shape[0] \
            or value.shape[1] != key.shape[2]:
        raise ValueError(f"key and query [t][n][H] and value [t][H], not {tuple(key.shape)}, {tuple(query.shape)} "
                         f"and {tuple(value.shape)}")
    t, n, hidden = key.shape
    if key.stride(2) != 1:
        key = key.contiguous()
    if query.stride(2) != 1:
        query = query.contiguous()
    if value.stride(1) != 1:
        value = value.contiguous()
    out = torch.empty(t, n, hidden, dtype=out_dtype or value.dtype, device=key.device)
    if t and n and hidden:
        hp = _pow2(hidden)

        def call(k):
            return ((t * n,), (key, query, value, out, n, key.stride(0), key.stride(1), query.stride(0),
                               query.stride(1), value.stride(0), hidden, float(scale)),
                    dict(HP=hp, LEVELS=hp.bit_length() - 1, num_warps=k["WARPS"]))
        _launch(_triton.root_gate_kernel, "root-gate", t * n, call, H=hidden)
    return out


def summary_mix(blocks, h, query):
    """[t][Q][H] FP32 of summaries blocks [t][N][H] (any float dtype, N may be 0), rows h [t][H] and queries query
    [Q][H] FP32: softmax over the N + 1 of query . rms(v) / sqrt(H), the weighted sum of the rms(v). Two launches
    over (token, chunk of the hidden values): the chunks' partial sums, then each chunk's output from their sum in
    chunk order. The result is a view whose query rows [:, q] are contiguous."""
    _cuda(h, "h")
    t, n, hidden = blocks.shape
    q = query.contiguous()
    Q = q.shape[0]
    QP = _pow2(Q)
    if QP != Q:
        q = torch.cat([q, q.new_zeros(QP - Q, hidden)])
    blocks = blocks if blocks.stride(-1) == 1 and (n == 0 or blocks.stride(1) == hidden) else blocks.contiguous()
    h = h if h.stride(-1) == 1 else h.contiguous()
    out = torch.empty(QP, t, hidden, dtype=torch.float32, device=h.device)
    if t:
        NP = _pow2(n + 1)
        chunk = _knobs("summary-mix", 1, H=hidden)["CHUNK"]   # the partials' layout: by the width alone
        chunks = _cdiv(hidden, chunk)
        stride_bt = blocks.stride(0) if n else 0
        parts = torch.empty(t, chunks, NP + QP * NP, dtype=torch.float32, device=h.device)

        def first(k):
            return ((t, chunks), (blocks, h, q, parts, stride_bt, hidden, h.stride(0), n, hidden, chunks),
                    dict(Q=QP, NP=NP, CHUNK=chunk, num_warps=k["WARPS"]))

        def second(k):
            return ((t, chunks), (blocks, h, parts, out, stride_bt, hidden, h.stride(0), t * hidden, n, hidden, chunks,
                                  hidden ** -0.5, EPS), dict(Q=QP, NP=NP, CHUNK=chunk, num_warps=k["WARPS"]))
        _launch(_triton.mix_parts_kernel, "summary-mix", 1, first, H=hidden)
        _launch(_triton.mix_kernel, "summary-mix", 1, second, H=hidden)
    return out[:Q].transpose(0, 1)


def pair_norm(x, message):
    """[t][2H] BF16: [rms(x), rms(message)], each normed without a weight (eps 1e-6); x and message [t][H], rows at
    any stride."""
    _cuda(x, "x")
    t, hidden = x.shape
    out = torch.empty(t, 2 * hidden, dtype=torch.bfloat16, device=x.device)
    if t:
        def call(k):
            return ((t,), (x, message, out, x.stride(0), message.stride(0), hidden, EPS),
                    dict(BLOCK=k["BLOCK"], num_warps=k["WARPS"]))
        _launch(_triton.pair_norm_kernel, "pair-norm", 1, call, H=hidden)
    return out


def gated_join(x, message, f, a):
    """[t][H] FP32: (1 - tanh(f)) * x + tanh(a) * message (f, a FP32 [t][H], rows of one stride: two halves of one
    product's rows, or two tensors)."""
    _cuda(x, "x")
    t, hidden = x.shape
    if f.stride(-1) != 1 or a.stride(-1) != 1 or f.stride(0) != a.stride(0):
        f, a = f.contiguous(), a.contiguous()
    out = torch.empty(t, hidden, dtype=torch.float32, device=x.device)
    if t:
        def call(k):
            return ((t, _cdiv(hidden, k["BLOCK"])), (x, message, f, a, out, x.stride(0), message.stride(0),
                                                     f.stride(0), hidden),
                    dict(BLOCK=k["BLOCK"], num_warps=k["WARPS"]))
        _launch(_triton.gated_join_kernel, "gated-join", t, call, H=hidden)
    return out


def low_rank_gates(x, message, down, up):
    """[t][G][hidden] FP32: G gated joins at once, gate i joining x[:, i] to message[:, i] (each [t][G][hidden], any
    float dtype, rows and gates by stride: an expanded x is one input for every gate):
        g = down_i . [rms(x), rms(m)] (BF16 inputs and g),  f, a = up_i . g (up_i: forget rows, then gain rows),
        (1 - tanh(f)) * x + tanh(a) * m
    down [G][rank][2 hidden], up [G][2 hidden][rank], BF16. Two launches for all G gates, each row's sums its own."""
    _cuda(x, "x")
    t, g, hidden = x.shape
    rank = down.shape[1]
    if x.stride(-1) != 1 or message.stride(-1) != 1:
        x, message = x.contiguous(), message.contiguous()
    low = torch.empty(g, t, rank, dtype=torch.float32, device=x.device)
    out = torch.empty(t, g, hidden, dtype=torch.float32, device=x.device)
    if t:

        def first(k):
            return ((g, _cdiv(rank, k["BR"]), t), (x, message, down, low, t, hidden, rank, x.stride(0), x.stride(1),
                                                   message.stride(0), message.stride(1), EPS),
                    dict(BR=k["BR"], BK=k["BK"], num_warps=k["WARPS"]))

        def second(k):
            return ((g, _cdiv(hidden, k["BH"]), t), (low, up, x, message, out, t, hidden, rank, x.stride(0),
                                                     x.stride(1), message.stride(0), message.stride(1)),
                    dict(G=g, BH=k["BH"], RP=_pow2(rank), num_warps=k["WARPS"]))
        _launch(_triton.gate_down_kernel, "low-rank-gates", 1, first, H=hidden, R=rank)
        _launch(_triton.gate_up_kernel, "low-rank-gates", 1, second, H=hidden, R=rank)
    return out


def span_attention(q, k, v, first, last):
    """[rows][kv heads][G][D] BF16: each row's queries q (G a kv head's, a power of two of at least 16) over its keys
    and values k, v [rows][kv heads][T][D] (BF16, contiguous) at positions first[r] .. last[r] (int tensors), every
    query seeing all of them (no causal mask); programs outside a row's span return at once, and the merge reads the
    splits the span reaches alone."""
    _cuda(q, "q")
    rows, kvh, g, d = q.shape
    t = k.shape[2]
    knobs = _knobs("span-attention", 1, G=g, D=d)      # order knobs: by the shape alone
    chunk, step = knobs["CHUNK"], knobs["BN"]
    splits = _cdiv(t, chunk)
    acc = torch.empty(rows * kvh, splits, g, d, dtype=torch.float32, device=q.device)
    ml = torch.empty(rows * kvh, splits, g, 2, dtype=torch.float32, device=q.device)
    out = torch.empty(rows, kvh, g, d, dtype=torch.bfloat16, device=q.device)
    q = q.contiguous()

    def part(kn):
        return ((rows * kvh, splits), (q, k, v, first, last, acc, ml, t, kvh, splits, d ** -0.5),
                dict(G=g, D=d, CHUNK=chunk, BN=step, num_warps=kn["WARPS"]))

    def merge(kn):
        return ((rows * kvh,), (acc, ml, first, last, out, kvh, splits), dict(G=g, D=d, CHUNK=chunk,
                                                                              num_warps=kn["WARPS"]))
    _launch(_triton.span_part_kernel, "span-attention", 1, part, G=g, D=d)
    _launch(_triton.span_merge_kernel, "span-attention", 1, merge, G=g, D=d)
    return out


def dynamic_conv(h, dynamic, base, group, out_dtype=None):
    """[rows][block][H] in out_dtype (FP32 by default): the grouped dynamic causal convolution over each row's block
    of positions, y[t] = the sum over the taps o <= t, in tap order, of (base[o] + dynamic[t][o][c // group]) *
    h[t - o] at every value c (no position before the block's first). h [rows][block][H]; dynamic [rows][block]
    [taps][H / group], one value a group of `group` values (its last dimension contiguous, a row's positions and a
    position's taps at one stride each: a slice of a product's rows); base [taps][H]; any float dtypes."""
    _cuda(h, "h")
    rows, block, hidden = h.shape
    taps = base.shape[0]
    if group < 1 or hidden % group or tuple(dynamic.shape) != (rows, block, taps, hidden // group)             or tuple(base.shape) != (taps, hidden):
        raise ValueError(f"h [rows][block][H] with dynamic [rows][block][taps][H / group] and base [taps][H], not "
                         f"{tuple(h.shape)}, {tuple(dynamic.shape)} and {tuple(base.shape)} at group {group}")
    h, base = h.contiguous(), base.contiguous()
    if dynamic.stride(3) != 1 or (rows > 1 and dynamic.stride(0) != block * dynamic.stride(1)):
        dynamic = dynamic.contiguous()
    out = torch.empty(rows, block, hidden, dtype=out_dtype or torch.float32, device=h.device)
    if rows * block * hidden:
        def call(k):
            return ((rows * block, _cdiv(hidden, k["BLOCK"])),
                    (h, dynamic, base, out, dynamic.stride(1), dynamic.stride(2), block, hidden, group),
                    dict(TAPS=taps, BLOCK=k["BLOCK"], num_warps=k["WARPS"]))
        _launch(_triton.dynamic_conv_kernel, "dynamic-conv", rows * block, call, H=hidden)
    return out


def _rows(x, width, what):
    """x [t][width] with contiguous rows (a copy where they are not)."""
    _cuda(x, what)
    if x.dim() != 2 or x.shape[1] != width:
        raise ValueError(f"{what} is [tokens][{width}], not {tuple(x.shape)}")
    return x if x.stride(1) == 1 else x.contiguous()


def tap_join(back, own, static, x, scale, out_dtype=None):
    """[t][C] in out_dtype (x's by default): ((the sum over the taps k, in tap order, of back[:, k, c] * (static[k][c]
    + own[:, h, k])) + x) * scale, h the head of channel c. back [t][taps * C], a token's rows k tokens back side by
    side; own [t][heads * taps], the taps each token computes for each of its heads (C / heads channels wide); static
    [taps][C]; x [t][C]; any float dtypes, rows at any stride."""
    taps, channels = static.shape
    t = x.shape[0]
    heads = own.shape[-1] // taps
    if heads < 1 or own.shape[-1] % taps or channels % heads:
        raise ValueError(f"own is [tokens][heads * {taps}] for {channels} channels, not {tuple(own.shape)}")
    back, own = _rows(back, taps * channels, "back"), _rows(own, heads * taps, "own")
    x, static = _rows(x, channels, "x"), static.contiguous()
    out = torch.empty(t, channels, dtype=out_dtype or x.dtype, device=x.device)
    if t:
        def call(k):
            return ((t, _cdiv(channels, k["BLOCK"])),
                    (back, own, static, x, out, back.stride(0), own.stride(0), x.stride(0), channels,
                     channels // heads, float(scale)), dict(TAPS=taps, BLOCK=k["BLOCK"], num_warps=k["WARPS"]))
        _launch(_triton.tap_join_kernel, "tap-join", t, call, C=channels)
    return out


def gated_step(rows, state, table, ids, w, state_out=None, out_dtype=None):
    """One step of a gated recurrent state of width R: [gate | cand | out] = rows + w [3R][2R] . [state, table[ids]],
    (g * state + (1 - g) * tanh(cand), tanh(out)) with g = sigmoid(gate): the new state FP32 [t][R] (in state_out where
    given, which is not the state read) and tanh(out) in out_dtype (BF16 by default). rows [t][3R] and state [t][R]
    FP32, rows at any stride; table [V][R] any float dtype; ids [t] integers; w FP32."""
    R = table.shape[1]
    if tuple(w.shape) != (3 * R, 2 * R) or any(z.dtype != torch.float32 for z in (rows, state, w)):
        raise ValueError(f"FP32 rows, state and w [{3 * R}][{2 * R}], not {rows.dtype}, {state.dtype} and {w.dtype} "
                         f"{tuple(w.shape)}")
    rows, state = _rows(rows, 3 * R, "rows"), _rows(state, R, "state")
    t = rows.shape[0]
    new = torch.empty(t, R, dtype=torch.float32, device=rows.device) if state_out is None else state_out
    if tuple(new.shape) != (t, R) or new.dtype != torch.float32 or new.stride(1) != 1 \
            or new.data_ptr() == state.data_ptr():
        raise ValueError(f"state_out is another FP32 [{t}][{R}] of contiguous rows than the state read")
    low = torch.empty(t, R, dtype=out_dtype or torch.bfloat16, device=rows.device)
    if t:
        ids, w, table = ids.contiguous(), w.contiguous(), table.contiguous()

        def call(k):
            return ((t, _cdiv(R, k["BR"])), (rows, state, table, ids, w, new, low, rows.stride(0), state.stride(0),
                                             new.stride(0), R), dict(BR=k["BR"], BK=k["BK"], num_warps=k["WARPS"]))
        _launch(_triton.gated_step_kernel, "gated-step", 1, call, R=R)   # order knobs: by the width
    return new, low


def capped_add(a, b, bias, cap=0.0):
    """[t][N] FP32: a + b + bias [N], and with a cap above 0 cap * tanh(that / cap); a and b [t][N], any float dtype,
    rows at any stride."""
    n = bias.shape[0]
    a, b, bias = _rows(a, n, "a"), _rows(b, n, "b"), bias.contiguous()
    t = a.shape[0]
    out = torch.empty(t, n, dtype=torch.float32, device=a.device)
    if t:
        def call(k):
            return ((t, _cdiv(n, k["BLOCK"])), (a, b, bias, out, a.stride(0), b.stride(0), n, float(cap)),
                    dict(CAP=cap > 0, BLOCK=k["BLOCK"], num_warps=k["WARPS"]))
        _launch(_triton.capped_add_kernel, "capped-add", t, call)
    return out
