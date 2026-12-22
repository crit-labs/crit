"""The Triton kernels behind fused_norms' functions. Every kernel computes in FP32 and rounds once, on store.

Row invariance: a program covers HB rows of BD values (HB and BD and the warp count follow from the row width and the
knobs tuned for that width, never from the row count), and each row reduces in the order that layout gives it, so a
row has the same bits in a call of one row and in a call of thousands. The row count enters only the grid and the row
mask (never specialized on). Block sizes and warp counts are tl.constexpr / launch parameters the package reads from
the build's tuning (kernel.json's knobs).
"""
import triton
import triton.language as tl

from crit_kcore import epilogue   # the kernel core's sigmoid and activations (kernels/core)
from crit_kcore.load import HAS_GDC, gdc_launch_dependents, gdc_wait   # noqa: F401 - HAS_GDC: the package reads it here

# NORM: 0 none, 1 RMS (mean of squares), 2 L2 (sum of squares). GATE: 0 none, 1 silu, 2 sigmoid.
# ROPE: 0 none, 1 half (pairs j, j + R / 2), 2 interleaved (pairs 2j, 2j + 1). ACT: 0 silu, 1 gelu, 2 gelu_tanh,
# 3 sigmoid, 4 none (the gate itself): crit_kcore.epilogue's act codes.


@triton.jit
def _dependent(PDL: tl.constexpr):
    """A programmatic dependent's start (PDL 1, the launch's launch_pdl): wait for the kernel before it in the stream
    (its writes visible), then let the next kernel start its programs, which wait the same way. Speed only."""
    if PDL != 0:
        gdc_wait()
        gdc_launch_dependents()


@triton.jit
def _fp8_row(y):
    """One whole row y (FP32 values a BF16 store gave, zeros past its width) as the projections' FP8 row quantizer
    gives it (mma-rows quantize_fp8_rows; rows_quant_kernel's arithmetic): (each value's E4M3 value in FP32, the row's
    scale: its absolute maximum * fp32(1 / 448), at least 1e-12; NaN with a NaN in the row)."""
    nan = tl.max(tl.where(y != y, 1, 0), axis=0)
    amax = tl.where(nan > 0, float("nan"), tl.max(tl.abs(y), axis=0))
    sc = amax * (1.0 / 448.0)
    sc = tl.where(sc < 1e-12, 1e-12, sc)
    v = tl.math.div_rn(y, sc)
    v = tl.where(v > 448.0, 448.0, tl.where(v < -448.0, -448.0, v))
    return v.to(tl.float8e4nv).to(tl.float32), sc


@triton.jit
def _store_fp8(q_ptr, at, v, mask):
    """_fp8_row's values at q[at]: as E4M3 codes where q holds bytes (fp8_codes), else in q's own type (fp8_rows)."""
    if q_ptr.dtype.element_ty == tl.uint8:
        tl.store(q_ptr + at, v.to(tl.float8e4nv).to(tl.uint8, bitcast=True), mask=mask)
    else:
        tl.store(q_ptr + at, v.to(q_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rows_at(pid, n_rows, B, n_blocks, D, groups, swg, GROUPED: tl.constexpr, ROPE: tl.constexpr, HB: tl.constexpr,
             BD: tl.constexpr, first_row):
    """A program's HB rows (_rows_body's layout): (a_rows, b, row mask, the weight rows (GROUPED), d, d mask, mask)."""
    if ROPE != 0:
        a = (pid // n_blocks).to(tl.int64)
        b = (pid % n_blocks) * HB + tl.arange(0, HB)
        rm = b < B
        b = b.to(tl.int64)
        a_rows = a + tl.zeros([HB], dtype=tl.int64)
    else:
        r = pid * HB + tl.arange(0, HB)
        rm = (r < n_rows) & (r >= first_row)
        a_rows = (r // B).to(tl.int64)
        b = (r % B).to(tl.int64)
    w_rows = tl.zeros([HB], dtype=tl.int64)
    if GROUPED:
        if ROPE != 0:
            w_rows = (b % groups) * swg
        else:
            w_rows = (r % groups).to(tl.int64) * swg
    d = tl.arange(0, BD)
    dm = d < D
    m = rm[:, None] & dm[None, :]
    return a_rows, b, rm, w_rows, d, dm, m


@triton.jit
def _rows_body(pid, x_ptr, sxa, sxb, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, groups, swg, y_ptr, sya, syb,
               pos_ptr, f_ptr, sf, n_table, n_rows, B, n_blocks, D, R, eps, offset, scale, xw_ptr, sxwa, sxwb,
               NORM: tl.constexpr, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, GROUPED: tl.constexpr,
               GATE: tl.constexpr, ROPE: tl.constexpr, TABLE: tl.constexpr, IN_PLACE: tl.constexpr,
               HAS_XW: tl.constexpr, HB: tl.constexpr, BD: tl.constexpr, first_row):
    """Rows of D values at x[a * sxa + b * sxb + d]: without rope, rows r = a * B + b of n_rows from first_row on, HB
    consecutive rows a program (row r at place r % HB of program r // HB whatever first_row is); with rope, a program
    is token a's heads b of one block of HB (n_blocks blocks a token). GROUPED: the
    weight has one row (swg apart) per group, row r (head b with rope) taking row r % groups (b % groups). IN_PLACE
    (rope writing into x): every thread's loads, its partners' included, finish before any store. HAS_XW (with a
    residual): x of each row times its own weight xw[a * sxwa + b * sxwb] before the add (a row added into every
    stream: sxb 0)."""
    a_rows, b, rm, w_rows, d, dm, m = _rows_at(pid, n_rows, B, n_blocks, D, groups, swg, GROUPED, ROPE, HB, BD,
                                               first_row)
    x_rows = a_rows * sxa + b * sxb
    x = tl.load(x_ptr + x_rows[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32)
    _rows_finish(x, x_ptr, x_rows, a_rows, b, rm, w_rows, d, dm, m, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, y_ptr,
                 sya, syb, pos_ptr, f_ptr, sf, n_table, D, R, eps, offset, scale, xw_ptr, sxwa, sxwb, NORM, HAS_RES,
                 HAS_W, GROUPED, GATE, ROPE, TABLE, IN_PLACE, HAS_XW, HB)


@triton.jit
def _rows_finish(x, x_ptr, x_rows, a_rows, b, rm, w_rows, d, dm, m, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, y_ptr,
                 sya, syb, pos_ptr, f_ptr, sf, n_table, D, R, eps, offset, scale, xw_ptr, sxwa, sxwb,
                 NORM: tl.constexpr, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, GROUPED: tl.constexpr,
                 GATE: tl.constexpr, ROPE: tl.constexpr, TABLE: tl.constexpr, IN_PLACE: tl.constexpr,
                 HAS_XW: tl.constexpr, HB: tl.constexpr):
    """_rows_body past the load of its rows x (FP32 [HB][BD]): the row weights, the residual add, the norm, the weight,
    rope, the gate and the store (x_ptr and x_rows: the rows' place, which rope reads its partners from)."""
    if HAS_XW:
        x = x * tl.load(xw_ptr + a_rows * sxwa + b * sxwb, mask=rm, other=0.0).to(tl.float32)[:, None]
    if HAS_RES:
        r_rows = a_rows * sra + b * srb
        s = (tl.load(r_ptr + r_rows[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32) + x)
        s = s.to(r_ptr.dtype.element_ty)
        tl.store(r_ptr + r_rows[:, None] + d[None, :], s, mask=m)
        x = s.to(tl.float32)
    if NORM == 1:
        inv = tl.math.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    elif NORM == 2:
        inv = tl.math.rsqrt(tl.sum(x * x, axis=1) + eps)
    else:
        inv = tl.full([HB], 1.0, tl.float32)
    y = x * inv[:, None]
    if HAS_W:
        if GROUPED:
            y = y * (tl.load(w_ptr + w_rows[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32) + offset)
        else:
            y = y * (tl.load(w_ptr + d, mask=dm, other=0.0).to(tl.float32) + offset)[None, :]
    if ROPE != 0:
        half = R // 2
        if ROPE == 1:
            low = d < half
            p = tl.where(low, d + half, d - half)
            j = tl.where(low, d, d - half)
            sign = tl.where(low, -1.0, 1.0)
        else:
            p = d ^ 1
            j = d // 2
            sign = tl.where((d % 2) == 0, -1.0, 1.0)
        turn = d < R
        p = tl.where(turn, p, d)
        j = tl.where(turn, j, 0)
        xp = tl.load(x_ptr + x_rows[:, None] + p[None, :], mask=m & turn[None, :], other=0.0).to(tl.float32)
        yp = xp * inv[:, None]
        if HAS_W:
            if GROUPED:
                yp = yp * (tl.load(w_ptr + w_rows[:, None] + p[None, :], mask=m & turn[None, :],
                                   other=0.0).to(tl.float32) + offset)
            else:
                yp = yp * (tl.load(w_ptr + p, mask=dm & turn, other=0.0).to(tl.float32) + offset)[None, :]
        position = tl.load(pos_ptr + tl.max(a_rows, axis=0))   # a rope program is one token a's: a_rows all a
        if TABLE:
            position = tl.minimum(tl.maximum(position, 0), n_table - 1)
            c = tl.load(f_ptr + position * sf + j, mask=turn, other=1.0)
            s = tl.load(f_ptr + position * sf + half + j, mask=turn, other=0.0)
        else:
            angle = position.to(tl.float32) * tl.load(f_ptr + j, mask=turn, other=0.0)
            c = tl.cos(angle)
            s = tl.sin(angle)
        c = c * scale
        s = s * sign * scale
        y = tl.where(turn[None, :], y * c[None, :] + yp * s[None, :], y)
    if GATE != 0:
        z_rows = a_rows * sza + b * szb
        g = tl.load(z_ptr + z_rows[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32)
        if GATE == 1:
            y = y * (g * epilogue.sigmoid(g))
        else:
            y = y * epilogue.sigmoid(g)
    y_rows = a_rows * sya + b * syb
    if IN_PLACE:
        tl.debug_barrier()
    tl.store(y_ptr + y_rows[:, None] + d[None, :], y.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=["n_rows", "B"])
def rows_kernel(x_ptr, sxa, sxb, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, groups, swg, y_ptr, sya, syb,
                pos_ptr, f_ptr, sf, n_table, n_rows, B, n_blocks, D, R, eps, offset, scale, xw_ptr, sxwa, sxwb,
                NORM: tl.constexpr, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, GROUPED: tl.constexpr,
                GATE: tl.constexpr, ROPE: tl.constexpr, TABLE: tl.constexpr, IN_PLACE: tl.constexpr,
                HAS_XW: tl.constexpr, HB: tl.constexpr, BD: tl.constexpr, PDL: tl.constexpr = 0):
    """Every row of one tensor (_rows_body). PDL: a programmatic dependent (_dependent)."""
    _dependent(PDL)
    _rows_body(tl.program_id(0), x_ptr, sxa, sxb, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, groups, swg, y_ptr, sya,
               syb, pos_ptr, f_ptr, sf, n_table, n_rows, B, n_blocks, D, R, eps, offset, scale, xw_ptr, sxwa, sxwb,
               NORM, HAS_RES, HAS_W, GROUPED, GATE, ROPE, TABLE, IN_PLACE, HAS_XW, HB, BD, 0)


@triton.jit
def _routed(a_rows, rm, d, dm, m, y_ptr, ids_ptr, rw_ptr, sl_ptr, experts, rows_ptr, srows, g_ptr, sg, D,
            TOP: tl.constexpr, HAS_SLOTS: tl.constexpr, HAS_ROWS: tl.constexpr, HAS_GATE: tl.constexpr,
            ACT: tl.constexpr, XD: tl.constexpr, HB: tl.constexpr, BD: tl.constexpr):
    """Rows a_rows' tokens' rows ([HB][BD] FP32) as an experts plugin's combine gives them (grouped-experts' combine and
    combine_add): over each token's TOP routes in order, sum = fmaf(weight, y[t * TOP + j], sum) for the routes whose id
    lies in 0 .. experts - 1 (and whose slots[id] >= 0 with HAS_SLOTS), then with HAS_ROWS the kernel core's gated add
    of rows[t] (gate g[t], activation ACT; without HAS_GATE sum + rows), rounded to XD (0 BF16, 1 FP16, 2 FP32) as the
    combine stores its rows."""
    acc = tl.zeros([HB, BD], dtype=tl.float32)
    for j in tl.static_range(TOP):
        at = a_rows * TOP + j
        e = tl.load(ids_ptr + at, mask=rm, other=-1).to(tl.int64)
        use = rm & (e >= 0) & (e < experts)
        if HAS_SLOTS:
            use = use & (tl.load(sl_ptr + e, mask=use, other=-1) >= 0)
        w = tl.load(rw_ptr + at, mask=use, other=0.0).to(tl.float32)
        v = tl.load(y_ptr + at[:, None] * D + d[None, :], mask=use[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc = tl.where(use[:, None], tl.fma(w[:, None], v, acc), acc)
    if HAS_ROWS:
        rows = tl.load(rows_ptr + a_rows[:, None] * srows + d[None, :], mask=m, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(g_ptr + a_rows * sg, mask=rm, other=0.0).to(tl.float32)[:, None]
        else:
            g = 0.0
        acc = epilogue.gated_add(acc, rows, g, m, HAS_GATE, ACT)
    if XD == 0:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    elif XD == 1:
        acc = acc.to(tl.float16).to(tl.float32)
    return acc


@triton.jit(do_not_specialize=["n_rows", "B"])
def routed_rows_kernel(y_ptr, ids_ptr, rw_ptr, sl_ptr, experts, rows_ptr, srows, g_ptr, sg, r_ptr, sra, srb, w_ptr,
                       groups, swg, o_ptr, soa, sob, n_rows, B, D, eps, offset, xw_ptr, sxwa, sxwb,
                       TOP: tl.constexpr, HAS_SLOTS: tl.constexpr, HAS_ROWS: tl.constexpr, HAS_GATE: tl.constexpr,
                       ACT: tl.constexpr, XD: tl.constexpr, NORM: tl.constexpr, HAS_RES: tl.constexpr,
                       HAS_W: tl.constexpr, GROUPED: tl.constexpr, HAS_XW: tl.constexpr, HB: tl.constexpr,
                       BD: tl.constexpr, PDL: tl.constexpr = 0):
    """rows_kernel over rows that an experts plugin's routes make (_routed: its combine and gated add, rounded as it
    stores them) instead of rows it loads: row r = a * B + b is token a's row (B rows a token: a token's streams, its
    row added into each), the rest rows_kernel's (_rows_finish) on the same HB rows of BD, so every value has the bits
    of the combine and then rows_kernel. NORM 0 without a residual: the rows themselves (o: [tokens][D], B 1). PDL: a
    programmatic dependent (_dependent)."""
    _dependent(PDL)
    a_rows, b, rm, w_rows, d, dm, m = _rows_at(tl.program_id(0), n_rows, B, 1, D, groups, swg, GROUPED, 0, HB, BD, 0)
    x = _routed(a_rows, rm, d, dm, m, y_ptr, ids_ptr, rw_ptr, sl_ptr, experts, rows_ptr, srows, g_ptr, sg, D, TOP,
                HAS_SLOTS, HAS_ROWS, HAS_GATE, ACT, XD, HB, BD)
    _rows_finish(x, y_ptr, a_rows, a_rows, b, rm, w_rows, d, dm, m, r_ptr, sra, srb, y_ptr, 0, 0, w_ptr, o_ptr, soa, sob,
                 y_ptr, y_ptr, 0, 1, D, 0, eps, offset, 1.0, xw_ptr, sxwa, sxwb, NORM, HAS_RES, HAS_W, GROUPED, 0, 0,
                 False, False, HAS_XW, HB)


@triton.jit(do_not_specialize=["B", "G"])
def token_rows_kernel(x_ptr, sxa, sxb, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, groups, swg, y_ptr, sya, syb,
                      B, G, D, eps, offset, xw_ptr, sxwa, sxwb, q_ptr, sq, s_ptr,
                      NORM: tl.constexpr, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, GROUPED: tl.constexpr,
                      GATE: tl.constexpr, HAS_XW: tl.constexpr, HB: tl.constexpr, BD: tl.constexpr,
                      QB: tl.constexpr, PDL: tl.constexpr = 0):
    """rows_kernel's rows and each token's rows quantized for a projection, a token (its G rows of D values: its
    heads or streams, one row of G * D to the projection) a program: the token's rows through the programs
    rows_kernel runs them in (_rows_body on the same HB rows of BD, each row at its place, the other tokens' rows
    masked: the same bits), then the token's rows as stored (y BF16, a token's rows contiguous) through the FP8 row
    quantizer: values q[t * sq + i] (_store_fp8) and the scale s[t]. PDL: a programmatic dependent
    (_dependent)."""
    _dependent(PDL)
    t = tl.program_id(0)
    low = t * G
    high = low + G
    for tile in range(low // HB, (high + HB - 1) // HB):
        _rows_body(tile, x_ptr, sxa, sxb, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, groups, swg, y_ptr, sya, syb,
                   x_ptr, x_ptr, 0, 1, high, B, 1, D, 0, eps, offset, 1.0, xw_ptr, sxwa, sxwb,
                   NORM, HAS_RES, HAS_W, GROUPED, GATE, 0, False, False, HAS_XW, HB, BD, low)
    tl.debug_barrier()   # every thread's rows are stored before any reads them back
    i = tl.arange(0, QB)
    m = i < G * D
    at = y_ptr + (low // B).to(tl.int64) * sya + (low % B).to(tl.int64) * syb
    y = tl.load(at + i, mask=m, other=0.0).to(tl.float32)
    v, sc = _fp8_row(y)
    _store_fp8(q_ptr, t.to(tl.int64) * sq + i, v, m)
    tl.store(s_ptr + t, sc)


@triton.jit(do_not_specialize=[])
def token_codes_kernel(x_ptr, sxa, r_ptr, sra, srb, w_ptr, swg, D, eps, offset, xw_ptr, sxwa, sxwb, q_ptr, sq, s_ptr,
                       f_ptr, HAS_W: tl.constexpr, HAS_XW: tl.constexpr, G: tl.constexpr,
                       HB: tl.constexpr, BD: tl.constexpr, PDL: tl.constexpr = 0):
    """token_rows_kernel for a row x[t] added into each of a token's G streams, the streams' normed rows not written:
    the streams as stored, the token's normed rows as E4M3 codes q[t * sq + i] by the scale s[t], and each stream's
    factor f[t * G + g] (one over its root mean square), from which stream_sum_kernel makes the normed values again
    (NORMED). The sums run over the same HB rows of BD values, the values round as stored rows do: the same bits. The
    streams are read twice, the second time just stored. PDL: a programmatic dependent (_dependent)."""
    _dependent(PDL)
    t = tl.program_id(0)
    low = t * G
    high = low + G
    amax = 0.0
    nan = 0
    # the rows, their loads and their sums as _rows_body has them (_rows_at): a sum's order follows its layout
    for tile in range(low // HB, high // HB):
        a_rows, b, rm, w_rows, d, dm, m = _rows_at(tile, high, G, 1, D, G, swg, True, 0, HB, BD, low)
        x = tl.load(x_ptr + (a_rows * sxa + b * 0)[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32)
        if HAS_XW:
            x = x * tl.load(xw_ptr + a_rows * sxwa + b * sxwb, mask=rm, other=0.0).to(tl.float32)[:, None]
        at = (a_rows * sra + b * srb)[:, None] + d[None, :]
        s = (tl.load(r_ptr + at, mask=m, other=0.0).to(tl.float32) + x)
        s = s.to(r_ptr.dtype.element_ty)
        tl.store(r_ptr + at, s, mask=m)
        x = s.to(tl.float32)
        inv = tl.math.rsqrt(tl.sum(x * x, axis=1) / D + eps)
        tl.store(f_ptr + a_rows * G + b, inv, mask=rm)
        y = _normed(x * inv[:, None], w_ptr + w_rows[:, None] + d[None, :], offset, m, HAS_W)
        nan = tl.maximum(nan, tl.max(tl.max(tl.where(y != y, 1, 0), axis=1), axis=0))
        amax = tl.maximum(amax, tl.max(tl.max(tl.abs(y), axis=1), axis=0))
    sc = tl.where(nan > 0, float("nan"), amax) * (1.0 / 448.0)
    sc = tl.where(sc < 1e-12, 1e-12, sc)
    tl.store(s_ptr + t, sc)
    tl.debug_barrier()   # every thread's streams and factors are stored before any reads them back
    # A stream at a time in one dimension: the byte stores ask for other loads (16 values a thread) than the sums have,
    # and tensors shaped as those above would take the sums into that layout, another order
    i = tl.arange(0, BD)
    im = i < D
    for g in range(0, G):
        x = tl.load(r_ptr + t.to(tl.int64) * sra + g * srb + i, mask=im, other=0.0).to(tl.float32)
        y = _normed(x * tl.load(f_ptr + t.to(tl.int64) * G + g), w_ptr + g * swg + i, offset, im, HAS_W)
        v = tl.math.div_rn(y, sc)
        v = tl.where(v > 448.0, 448.0, tl.where(v < -448.0, -448.0, v))
        _store_fp8(q_ptr, t.to(tl.int64) * sq + g * D + i, v, im)


@triton.jit
def _normed(y, w_at, offset, m, HAS_W: tl.constexpr):
    """Values already over their row's root mean square, times their weight, as a BF16 store of them rounds them."""
    if HAS_W:
        y = y * (tl.load(w_at, mask=m, other=0.0).to(tl.float32) + offset)
    return y.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["tokens"])
def pair_kernel(x_ptr, sxa, sxb, w_ptr, groups, swg, y_ptr, sya, syb, B, n_blocks,
                x2_ptr, sx2a, sx2b, w2_ptr, groups2, swg2, y2_ptr, sy2a, sy2b, B2, n_blocks2, tokens,
                pos_ptr, f_ptr, sf, n_table, D, R, eps, offset, scale,
                NORM: tl.constexpr, HAS_W: tl.constexpr, GROUPED: tl.constexpr, GROUPED2: tl.constexpr,
                ROPE: tl.constexpr, TABLE: tl.constexpr, IN_PLACE: tl.constexpr, IN_PLACE2: tl.constexpr,
                HB: tl.constexpr, BD: tl.constexpr, PDL: tl.constexpr = 0):
    """Two head tensors of the same tokens (queries and keys) in one launch: the first tokens * n_blocks programs the
    first tensor's heads, the rest the second's, each the body rope rows run (_rows_body), its own weight. PDL: a
    programmatic dependent (_dependent)."""
    _dependent(PDL)
    pid = tl.program_id(0)
    first = tokens * n_blocks
    if pid < first:
        _rows_body(pid, x_ptr, sxa, sxb, x_ptr, 0, 0, x_ptr, 0, 0, w_ptr, groups, swg, y_ptr, sya, syb,
                   pos_ptr, f_ptr, sf, n_table, 0, B, n_blocks, D, R, eps, offset, scale, x_ptr, 0, 0,
                   NORM, False, HAS_W, GROUPED, 0, ROPE, TABLE, IN_PLACE, False, HB, BD, 0)
    else:
        _rows_body(pid - first, x2_ptr, sx2a, sx2b, x2_ptr, 0, 0, x2_ptr, 0, 0, w2_ptr, groups2, swg2, y2_ptr, sy2a,
                   sy2b, pos_ptr, f_ptr, sf, n_table, 0, B2, n_blocks2, D, R, eps, offset, scale, x2_ptr, 0, 0,
                   NORM, False, HAS_W, GROUPED2, 0, ROPE, TABLE, IN_PLACE2, False, HB, BD, 0)


@triton.jit(do_not_specialize=[])
def softplus_decay_kernel(x_ptr, sxa, b_ptr, rate_ptr, g_ptr, sga, y_ptr, sya, beta_ptr, sba, N, n_blocks,
                          HAS_GATE: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = 0):
    """y[t][i] = -rate[i] * softplus(x[t][i] + bias[i]) (softplus(v) = v past 20, log1p(exp(v)) below), and with a
    gate beta[t][i] = sigmoid(g[t][i]), BLOCK values of one row a program; FP32 inside, with the CUDA math library's
    exp and log1p and an IEEE division (the values torch's own softplus and sigmoid give on CUDA). PDL: a programmatic
    dependent (_dependent)."""
    _dependent(PDL)
    pid = tl.program_id(0)
    t = (pid // n_blocks).to(tl.int64)
    i = (pid % n_blocks) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    x = tl.load(x_ptr + t * sxa + i, mask=m, other=0.0).to(tl.float32)
    bias = tl.load(b_ptr + i, mask=m, other=0.0).to(tl.float32)
    rate = tl.load(rate_ptr + i, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + t * sya + i, epilogue.softplus_decay(x, bias, rate).to(y_ptr.dtype.element_ty), mask=m)
    if HAS_GATE:
        g = tl.load(g_ptr + t * sga + i, mask=m, other=0.0).to(tl.float32)
        tl.store(beta_ptr + t * sba + i, epilogue.sigmoid_torch(g).to(beta_ptr.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=["B"])
def long_rows_kernel(x_ptr, sxa, sxb, r_ptr, sra, srb, z_ptr, sza, szb, w_ptr, groups, swg, y_ptr, sya, syb, B, D, eps,
                     offset, NORM: tl.constexpr, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, GATE: tl.constexpr,
                     CHUNK: tl.constexpr, ONE_PASS: tl.constexpr = False, PDL: tl.constexpr = 0):
    """One row wider than one block per program: ONE_PASS (CHUNK at least the row's width), the row held in registers
    and read once, its sum of squares one reduction over CHUNK lanes; else two passes of CHUNK values: the sums of
    squares (adding the residual and storing it), then the normalized row. A fixed order whatever the row count. PDL
    as act_mul_kernel's (programmatic dependent launch: speed only)."""
    r = tl.program_id(0)
    a = (r // B).to(tl.int64)
    b = (r % B).to(tl.int64)
    x_row = x_ptr + a * sxa + b * sxb
    r_row = r_ptr + a * sra + b * srb
    if PDL != 0:
        gdc_wait()
    if ONE_PASS:
        d = tl.arange(0, CHUNK)
        dm = d < D
        x = tl.load(x_row + d, mask=dm, other=0.0).to(tl.float32)
        if HAS_RES:
            s = (tl.load(r_row + d, mask=dm, other=0.0).to(tl.float32) + x).to(r_ptr.dtype.element_ty)
            tl.store(r_row + d, s, mask=dm)
            x = s.to(tl.float32)
        if PDL == 1:
            gdc_launch_dependents()
        if NORM == 1:
            inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        elif NORM == 2:
            inv = tl.math.rsqrt(tl.sum(x * x, axis=0) + eps)
        else:
            inv = 1.0
        y = x * inv
        if HAS_W:
            y = y * (tl.load(w_ptr + (r % groups).to(tl.int64) * swg + d, mask=dm, other=0.0).to(tl.float32) + offset)
        if GATE != 0:
            g = tl.load(z_ptr + a * sza + b * szb + d, mask=dm, other=0.0).to(tl.float32)
            if GATE == 1:
                y = y * (g * epilogue.sigmoid(g))
            else:
                y = y * epilogue.sigmoid(g)
        tl.store(y_ptr + a * sya + b * syb + d, y.to(y_ptr.dtype.element_ty), mask=dm)
        if PDL == 2:
            gdc_launch_dependents()
        return
    acc = tl.zeros([CHUNK], dtype=tl.float32)
    for start in range(0, D, CHUNK):
        d = start + tl.arange(0, CHUNK)
        dm = d < D
        x = tl.load(x_row + d, mask=dm, other=0.0).to(tl.float32)
        if HAS_RES:
            s = (tl.load(r_row + d, mask=dm, other=0.0).to(tl.float32) + x).to(r_ptr.dtype.element_ty)
            tl.store(r_row + d, s, mask=dm)
            x = s.to(tl.float32)
        acc += x * x
    if NORM == 1:
        inv = tl.math.rsqrt(tl.sum(acc, axis=0) / D + eps)
    elif NORM == 2:
        inv = tl.math.rsqrt(tl.sum(acc, axis=0) + eps)
    else:
        inv = 1.0
    z_row = z_ptr + a * sza + b * szb
    y_row = y_ptr + a * sya + b * syb
    w_row = w_ptr + (r % groups).to(tl.int64) * swg
    for start in range(0, D, CHUNK):
        d = start + tl.arange(0, CHUNK)
        dm = d < D
        if HAS_RES:
            x = tl.load(r_row + d, mask=dm, other=0.0).to(tl.float32)
        else:
            x = tl.load(x_row + d, mask=dm, other=0.0).to(tl.float32)
        y = x * inv
        if HAS_W:
            y = y * (tl.load(w_row + d, mask=dm, other=0.0).to(tl.float32) + offset)
        if GATE != 0:
            g = tl.load(z_row + d, mask=dm, other=0.0).to(tl.float32)
            if GATE == 1:
                y = y * (g * epilogue.sigmoid(g))
            else:
                y = y * epilogue.sigmoid(g)
        tl.store(y_row + d, y.to(y_ptr.dtype.element_ty), mask=dm)


@triton.jit(do_not_specialize=["n_rows", "B"])
def act_mul_kernel(g_ptr, sga, sgb, u_ptr, sua, sub, y_ptr, sya, syb, n_rows, B, N, n_blocks, q_ptr, sq, s_ptr,
                   ACT: tl.constexpr, INTERLEAVED: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = 0,
                   QUANT: tl.constexpr = False):
    """y[row][i] = act(g[row][i]) * u[row][i] for BLOCK columns of one row a program; INTERLEAVED: g and u alternate
    in one row of x (g_ptr), read as pairs. PDL (launched with programmatic dependent launch): 0 none; 1, 2, 3 wait
    for the kernel before (griddepcontrol.wait: its writes visible) before any load, so the program's start overlaps
    its end, and let the kernel after start once this program has loaded its inputs (1), stored its outputs (2), or
    when it exits (3). Speed only: the values computed are the same. QUANT (a row one program, y BF16): the row
    also as the projections' FP8 row quantizer gives it, values q[row * sq + i] (each E4M3 value in BF16) and the
    scale s[row]."""
    pid = tl.program_id(0)
    row = pid // n_blocks
    a = (row // B).to(tl.int64)
    b = (row % B).to(tl.int64)
    i = (pid % n_blocks) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    if PDL != 0:
        gdc_wait()
    if INTERLEAVED:
        pair = tl.arange(0, 2)
        both = tl.load(g_ptr + a * sga + b * sgb + (2 * i)[:, None] + pair[None, :], mask=m[:, None],
                       other=0.0).to(tl.float32)
        g, u = tl.split(both)
    else:
        g = tl.load(g_ptr + a * sga + b * sgb + i, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + a * sua + b * sub + i, mask=m, other=0.0).to(tl.float32)
    if PDL == 1:
        gdc_launch_dependents()
    y = epilogue.act_mul(g, u, ACT)
    tl.store(y_ptr + a * sya + b * syb + i, y.to(y_ptr.dtype.element_ty), mask=m)
    if QUANT:
        v, sc = _fp8_row(tl.where(m, y.to(tl.bfloat16).to(tl.float32), 0.0))
        _store_fp8(q_ptr, row.to(tl.int64) * sq + i, v, m)
        tl.store(s_ptr + row, sc)
    if PDL == 2:
        gdc_launch_dependents()


@triton.jit(do_not_specialize=[])
def silu_gates_kernel(x_ptr, sx, y_ptr, sy, w_ptr, sw, N, R, inverse, scale, q_ptr, sq, s_ptr,
                      BLOCK: tl.constexpr, HAS_W: tl.constexpr, PDL: tl.constexpr = 0, QUANT: tl.constexpr = False):
    """One row of x (N values, BLOCK at least N) a program, d = x * inverse in FP32 (torch's divide of a CUDA tensor by
    a number: times the FP32 reciprocal): y[row][i] = sigmoid(d[i]) * d[i] for the first R values, w[row][j] = sigmoid(d[R + j]) * scale in FP32
    for the rest (HAS_W): act_mul_kernel's arithmetic for both, so each output has the bits of torch's divide and
    then sigmoid_mul. PDL as act_mul_kernel's. QUANT (y BF16): y's row also as the projections' FP8 row quantizer
    gives it, values q[row * sq + i] and the scale s[row]."""
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    m = i < N
    low = i < R
    if PDL != 0:
        gdc_wait()
    x = tl.load(x_ptr + row * sx + i, mask=m, other=0.0).to(tl.float32)
    if PDL == 1:
        gdc_launch_dependents()
    gate, d = epilogue.silu_gates(x, inverse)
    y = gate * d
    tl.store(y_ptr + row * sy + i, y.to(y_ptr.dtype.element_ty), mask=low)
    if HAS_W:
        tl.store(w_ptr + row * sw + (i - R), gate * scale, mask=m & (i >= R))
    if QUANT:
        v, sc = _fp8_row(tl.where(low, y.to(tl.bfloat16).to(tl.float32), 0.0))
        _store_fp8(q_ptr, row * sq + i, v, low)
        tl.store(s_ptr + row, sc)
    if PDL == 2:
        gdc_launch_dependents()


@triton.jit(do_not_specialize=[])
def stream_sum_kernel(x_ptr, sxt, sxs, g_ptr, sgt, sgs, sgd, y_ptr, syt, S, D, n_blocks, scale, q_ptr, sq, s_ptr,
                      f_ptr, w_ptr, swg, offset,
                      HAS_GATE: tl.constexpr, ACT: tl.constexpr, BLOCK: tl.constexpr, QUANT: tl.constexpr = False,
                      NORMED: tl.constexpr = 0, PDL: tl.constexpr = 0):
    """y[t][d] = scale * the sum over s = 0 .. S - 1, in that order, of act(g[t][s][d]) * x[t][s][d] (g one value per
    stream when sgd is 0; without a gate the plain sum), BLOCK values of one token a program. QUANT (a token one
    program, y BF16): the row also as the projections' FP8 row quantizer gives it, values q[t * sq + d] (each E4M3
    value in BF16) and the scale s[t]. NORMED: x holds the streams before their norm, normed here from
    token_codes_kernel's factors f[t * S + s] (2: times offset + weight w[s * swg + d]), the rows it leaves unwritten.
    PDL: a programmatic dependent (_dependent)."""
    _dependent(PDL)
    pid = tl.program_id(0)
    t = (pid // n_blocks).to(tl.int64)
    d = (pid % n_blocks) * BLOCK + tl.arange(0, BLOCK)
    m = d < D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in range(0, S):
        x = tl.load(x_ptr + t * sxt + s * sxs + d, mask=m, other=0.0).to(tl.float32)
        if NORMED != 0:
            x = _normed(x * tl.load(f_ptr + t * S + s), w_ptr + s * swg + d, offset, m, NORMED == 2)
        if HAS_GATE:
            g = tl.load(g_ptr + t * sgt + s * sgs + d * sgd, mask=m, other=0.0).to(tl.float32)
            x = epilogue.act(g, ACT) * x
        acc += x
    y = acc * scale
    tl.store(y_ptr + t * syt + d, y.to(y_ptr.dtype.element_ty), mask=m)
    if QUANT:
        v, sc = _fp8_row(tl.where(m, y.to(tl.bfloat16).to(tl.float32), 0.0))
        _store_fp8(q_ptr, t * sq + d, v, m)
        tl.store(s_ptr + t, sc)


@triton.jit(do_not_specialize=[])
def gated_add_kernel(x_ptr, sx, y_ptr, sy, g_ptr, sg, o_ptr, so, D, n_blocks,
                     HAS_GATE: tl.constexpr, ACT: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = 0):
    """o[t][d] = x[t][d] + act(g[t]) * y[t][d] (one gate a row; without a gate x + y), BLOCK values of one row a
    program, in FP32: the product rounded, then the sum (no fused multiply-add: the bits of torch's two operations),
    the kernel core's gated_add (crit_kcore.epilogue), which an experts kernel's combine computes too (grouped-experts'
    combine_add: crit_plugins.fused's gated_add hook). The sigmoid (ACT 3) is torch's on CUDA, bit for bit: the CUDA
    math library's exp and an IEEE division (softplus_decay_kernel's gate), not the kernel core's sigmoid, so a gate's
    logits fused here keep torch.sigmoid's bits. PDL: a programmatic dependent (_dependent)."""
    _dependent(PDL)
    pid = tl.program_id(0)
    t = (pid // n_blocks).to(tl.int64)
    d = (pid % n_blocks) * BLOCK + tl.arange(0, BLOCK)
    m = d < D
    x = tl.load(x_ptr + t * sx + d, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + t * sy + d, mask=m, other=0.0).to(tl.float32)
    if HAS_GATE:
        g = tl.load(g_ptr + t * sg).to(tl.float32)
    else:
        g = 0.0
    tl.store(o_ptr + t * so + d, epilogue.gated_add(x, y, g, m, HAS_GATE, ACT).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=[])
def stream_add_kernel(h_ptr, sht, shs, x_ptr, sxt, w_ptr, swt, sws, S, D, n_blocks,
                      HAS_W: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = 0):
    """h[t][s][d] += w[t][s] * x[t][d] for every stream s (w 1 without weights), in place, BLOCK values of one token a
    program; FP32 inside, stored in h's dtype. PDL: a programmatic dependent (_dependent)."""
    _dependent(PDL)
    pid = tl.program_id(0)
    t = (pid // n_blocks).to(tl.int64)
    d = (pid % n_blocks) * BLOCK + tl.arange(0, BLOCK)
    m = d < D
    x = tl.load(x_ptr + t * sxt + d, mask=m, other=0.0).to(tl.float32)
    for s in range(0, S):
        at = h_ptr + t * sht + s * shs + d
        if HAS_W:
            add = tl.load(w_ptr + t * swt + s * sws).to(tl.float32) * x
        else:
            add = x
        tl.store(at, (tl.load(at, mask=m, other=0.0).to(tl.float32) + add).to(h_ptr.dtype.element_ty), mask=m)


# QUANT: 1 FP8 rows (E4M3 codes, one FP32 scale a row: amax / 448, at least 1e-12), 2 NVFP4 (E2M1 codes, one E4M3 scale
# a 16-value block under the input scale g, in cuBLASLt's 128 x 4 tiled layout). The quantizers' arithmetic is that of
# the projections' quantizers (mma-rows quantize_fp8_rows and quantize_nvfp4), on the normalized row rounded to BF16
# as rms_norm would write it, so the codes and scales are those of rms_norm followed by the quantizer.

@triton.jit
def _e2m1_codes(v):
    """The nearest E2M1 code of each v (already over its block's scale), ties to the even code, saturating at 6,
    bit 3 set where v < 0; NaN gives 0."""
    a = tl.abs(v)
    code = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))
    return code | tl.where(v < 0, 8, 0)


@triton.jit(do_not_specialize=["n_rows"])
def rows_quant_kernel(x_ptr, sxa, sxb, r_ptr, sra, srb, w_ptr, q_ptr, sq, s_ptr, n_rows, B, D, eps, offset, g, g_rcp,
                      ct, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, QUANT: tl.constexpr, HB: tl.constexpr,
                      BD: tl.constexpr, PDL: tl.constexpr = 0):
    """rms_norm's rows (_rows_body without rope, gates or groups: the same loads, sums and products in the same
    layout, so the same bits) quantized for a projection: codes row r at q[r * sq], scales at s. PDL: a programmatic
    dependent (_dependent)."""
    _dependent(PDL)
    pid = tl.program_id(0)
    r = pid * HB + tl.arange(0, HB)
    rm = r < n_rows
    a_rows = (r // B).to(tl.int64)
    b = (r % B).to(tl.int64)
    d = tl.arange(0, BD)
    dm = d < D
    m = rm[:, None] & dm[None, :]
    x_rows = a_rows * sxa + b * sxb
    x = tl.load(x_ptr + x_rows[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32)
    if HAS_RES:
        r_rows = a_rows * sra + b * srb
        s = (tl.load(r_ptr + r_rows[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32) + x)
        s = s.to(r_ptr.dtype.element_ty)
        tl.store(r_ptr + r_rows[:, None] + d[None, :], s, mask=m)
        x = s.to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * inv[:, None]
    if HAS_W:
        y = y * (tl.load(w_ptr + d, mask=dm, other=0.0).to(tl.float32) + offset)[None, :]
    y = tl.where(m, y.to(tl.bfloat16).to(tl.float32), 0.0)   # the BF16 row the quantizer would read
    rows = r.to(tl.int64)
    if QUANT == 1:
        nan = tl.max(tl.where(y != y, 1, 0), axis=1)
        amax = tl.where(nan > 0, float("nan"), tl.max(tl.abs(y), axis=1))
        sc = amax * (1.0 / 448.0)
        sc = tl.where(sc < 1e-12, 1e-12, sc)
        v = tl.math.div_rn(y, sc[:, None])
        v = tl.where(v > 448.0, 448.0, tl.where(v < -448.0, -448.0, v))
        codes = v.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(q_ptr + rows[:, None] * sq + d[None, :], codes, mask=m)
        tl.store(s_ptr + rows, sc, mask=rm)
    else:
        blocks = tl.reshape(y, (HB, BD // 16, 16))
        nan = tl.max(tl.where(blocks != blocks, 1, 0), axis=2)
        amax = tl.where(nan > 0, float("nan"), tl.max(tl.abs(blocks), axis=2))
        bs = (amax * (1.0 / 6.0)) * g
        bs = tl.where(bs > 448.0, 448.0, bs)
        sb = bs.to(tl.float8e4nv)
        unit = sb.to(tl.float32) * g_rcp
        positive = unit > 0.0   # a zero (or NaN) scale gives code 0 for its block
        unit = tl.where(unit < 1e-30, 1e-30, unit)
        q = tl.where(positive[:, :, None], tl.math.div_rn(blocks, unit[:, :, None]), 0.0)
        pairs = tl.reshape(_e2m1_codes(q), (HB, BD // 2, 2))
        lo, hi = tl.split(pairs)
        byte = (lo | (hi << 4)).to(tl.uint8)
        h = tl.arange(0, BD // 2)
        tl.store(q_ptr + rows[:, None] * sq + h[None, :], byte, mask=rm[:, None] & (h < D // 2)[None, :])
        j = tl.arange(0, BD // 16)
        rr = (r & 127)[:, None]
        at = (((r >> 7)[:, None] * ct + (j >> 2)[None, :]).to(tl.int64) * 512 + (rr & 31) * 16 + (rr >> 5) * 4
              + (j & 3)[None, :])
        tl.store(s_ptr + at, sb.to(tl.uint8, bitcast=True), mask=rm[:, None] & (j < D // 16)[None, :])
