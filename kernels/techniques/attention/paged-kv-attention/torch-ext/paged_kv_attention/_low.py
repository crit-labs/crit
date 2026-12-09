"""The low-prefill structure's kernel (prefill_low): a causal prompt chunk of one sequence in low precision, for quality
mode speed only. Its arithmetic, host form and torch fallback are attention-state's code/low_precision.py
(prompt_attention): SageAttention2's 8-bit form (INT8 queries times smoothed INT8 keys, FP8 probabilities times FP8
values, FP32 sums per key group) and an FP4 form (MXFP4 queries and smoothed keys through dot_scaled, FP8 P V).

A program takes BLOCK_M rows, the chunk's tokens times one KV head's G query heads (row r: token r // G, query head
kvh * G + r % G), so the keys and values a group quantizes serve every query head that reads them. It walks the
positions in groups of GROUP from position 0 with one online softmax (natural exponents, FP32 row sums):

- the groups wholly at or below the tile's first token: every row in low precision (_low_scores, _low_values);
- the groups from there to the tile's last token: each row in low precision where the group lies wholly at or below
  its own position, else in the queries' 16-bit type, causal (the group holding the row's own position).

A row's choice and every value it reads follow its own position only, never the tile's or the chunk's, and every
product the two loops share is the same helper with explicit FMAs (the compiler contracts nothing differently in one
loop than in the other): a row's bits are those of the same row in any chunk at any position (row-exact).
"""
import triton
import triton.language as tl

from crit_kcore import attention_softmax as asm
from crit_kcore import formats

from ._kernels import _page_tile, _row

INT8_MAX, E4M3_MAX, E2M1_MAX = 127.0, 448.0, 6.0


@triton.jit
def _int8_rows(x):
    """FP32 rows x [M, N] at their own scale amax / 127 (at least 1e-30) -> (INT8 codes rounded half away from zero,
    scale [M]): the int8 rule of low_precision.int8_rows."""
    s = tl.maximum(tl.max(tl.abs(x), axis=1) / 127.0, 1e-30)
    y = x / s[:, None]
    return tl.where(y >= 0, y + 0.5, y - 0.5).to(tl.int8), s


@triton.jit
def _mxfp4_rows(x, M: tl.constexpr, N: tl.constexpr):
    """FP32 rows x [M, N] as MXFP4 -> (E2M1 codes two a byte along N, the first in the low nibble [M, N // 2] uint8,
    E8M0 scales [M, N // 32] uint8): per 32 values the power of two 2^ceil(log2(amax / 6)) within 2^-126 .. 2^127,
    each code the nearest E2M1 value of x over it, ties to even (low_precision.fp4_rows)."""
    xb = tl.reshape(x, (M, N // 32, 32))
    y = tl.max(tl.abs(xb), axis=2) / 6.0
    bits = y.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)   # ceil(log2 y) for a normal y
    e = tl.minimum(tl.maximum(tl.where(y > 0, e, -126), -126), 127)
    byte = e + 127
    code = formats.e2m1_codes_f64(xb / formats.e8m0_values(byte)[:, :, None])   # comparisons only: exact in FP32
    lo, hi = tl.split(tl.reshape(code, (M, N // 2, 2)))
    return (lo | (hi << 4)).to(tl.uint8), byte.to(tl.uint8)


@triton.jit
def _kv_group(n, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr, fk_ptr, fv_ptr, kvh, paged, end, pos0, k_mult, v_mult,
              stride_fk, stride_fv, d, D: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr, KIND: tl.constexpr,
              HW_FP8: tl.constexpr, FRESH: tl.constexpr):
    """Keys and values at positions n [GROUP] as FP32 [GROUP, D], as the pages decode them (a code times its
    multiplier or its position's scale) below `paged`, from the chunk's fresh 16-bit rows from `paged` to `end` (with
    FRESH), zero from `end` on."""
    pm = n < paged
    pg = tl.load(tab_ptr + n // PAGE, mask=pm, other=0)
    slot = pg.to(tl.int64) * PAGE + n % PAGE
    kc = _page_tile(_row(k_ptr, slot, HKV, kvh, D, KIND), d, pm, D, KIND, HW_FP8, tl.float32)
    vc = _page_tile(_row(v_ptr, slot, HKV, kvh, D, KIND), d, pm, D, KIND, HW_FP8, tl.float32)
    if KIND >= 2:
        kf = kc * tl.load(ks_ptr + slot * HKV + kvh, mask=pm, other=0.0)[:, None]
        vf = vc * tl.load(vs_ptr + slot * HKV + kvh, mask=pm, other=0.0)[:, None]
    else:
        kf = kc * k_mult
        vf = vc * v_mult
    if FRESH:
        fm = (n >= paged) & (n < end)
        t = (n - pos0).to(tl.int64)
        fk = tl.load(fk_ptr + t[:, None] * stride_fk + kvh * D + d[None, :], mask=fm[:, None], other=0.0)
        fv = tl.load(fv_ptr + t[:, None] * stride_fv + kvh * D + d[None, :], mask=fm[:, None], other=0.0)
        kf = tl.where(fm[:, None], fk.to(tl.float32), kf)
        vf = tl.where(fm[:, None], fv.to(tl.float32), vf)
    return kf, vf


@triton.jit
def _low_scores(qa, qb, qf, kf, sm_scale, GROUP: tl.constexpr, D: tl.constexpr, QK: tl.constexpr):
    """Scores [M, GROUP] of the rows over one group in low precision: the group's mean key subtracted from its keys,
    which are then quantized (QK 8: INT8 rows, qa the queries' INT8 codes, qb their scales times the softmax scale;
    QK 4: MXFP4, qa the queries' packed codes, qb their E8M0 scales), plus each row's 16-bit query qf (FP32) times the
    mean, times the softmax scale."""
    km = tl.sum(kf, axis=0) / GROUP
    kc = kf - km[None, :]
    qm = tl.sum(qf * km[None, :], axis=1) * sm_scale
    if QK == 8:
        ki, ks = _int8_rows(kc)
        s = tl.fma(tl.dot(qa, tl.trans(ki)).to(tl.float32), qb[:, None] * ks[None, :], qm[:, None])
    else:
        kp, kx = _mxfp4_rows(kc, GROUP, D)
        s = tl.fma(tl.dot_scaled(qa, qb, "e2m1", tl.trans(kp), kx, "e2m1"), sm_scale, qm[:, None])
    return s


@triton.jit
def _low_values(p, vf, OUT: tl.constexpr, PV8: tl.constexpr):
    """P V of one group [M, D] in FP32: PV8, the probabilities times 448 and the values per channel at amax / 448 (at
    least 1e-30) as E4M3, their product on the FP8 tensor cores (FP32 out: the group's sums, the two-level
    accumulation), times the channels' scales / 448; else the probabilities and values in OUT (16 bits)."""
    if PV8:
        vs = tl.maximum(tl.max(tl.abs(vf), axis=0) / 448.0, 1e-30)
        v8 = (vf / vs[None, :]).to(tl.float8e4nv)
        p8 = (p * 448.0).to(tl.float8e4nv)
        y = tl.dot(p8, v8) * (vs / 448.0)[None, :]
    else:
        y = tl.dot(p.to(OUT), vf.to(OUT))
    return y


# A chunk's length, position and first fresh position are values, never constants of the kernel: a chunk of one token,
# or one at position 1, launches the kernel every other chunk does.
@triton.jit(do_not_specialize=["T", "pos0", "first0"])
def _low_prefill_kernel(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr, out_ptr, lse_ptr, pos_ptr, fk_ptr, fv_ptr,
                        first_ptr, sink_ptr, T, pos0, first0, sm_scale, k_mult, v_mult, stride_qt, stride_qh,
                        stride_ot, stride_oh, stride_fk, stride_fv,
                        HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                        BLOCK_M: tl.constexpr, GROUP: tl.constexpr, PAGE: tl.constexpr, KIND: tl.constexpr,
                        HW_FP8: tl.constexpr, QK: tl.constexpr, PV8: tl.constexpr, LSE: tl.constexpr,
                        POS_T: tl.constexpr, FRESH: tl.constexpr, FIRST_T: tl.constexpr, SINKS: tl.constexpr):
    """Program (tile, KV head): the tile's BLOCK_M rows of the chunk at positions pos0.. (with POS_T read from pos_ptr
    on the device) over their positions 0..own (the module's description); FRESH: the positions from `first` (first0,
    or with FIRST_T read from first_ptr) on from the chunk's fresh rows fk_ptr, fv_ptr ([T][HKV][D] in the queries'
    dtype). SINKS: each head's sink logit folded into its rows' final state. out [T][HQ][D] in its own dtype, lse
    [T][HQ] FP32 with LSE."""
    mb = tl.program_id(0)
    kvh = tl.program_id(1)
    if POS_T:
        pos0 = tl.load(pos_ptr).to(tl.int32)
    if FIRST_T:
        first0 = tl.load(first_ptr).to(tl.int32)
    r = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    tok = r // G
    head = kvh * G + r % G
    rmask = tok < T
    d = tl.arange(0, D)
    q = tl.load(q_ptr + tok.to(tl.int64)[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
                mask=rmask[:, None], other=0.0)
    qf = q.to(tl.float32)
    if QK == 8:
        qa, qb = _int8_rows(qf)
        qb = qb * sm_scale
    else:
        qa, qb = _mxfp4_rows(qf, BLOCK_M, D)
    qpos = pos0 + tok
    first_tok = mb * BLOCK_M // G
    end = pos0 + tl.minimum((mb * BLOCK_M + BLOCK_M - 1) // G + 1, T)   # past the tile's last token's position
    full = (pos0 + first_tok + 1) // GROUP * GROUP                      # groups every row reads in low precision
    paged = tl.minimum(tl.maximum(first0, pos0), end) if FRESH else end
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for n0 in range(0, full, GROUP):
        n = n0 + tl.arange(0, GROUP)
        kf, vf = _kv_group(n, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr, fk_ptr, fv_ptr, kvh, paged, end, pos0, k_mult,
                           v_mult, stride_fk, stride_fv, d, D, HKV, PAGE, KIND, HW_FP8, FRESH)
        s = _low_scores(qa, qb, qf, kf, sm_scale, GROUP, D, QK)
        p, alpha, m_new = asm.step(s, m_i, False)
        l_i = tl.fma(l_i, alpha, tl.sum(p, axis=1))
        acc = tl.fma(acc, alpha[:, None], _low_values(p, vf, q.dtype, PV8))
        m_i = m_new
    for n0 in range(full, end, GROUP):
        n = n0 + tl.arange(0, GROUP)
        kf, vf = _kv_group(n, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr, fk_ptr, fv_ptr, kvh, paged, end, pos0, k_mult,
                           v_mult, stride_fk, stride_fv, d, D, HKV, PAGE, KIND, HW_FP8, FRESH)
        low = qpos >= n0 + GROUP - 1          # the group lies wholly at or below the row's own position
        s16 = tl.dot(q, tl.trans(kf.to(q.dtype))) * sm_scale
        s = tl.where(low[:, None], _low_scores(qa, qb, qf, kf, sm_scale, GROUP, D, QK), s16)
        s = tl.where(n[None, :] <= qpos[:, None], s, float("-inf"))
        p, alpha, m_new = asm.step(s, m_i, False)
        l_i = tl.fma(l_i, alpha, tl.sum(p, axis=1))
        pv16 = tl.dot(p.to(q.dtype), vf.to(q.dtype))
        acc = tl.fma(acc, alpha[:, None], tl.where(low[:, None], _low_values(p, vf, q.dtype, PV8), pv16))
        m_i = m_new
    if SINKS:
        m_i, l_i, keep = asm.sink(m_i, l_i, tl.load(sink_ptr + head, mask=rmask, other=float("-inf")), False)
        acc = acc * keep[:, None]
    o = asm.finish(acc, l_i)
    orow = out_ptr + tok.to(tl.int64)[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :]
    tl.store(orow, o.to(out_ptr.dtype.element_ty), mask=rmask[:, None])
    if LSE:
        tl.store(lse_ptr + tok.to(tl.int64) * HQ + head, asm.lse(m_i, l_i, False), mask=rmask)
