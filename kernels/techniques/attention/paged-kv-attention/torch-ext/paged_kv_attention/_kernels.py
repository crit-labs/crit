"""The Triton kernels behind paged_kv_attention's functions (see __init__.py for what each computes).

Page kinds (KIND): 0 16-bit pages (BF16 or FP16), 1 FP8 E4M3 codes with one multiplier per layer for the keys and one
for the values, 2 FP8 E4M3 codes with an FP32 scale per position and KV head, 3 INT8 codes with an FP32 scale per
position and KV head, 4 NVFP4 with an FP32 scale per position and KV head: a row of dim values in dim / 2 + dim / 16
bytes, its E2M1 codes two a byte (the low nibble first) and then an E4M3 scale per 16 values (_nvfp4_tile decodes a
tile in registers, e2m1 * e4m3 exactly). A position's slot is page * PAGE + offset, its keys at (slot * kv_heads +
head) times a row's stored width (_row).

DERIVE (attend's and prefill's derive=): the keys are not read from key pages but derived from the value rows on read,
k = rope(rms_norm(r) * w, position) in FP32 (_derived_keys), multiplied as two 16-bit parts (_split_dot); the derived tables (ROT / 2 inverse frequencies, then the weight's D values where DW) come in ks_ptr and eps
in k_mult, which a derived launch does not read otherwise.

The online softmax's steps, row sums and folds are the kernel core's (crit_kcore.attention_softmax, natural
exponents: BASE2 False), the E4M3 conversions too (crit_kcore.formats), and an output gate's product (GATE: the
output rounded to its dtype, then times sigmoid(gate) in FP32) the kernel core's act_mul (crit_kcore.epilogue), which
fused-norms' sigmoid_mul computes: its bits.
"""
import triton
import triton.language as tl
from triton.language.extra import libdevice

from crit_kcore import attention_softmax as asm
from crit_kcore import epilogue, formats
from crit_kcore.load import gdc_launch_dependents, gdc_wait   # programmatic dependent launch


@triton.jit
def _values(x, KIND: tl.constexpr, HW_FP8: tl.constexpr, OUT: tl.constexpr, REGS: tl.constexpr = False):
    """Codes or 16-bit values as loaded from a page to the dot product's dtype, exactly (E4M3 codes load as bytes).
    REGS (E4M3 codes, HW_FP8, a 16-bit OUT): converted in registers as loaded (formats.e4m3_in_registers), the same
    values."""
    if (KIND == 1 or KIND == 2) and REGS and HW_FP8 and OUT != tl.float32:
        y = formats.e4m3_in_registers(x, OUT)
    elif KIND == 1 or KIND == 2:
        y = formats.e4m3_to(x, OUT, HW_FP8)
    else:
        y = x.to(OUT)
    return y


@triton.jit
def _row(ptr, slot, HKV: tl.constexpr, kvh, N: tl.constexpr, KIND: tl.constexpr):
    """The first element of a page row of N values (slot, KV head): rows are N elements wide, nvfp4's N / 2 + N / 16
    bytes."""
    if KIND == 4:
        y = ptr + (slot * HKV + kvh) * (N // 2 + N // 16)
    else:
        y = ptr + (slot * HKV + kvh) * N
    return y


@triton.jit
def _nvfp4_tile(rows, cols, mask, N: tl.constexpr, OUT: tl.constexpr, HW_FP8: tl.constexpr):
    """Columns `cols` of nvfp4 page rows (rows: each row's first byte) as OUT values e2m1 * e4m3 before the row's
    scale, exactly (at most 6 significant bits, within FP16's range): the code's nibble of byte col / 2 and the block
    scale at byte N / 2 + col / 16."""
    byte = tl.load(rows[:, None] + (cols // 2)[None, :], mask=mask[:, None], other=0).to(tl.int32)
    code = (byte >> ((cols % 2) * 4)[None, :]) & 15
    scale = tl.load(rows[:, None] + (N // 2 + cols // 16)[None, :], mask=mask[:, None], other=0)
    return (formats.e2m1(code) * 16384.0 * formats.e4m3_to(scale, tl.float32, HW_FP8)).to(OUT)


@triton.jit(do_not_specialize=["rows_total", "first_page"])
def _decode_nvfp4_kernel(src_ptr, ss_ptr, table_ptr, out_ptr, os_ptr, rows_total, first_page,
                         PAGE: tl.constexpr, HKV: tl.constexpr, N: tl.constexpr, W: tl.constexpr,
                         BLOCK_R: tl.constexpr, OUT: tl.constexpr, HW_FP8: tl.constexpr):
    """nvfp4 page rows to "nvfp4:decoded" rows (decode_nvfp4): output row r = (j PAGE + o) HKV + h, page j of the
    range (table entry first_page + j), its N values e2m1 x e4m3 in OUT (_nvfp4_tile: exact) and its FP32 scale as
    stored. Each program BLOCK_R rows; nothing besides the outputs is written."""
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    live = r < rows_total
    j = r // (PAGE * HKV)
    page = tl.load(table_ptr + first_page + j, mask=live, other=0).to(tl.int64)
    src = page * (PAGE * HKV) + r % (PAGE * HKV)
    cols = tl.arange(0, N)
    y = _nvfp4_tile(src_ptr + src * W, cols, live, N, OUT, HW_FP8)
    tl.store(out_ptr + r.to(tl.int64)[:, None] * N + cols[None, :], y, mask=live[:, None])
    tl.store(os_ptr + r, tl.load(ss_ptr + src, mask=live, other=0.0), mask=live)


@triton.jit
def _page_tile(rows, cols, mask, N: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr, OUT: tl.constexpr,
               REGS: tl.constexpr = False):
    """Columns `cols` of page rows of N values (rows: each row's first element, _row) in OUT before their scale,
    exactly: codes or 16-bit values converted (REGS: _values'), nvfp4 decoded; masked rows zero."""
    if KIND == 4:
        y = _nvfp4_tile(rows, cols, mask, N, OUT, HW_FP8)
    else:
        y = _values(tl.load(rows[:, None] + cols[None, :], mask=mask[:, None], other=0), KIND, HW_FP8, OUT, REGS)
    return y


@triton.jit
def _row_values(rows, frows, onp, isf, cols, N: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr):
    """Columns `cols` of cached rows of N values in FP32 before their scale (codes or 16-bit values, exactly): from the
    pages where onp, from the fresh 16-bit rows where isf."""
    pg = _page_tile(rows, cols, onp, N, KIND, HW_FP8, tl.float32)
    fr = tl.load(frows[:, None] + cols[None, :], mask=isf[:, None], other=0.0)
    return tl.where(isf[:, None], fr.to(tl.float32), pg)


@triton.jit
def _derive_inv(rows, frows, onp, isf, rsc, eps, D: tl.constexpr, DC: tl.constexpr, KIND: tl.constexpr,
                HW_FP8: tl.constexpr):
    """Each cached row's 1 / sqrt(mean(r * r) + eps) in FP32, r its values times its scale rsc. The squares are summed
    on the tensor cores, whatever the tile's layout: each as its BF16 rounding and the rounding of the rest, times a
    16-row matrix of ones (16 rows: mma.sync on every GPU), chunk by chunk of DC in order, so a row's sum has one
    order wherever it is read."""
    dc = tl.arange(0, DC)
    ones = tl.full([16, DC], 1.0, tl.bfloat16)
    acc = tl.zeros([16, rsc.shape[0]], tl.float32)
    for ci in tl.static_range(D // DC):
        x = _row_values(rows, frows, onp, isf, ci * DC + dc, D, KIND, HW_FP8) * rsc[:, None]
        x2 = x * x
        hi = x2.to(tl.bfloat16)
        lo = (x2 - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(ones, tl.trans(hi), acc)
        acc = tl.dot(ones, tl.trans(lo), acc)
    ss = tl.max(acc, axis=0)
    return libdevice.rsqrt(ss / D + eps)


@triton.jit
def _derived_keys(rows, frows, onp, isf, rsc, inv, pos, cols, dt_ptr, DW: tl.constexpr, ROT: tl.constexpr,
                  N: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr):
    """Columns `cols` of the keys derived from cached rows at positions `pos`: k = rope(r * inv * w, pos) in FP32, the
    "half" rotation over the first ROT columns (column i < ROT / 2 with column i + ROT / 2: a cos - b sin and
    b cos + a sin, the angle fp32(pos) * freq[i]), as fused-norms' rms_norm_rope computes it."""
    H: tl.constexpr = ROT // 2
    turn = cols < ROT
    low = cols < H
    part = tl.where(low, cols + H, tl.where(turn, cols - H, cols))
    f = (rsc * inv)[:, None]
    x = _row_values(rows, frows, onp, isf, cols, N, KIND, HW_FP8) * f
    xp = _row_values(rows, frows, onp, isf, part, N, KIND, HW_FP8) * f
    if DW:
        x = x * tl.load(dt_ptr + H + cols)[None, :]
        xp = xp * tl.load(dt_ptr + H + part)[None, :]
    freq = tl.load(dt_ptr + tl.where(low, cols, cols - H), mask=turn, other=0.0)
    angle = pos.to(tl.float32)[:, None] * freq[None, :]
    c = libdevice.cos(angle)
    sn = libdevice.sin(angle)
    return tl.where(low[None, :], x * c - xp * sn, tl.where(turn[None, :], x * c + xp * sn, x))


@triton.jit
def _split_dot(q, k, s):
    """s + q k^T for FP32 keys k on the 16-bit tensor cores: k as its 16-bit rounding hi and the rounding of k - hi,
    two dots in that order (about 16 bits of each key's mantissa)."""
    hi = k.to(q.dtype)
    lo = (k - hi.to(tl.float32)).to(q.dtype)
    s = tl.dot(q, tl.trans(hi), s)
    return tl.dot(q, tl.trans(lo), s)


@triton.jit
def _derived_scores(qrow, live, vrow, frow, onp, isf, rsc, pos, dt_ptr, eps, BLOCK_M: tl.constexpr,
                    PIECE: tl.constexpr, D: tl.constexpr, DC: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr,
                    DW: tl.constexpr, ROT: tl.constexpr):
    """_piece_scores over keys derived from the piece's value rows (scaled by rsc), the head dimension in chunks of DC
    (the chained dots keep one dot's k-step order)."""
    dc = tl.arange(0, DC)
    inv = _derive_inv(vrow, frow, onp, isf, rsc, eps, D, DC, KIND, HW_FP8)
    s = tl.zeros([BLOCK_M, PIECE], tl.float32)
    for ci in tl.static_range(D // DC):
        qc = tl.load(qrow[:, None] + (ci * DC + dc)[None, :], mask=live[:, None], other=0.0)
        kc = _derived_keys(vrow, frow, onp, isf, rsc, inv, pos, ci * DC + dc, dt_ptr, DW, ROT, D, KIND, HW_FP8)
        s = _split_dot(qc, kc, s)
    return s


@triton.jit
def _dependent(PDL: tl.constexpr):
    """A programmatic dependent's start (PDL 1, the launch's launch_pdl): wait for the kernel before it in the stream
    (its writes visible), then let the next kernel start its programs, which wait the same way. Speed only."""
    if PDL != 0:
        gdc_wait()
        gdc_launch_dependents()


# -- round slots ------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n", "per"],   # a round's positions; its slots, rows and positions: slices of a round's
            do_not_specialize_on_alignment=["slot_ptr", "row_ptr", "pos_ptr"])
def _round_slots_kernel(cap_ptr, table_ptr, slot_ptr, row_ptr, pos_ptr, out_ptr, n, per, table_pages, stride_table,
                        page, dump_slot, HAS_ROWS: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = 0):
    """Each position's KV slot through its round slot's page table: page * table[slot][position // page] + position %
    page where 0 <= position < the slot's capacity, else the dump page's first slot (round_slots). Position i takes
    entry i // per of the slots (of the rows with HAS_ROWS). PDL: _dependent."""
    _dependent(PDL)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < n
    entry = i // per
    if HAS_ROWS:   # the round slot of each position's row
        row = tl.load(row_ptr + entry, mask=live, other=0).to(tl.int64)
        slot = tl.load(slot_ptr + row, mask=live, other=0).to(tl.int64)
    else:
        slot = tl.load(slot_ptr + entry, mask=live, other=0).to(tl.int64)
    p = tl.load(pos_ptr + i, mask=live, other=0).to(tl.int64)
    capacity = tl.load(cap_ptr + slot, mask=live, other=0).to(tl.int64)
    # Below 0 every page index clamps to 0, so the quotient's rounding there does not matter; a position past the
    # table clamps to its last page (both are outside the capacity and give the dump slot anyway).
    index = tl.minimum(tl.maximum(p // page, 0), table_pages - 1)
    found = tl.load(table_ptr + slot * stride_table + index, mask=live, other=0).to(tl.int64)
    inside = (p >= 0) & (p < capacity)
    tl.store(out_ptr + i, tl.where(inside, found * page + p % page, dump_slot), mask=live)


# -- writes -----------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=[])
def _write_kernel(k_ptr, v_ptr, slot_ptr, kp_ptr, vp_ptr, ks_ptr, vs_ptr, stride_kt, stride_kh, stride_vt, stride_vh,
                  k_div, v_div, HKV: tl.constexpr, D: tl.constexpr, DV: tl.constexpr, BD: tl.constexpr,
                  KIND: tl.constexpr, PDL: tl.constexpr = 0):
    """One token's KV head (axis 1: keys 0..HKV-1, values HKV..2HKV-1) into its slot; a slot below 0 is skipped. PDL:
    _dependent."""
    _dependent(PDL)
    t = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slot_ptr + t).to(tl.int64)
    d = tl.arange(0, BD)
    if slot >= 0:
        if head < HKV:
            h = head
            n = head * 0 + D
            dm = d < D
            x = tl.load(k_ptr + t * stride_kt + h * stride_kh + d, mask=dm, other=0.0).to(tl.float32)
            row = _row(kp_ptr, slot, HKV, h, D, KIND)
            sdst = ks_ptr + slot * HKV + h
            div = k_div
        else:
            h = head - HKV
            n = head * 0 + DV
            dm = d < DV
            x = tl.load(v_ptr + t * stride_vt + h * stride_vh + d, mask=dm, other=0.0).to(tl.float32)
            row = _row(vp_ptr, slot, HKV, h, DV, KIND)
            sdst = vs_ptr + slot * HKV + h
            div = v_div
        dst = row + d
        if KIND == 0:
            tl.store(dst, x.to(dst.dtype.element_ty), mask=dm)
        elif KIND == 1:
            q = tl.minimum(tl.maximum(tl.div_rn(x, div), -448.0), 448.0)
            tl.store(dst, formats.e4m3_codes(q), mask=dm)
        elif KIND == 2:
            scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), axis=0), 448.0), 1e-30)
            q = tl.minimum(tl.maximum(tl.div_rn(x, scale), -448.0), 448.0)
            tl.store(dst, formats.e4m3_codes(q), mask=dm)
            tl.store(sdst, scale)
        elif KIND == 3:
            scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), axis=0), 127.0), 1e-30)
            code = tl.minimum(tl.maximum(libdevice.rint(tl.div_rn(x, scale)), -127.0), 127.0)
            tl.store(dst, code.to(tl.int8), mask=dm)
            tl.store(sdst, scale)
        else:
            _write_nvfp4(x, row, sdst, n, BD)


@triton.jit
def _write_nvfp4(x, row, sdst, n, BD: tl.constexpr):
    """One nvfp4 row of n values (x [BD] FP32, zeros past n; n a multiple of 16) at `row` and its FP32 scale at `sdst`,
    code for code the host codec's (crit_plugins.encodings.nvfp4_kv_rows), in FP64 as it computes: g = FP32(2688 /
    amax) (1 at or below 2^-100), each block of 16 its scale e4m3(amax(block) * g / 6) and its codes e2m1(x * g /
    scale), the row's scale the FP32 quotient 1 / g."""
    x64 = x.to(tl.float64)
    amax = tl.max(tl.abs(x64), axis=0)
    g = tl.where(amax > 7.888609052210118e-31, 2688.0 / tl.maximum(amax, 7.888609052210118e-31), 1.0).to(tl.float32)
    g64 = g.to(tl.float64)
    blocks = tl.reshape(x64, [BD // 16, 16])
    s = formats.e4m3_nearest_f64(tl.minimum(tl.max(tl.abs(blocks), axis=1) * g64 / 6.0, 448.0))
    q = tl.where(s[:, None] > 0, blocks * g64 / tl.maximum(s, 0.001953125)[:, None], 0.0)
    codes = tl.reshape(formats.e2m1_codes_f64(q), [BD // 2, 2])
    nibble = tl.arange(0, 2)
    packed = tl.sum(codes << (nibble * 4)[None, :], axis=1)
    half = tl.arange(0, BD // 2)
    tl.store(row + half, packed.to(tl.uint8), mask=half < n // 2)
    sixteenth = tl.arange(0, BD // 16)
    tl.store(row + n // 2 + sixteenth, formats.e4m3_codes(s.to(tl.float32)), mask=sixteenth < n // 16)
    tl.store(sdst, tl.div_rn(1.0, g))


# -- decode and verify windows, split over KV partitions -------------------------------------------------------------
@triton.jit
def _ancestors(par_ptr, start, c, live, COLS: tl.constexpr):
    """Each column's ancestors and itself within its row's window, as a 64-bit mask (bit j: column j)."""
    one = tl.full(c.shape, 1, tl.int64)
    anc = tl.where(live, one << c, 0)
    par = tl.load(par_ptr + start + c, mask=live, other=-1).to(tl.int64)
    for _ in range(COLS):
        has = par >= 0
        at = tl.where(has, par, 0)
        anc = anc | tl.where(has, one << at, 0)
        par = tl.where(has, tl.load(par_ptr + start + at, mask=has, other=-1).to(tl.int64), -1)
    return anc


@triton.jit
def _piece_scores(qrow, live, krow, nm, BLOCK_M: tl.constexpr, PIECE: tl.constexpr, D: tl.constexpr,
                  DC: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr):
    """The query rows' dot products with a piece's keys, the head dimension in chunks of DC (the chained dots keep a
    full dot's k-step order, so the bits are those of one dot over D; the chunks keep the tiles out of the spills)."""
    dc = tl.arange(0, DC)
    s = tl.zeros([BLOCK_M, PIECE], tl.float32)
    for ci in tl.static_range(D // DC):
        qc = tl.load(qrow[:, None] + (ci * DC + dc)[None, :], mask=live[:, None], other=0.0)
        kc = _page_tile(krow, ci * DC + dc, nm, D, KIND, HW_FP8, qc.dtype)
        s = tl.dot(qc, tl.trans(kc), s)
    return s


@triton.jit
def _piece_values(acc0, acc1, acc2, acc3, alpha, pv, vrow, nm, c0, N: tl.constexpr, DV: tl.constexpr,
                  DC: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr, REGS: tl.constexpr = False):
    """The value accumulators (up to four chunks of DC of the DV value columns from c0 of rows of N values; vrow: each
    row's first element) rescaled by alpha and given a piece's probabilities times its values. REGS: the values'
    codes converted in registers (_values)."""
    dc = tl.arange(0, DC)
    v0 = _page_tile(vrow, c0 + dc, nm, N, KIND, HW_FP8, pv.dtype, REGS)
    acc0 = acc0 * alpha[:, None] + tl.dot(pv, v0)
    if DV // DC > 1:
        v1 = _page_tile(vrow, c0 + DC + dc, nm, N, KIND, HW_FP8, pv.dtype, REGS)
        acc1 = acc1 * alpha[:, None] + tl.dot(pv, v1)
    if DV // DC > 2:
        v2 = _page_tile(vrow, c0 + 2 * DC + dc, nm, N, KIND, HW_FP8, pv.dtype, REGS)
        acc2 = acc2 * alpha[:, None] + tl.dot(pv, v2)
    if DV // DC > 3:
        v3 = _page_tile(vrow, c0 + 3 * DC + dc, nm, N, KIND, HW_FP8, pv.dtype, REGS)
        acc3 = acc3 * alpha[:, None] + tl.dot(pv, v3)
    return acc0, acc1, acc2, acc3


@triton.jit
def _partial_row(off_ptr, r, COLS: tl.constexpr, OFFSETS: tl.constexpr):
    """Row r's first partial row in its launch's partials: with OFFSETS its offset past the launch's first row's (the
    rows' tokens packed one after another), else r * COLS."""
    if OFFSETS:
        return (tl.load(off_ptr + r) - tl.load(off_ptr)).to(tl.int64)
    return r.to(tl.int64) * COLS


@triton.jit
def _store_partials(po_ptr, idx, live, acc0, acc1, acc2, acc3, DV: tl.constexpr, DC: tl.constexpr):
    dc = tl.arange(0, DC)
    row = po_ptr + idx[:, None] * DV
    tl.store(row + dc[None, :], acc0, mask=live[:, None])
    if DV // DC > 1:
        tl.store(row + (DC + dc)[None, :], acc1, mask=live[:, None])
    if DV // DC > 2:
        tl.store(row + (2 * DC + dc)[None, :], acc2, mask=live[:, None])
    if DV // DC > 3:
        tl.store(row + (3 * DC + dc)[None, :], acc3, mask=live[:, None])


@triton.jit
def _piece_rows(rows, frows, onp, isf, cols, N: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr,
                OUT: tl.constexpr):
    """Columns `cols` of a piece's key or value rows of N values in the dot product's dtype: from the pages where onp
    (codes or 16-bit values, exactly; nvfp4 decoded), from the fresh 16-bit rows where isf."""
    pg = _page_tile(rows, cols, onp, N, KIND, HW_FP8, OUT)
    fr = tl.load(frows[:, None] + cols[None, :], mask=isf[:, None], other=0.0)
    return tl.where(isf[:, None], fr.to(OUT), pg)


@triton.jit
def _fresh_scores(qrow, live, krow, frow, onp, isf, BLOCK_M: tl.constexpr, PIECE: tl.constexpr, D: tl.constexpr,
                  DC: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr):
    """_piece_scores with some of the piece's keys from fresh rows: a column's dot products are its own key's, so a
    paged position's score has the bits it has without fresh rows."""
    dc = tl.arange(0, DC)
    s = tl.zeros([BLOCK_M, PIECE], tl.float32)
    for ci in tl.static_range(D // DC):
        qc = tl.load(qrow[:, None] + (ci * DC + dc)[None, :], mask=live[:, None], other=0.0)
        s = tl.dot(qc, tl.trans(_piece_rows(krow, frow, onp, isf, ci * DC + dc, D, KIND, HW_FP8, qc.dtype)), s)
    return s


@triton.jit
def _fresh_values(acc0, acc1, acc2, acc3, alpha, pv, vrow, frow, onp, isf, c0, N: tl.constexpr, DV: tl.constexpr,
                  DC: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr):
    """_piece_values with some of the piece's values from fresh rows (vrow, frow: each row's first element)."""
    dc = tl.arange(0, DC)
    acc0 = acc0 * alpha[:, None] + tl.dot(pv, _piece_rows(vrow, frow, onp, isf, c0 + dc, N, KIND, HW_FP8, pv.dtype))
    if DV // DC > 1:
        acc1 = acc1 * alpha[:, None] + tl.dot(pv, _piece_rows(vrow, frow, onp, isf, c0 + DC + dc, N, KIND, HW_FP8,
                                                              pv.dtype))
    if DV // DC > 2:
        acc2 = acc2 * alpha[:, None] + tl.dot(pv, _piece_rows(vrow, frow, onp, isf, c0 + 2 * DC + dc, N, KIND,
                                                              HW_FP8, pv.dtype))
    if DV // DC > 3:
        acc3 = acc3 * alpha[:, None] + tl.dot(pv, _piece_rows(vrow, frow, onp, isf, c0 + 3 * DC + dc, N, KIND,
                                                              HW_FP8, pv.dtype))
    return acc0, acc1, acc2, acc3


@triton.jit
def _partition(b, n_pieces, n_parts, n_keys, qrow, live, lim, anc, first, count, k_ptr, v_ptr, ks_ptr, vs_ptr,
               tab_ptr, trow, tab_stride, tab_width, kvh, sm_scale, k_mult, v_mult, fk_ptr, fv_ptr, stride_fk,
               stride_fv, fshift, ffirst, ones, vofs, win, wlo, brow, extent, BLOCK_M: tl.constexpr,
               PIECE: tl.constexpr, PAGE: tl.constexpr,
               HKV: tl.constexpr, D: tl.constexpr, DV: tl.constexpr, DVP: tl.constexpr, DC: tl.constexpr,
               KIND: tl.constexpr, HW_FP8: tl.constexpr, TREE: tl.constexpr, FRESH: tl.constexpr,
               DERIVE: tl.constexpr = False, DW: tl.constexpr = False, ROT: tl.constexpr = 0,
               BIAS: tl.constexpr = False):
    """Partition b of a tile's query rows: pieces b, b + n_parts, ... of the row's keys (up to n_keys) in one online
    softmax -> (running maximum, sum, unnormalized output of the DVP value columns from vofs, in up to four DC-wide
    chunks). With FRESH the positions from ffirst on read their keys and values from the fresh rows (row = position -
    fshift; 16-bit, no page scales). win > 0: each row sees the win positions up to its own, and the pieces below
    wlo (the tile's lowest such position) are skipped, a piece no row sees changing no bit. DERIVE: the keys derived
    from the value rows (pages or fresh) at their positions, their scale in the rows (the scores times sm_scale only).
    BIAS: each row's scores for the positions 0 .. extent - 1 behind its own get the row's bias (brow: [BLOCK_M]
    pointers to its FP32 [extent] row; d = the row's position - the key's), after the scale."""
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc0 = tl.zeros([BLOCK_M, DC], tl.float32)
    acc1 = tl.zeros([BLOCK_M, DC], tl.float32)
    acc2 = tl.zeros([BLOCK_M, DC], tl.float32)
    acc3 = tl.zeros([BLOCK_M, DC], tl.float32)
    i0 = b
    if win > 0:
        below = (tl.maximum(wlo, 0) // PIECE).to(tl.int32) - b    # this partition's pieces wholly below the window
        i0 = b + tl.cdiv(tl.maximum(below, 0), n_parts) * n_parts
    for i in range(i0, n_pieces, n_parts):
        n = i * PIECE + tl.arange(0, PIECE)
        nm = n < n_keys
        pg = tl.load(tab_ptr + trow * tab_stride + tl.minimum(n // PAGE, tab_width - 1), mask=nm, other=0)
        slot = pg.to(tl.int64) * PAGE + n % PAGE
        if FRESH:
            isf = nm & (n >= ffirst)
            onp = nm & (n < ffirst)
            t = (n - fshift).to(tl.int64)
        if DERIVE:
            if KIND >= 2:
                rsc = tl.load(vs_ptr + slot * HKV + kvh, mask=nm, other=0.0)
            else:
                rsc = tl.zeros([PIECE], tl.float32) + (v_mult if KIND == 1 else 1.0)
            vrow = _row(v_ptr, slot, HKV, kvh, DV, KIND)
            if FRESH:
                s = _derived_scores(qrow, live, vrow, fv_ptr + t * stride_fv + kvh * DV, onp, isf,
                                    tl.where(isf, 1.0, rsc), n, ks_ptr, k_mult, BLOCK_M, PIECE, D, DC, KIND, HW_FP8,
                                    DW, ROT)
            else:
                s = _derived_scores(qrow, live, vrow, vrow, nm, n < 0, rsc, n, ks_ptr, k_mult, BLOCK_M, PIECE, D, DC,
                                    KIND, HW_FP8, DW, ROT)
            s = s * sm_scale
        elif FRESH:
            s = _fresh_scores(qrow, live, _row(k_ptr, slot, HKV, kvh, D, KIND), fk_ptr + t * stride_fk + kvh * D, onp,
                              isf, BLOCK_M, PIECE, D, DC, KIND, HW_FP8)
        else:
            s = _piece_scores(qrow, live, _row(k_ptr, slot, HKV, kvh, D, KIND), nm, BLOCK_M, PIECE, D, DC, KIND, HW_FP8)
        if DERIVE:
            pass
        elif KIND >= 2:
            ksc = tl.load(ks_ptr + slot * HKV + kvh, mask=nm, other=0.0)
            if FRESH:
                ksc = tl.where(isf, 1.0, ksc)
            s = s * (ksc * sm_scale)[None, :]
        elif FRESH:
            s = s * (tl.where(isf, 1.0, k_mult) * sm_scale)[None, :]
        else:
            s = s * (k_mult * sm_scale)
        if BIAS:
            behind = lim[:, None] - n[None, :]
            near = live[:, None] & nm[None, :] & (behind >= 0) & (behind < extent)
            s = s + tl.load(brow[:, None] + tl.where(near, behind, 0), mask=near, other=0.0)
        if TREE:
            w = n - first
            inw = (w >= 0) & (w < count)
            bit = (anc[:, None] >> tl.where(inw, w, 0)[None, :]) & 1
            vis = nm[None, :] & ((n < first)[None, :] | (inw[None, :] & (bit != 0)))
        else:
            vis = nm[None, :] & (n[None, :] <= lim[:, None])
        if win > 0:
            vis = vis & (n[None, :] > (lim - win)[:, None])
        s = tl.where(vis, s, float("-inf"))
        p, alpha, m_new = asm.step(s, m_i, False)
        if KIND >= 2:
            vsc = tl.load(vs_ptr + slot * HKV + kvh, mask=nm, other=0.0)
            if FRESH:
                vsc = tl.where(isf, 1.0, vsc)
            pv = (p * vsc[None, :]).to(ones.dtype)
        elif FRESH:
            pv = (p * tl.where(isf, 1.0, v_mult)[None, :]).to(ones.dtype)
        else:
            pv = (p * v_mult).to(ones.dtype)
        if FRESH:
            acc0, acc1, acc2, acc3 = _fresh_values(acc0, acc1, acc2, acc3, alpha, pv,
                                                   _row(v_ptr, slot, HKV, kvh, DV, KIND),
                                                   fv_ptr + t * stride_fv + kvh * DV, onp, isf, vofs, DV, DVP, DC,
                                                   KIND, HW_FP8)
        else:
            acc0, acc1, acc2, acc3 = _piece_values(acc0, acc1, acc2, acc3, alpha, pv,
                                                   _row(v_ptr, slot, HKV, kvh, DV, KIND), nm, vofs, DV, DVP, DC, KIND,
                                                   HW_FP8)
        # The row sums on the tensor cores too: a fixed summation order, whatever the tile's layout.
        l_i = l_i * alpha + asm.row_sum(p, ones, True)
        m_i = m_new
    return m_i, l_i, acc0, acc1, acc2, acc3


@triton.jit(do_not_specialize=["stride_fr", "extent"])   # extent: a bias's reach, 1 without one (never specialized)
def _window_kernel(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr, trow_ptr, start_ptr, count_ptr, first_ptr, par_ptr,
                   off_ptr, po_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr, fk_ptr, fv_ptr, fshift_ptr, ffirst_ptr,
                   sink_ptr, stride_qt, stride_qh, stride_ot, stride_oh, stride_fk, stride_fv, stride_fr, tab_stride,
                   tab_width, n_parts, sm_scale, k_mult, v_mult, count_all, win, bias_ptr, extent, COLS: tl.constexpr,
                   CPT: tl.constexpr,
                   HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
                   BLOCK_M: tl.constexpr, PIECE: tl.constexpr, PAGE: tl.constexpr, KIND: tl.constexpr,
                   HW_FP8: tl.constexpr, TREE: tl.constexpr, COUNTS: tl.constexpr, OFFSETS: tl.constexpr,
                   DC: tl.constexpr, FUSED: tl.constexpr, LSE: tl.constexpr, FRESH: tl.constexpr,
                   DVP: tl.constexpr, SINKS: tl.constexpr, DERIVE: tl.constexpr = False, DW: tl.constexpr = False,
                   ROT: tl.constexpr = 0, BIAS: tl.constexpr = False):
    """Program (column tile, partition b, row x KV head): the tile's query rows (its columns x the KV head's query
    heads) over pieces b, b + n_parts, ... of the row's keys, up to its last column's position; writes each row's
    unnormalized output, running maximum and sum into the partials. FUSED (grid (tiles, DV / DVP, rows x KV heads)):
    the program reads every partition in turn and folds them as the merge does (_fold), writing the output (and the
    log-sum-exps) itself: the same bits, no partials; program b holds value columns b * DVP .. b * DVP + DVP - 1 (its
    scores computed by each such program, the same in each). FRESH: per row, the positions from ffirst on from the
    fresh rows (fshift, ffirst: int64 per row, stride_fr apart, 0 for one for every row). SINKS (fused): each query
    head's sink logit (sink_ptr, FP32 [HQ]) folded into its rows' final states, as the merge folds it. DERIVE: the
    keys derived from the value rows (_partition)."""
    mt = tl.program_id(0)
    b = tl.program_id(1)
    rk = tl.program_id(2)
    r = rk // HKV
    kvh = rk % HKV
    if COUNTS:
        count = tl.minimum(tl.load(count_ptr + r), COLS)
    else:
        count = count_all
    c0 = mt * CPT
    first = tl.load(first_ptr + r).to(tl.int64)
    n_keys = first + tl.minimum(count, c0 + CPT)
    n_pieces = tl.cdiv(n_keys, PIECE).to(tl.int32)
    if FUSED:
        part0 = 0
        vofs = b * DVP
    else:
        part0 = b
        vofs = 0
    if (c0 < count) & (part0 < n_pieces):
        start = tl.load(start_ptr + r).to(tl.int64)
        trow = tl.load(trow_ptr + r).to(tl.int64)
        j = tl.arange(0, BLOCK_M)
        c = (c0 + j // G).to(tl.int64)
        g = j % G
        live = (j < CPT * G) & (c < count)
        qrow = q_ptr + (start + c) * stride_qt + (kvh * G + g) * stride_qh
        brow = bias_ptr + ((start + c) * HQ + kvh * G + g) * extent   # BIAS: each row's [extent] scores
        lim = first + c
        anc = c
        if TREE:
            anc = _ancestors(par_ptr, start, c, live, COLS)
        fshift = first
        ffirst = first
        if FRESH:
            fshift = tl.load(fshift_ptr + r * stride_fr)
            ffirst = tl.load(ffirst_ptr + r * stride_fr)
        ones = tl.full([PIECE, 16], 1.0, q_ptr.dtype.element_ty)
        if FUSED:
            m_run = tl.full([BLOCK_M], float("-inf"), tl.float32)
            l_run = tl.zeros([BLOCK_M], tl.float32)
            out0 = tl.zeros([BLOCK_M, DC], tl.float32)
            out1 = tl.zeros([BLOCK_M, DC], tl.float32)
            out2 = tl.zeros([BLOCK_M, DC], tl.float32)
            out3 = tl.zeros([BLOCK_M, DC], tl.float32)
            # A column folds the partitions the merge folds for it: those that hold its positions.
            held = tl.minimum(n_parts, tl.cdiv(lim + 1, PIECE))
            for part in range(0, tl.minimum(n_parts, n_pieces)):
                m_i, l_i, acc0, acc1, acc2, acc3 = _partition(
                    part, n_pieces, n_parts, n_keys, qrow, live, lim, anc, first, count, k_ptr, v_ptr, ks_ptr, vs_ptr,
                    tab_ptr, trow, tab_stride, tab_width, kvh, sm_scale, k_mult, v_mult, fk_ptr, fv_ptr, stride_fk,
                    stride_fv, fshift, ffirst, ones, vofs, win, first + c0 - win + 1, brow, extent, BLOCK_M, PIECE,
                    PAGE, HKV, D, DV, DVP, DC, KIND, HW_FP8, TREE, FRESH, DERIVE, DW, ROT, BIAS)
                # One partition's state into the running one, in partition order (as the merge folds them).
                m_new, l_new, keep, take = asm.fold(m_run, l_run, m_i, l_i, False)
                use = part < held
                m_run = tl.where(use, m_new, m_run)
                l_run = tl.where(use, l_new, l_run)
                out0 = tl.where(use[:, None], tl.fma(out0, keep[:, None], acc0 * take[:, None]), out0)
                if DVP // DC > 1:
                    out1 = tl.where(use[:, None], tl.fma(out1, keep[:, None], acc1 * take[:, None]), out1)
                if DVP // DC > 2:
                    out2 = tl.where(use[:, None], tl.fma(out2, keep[:, None], acc2 * take[:, None]), out2)
                if DVP // DC > 3:
                    out3 = tl.where(use[:, None], tl.fma(out3, keep[:, None], acc3 * take[:, None]), out3)
            if SINKS:
                sk = tl.load(sink_ptr + kvh * G + g, mask=live, other=float("-inf"))
                m_run, l_run, keep = asm.sink(m_run, l_run, sk, False)
                out0 = out0 * keep[:, None]
                if DVP // DC > 1:
                    out1 = out1 * keep[:, None]
                if DVP // DC > 2:
                    out2 = out2 * keep[:, None]
                if DVP // DC > 3:
                    out3 = out3 * keep[:, None]
            dc = tl.arange(0, DC)
            row = out_ptr + (start + c)[:, None] * stride_ot + (kvh * G + g)[:, None] * stride_oh + vofs
            ok = l_run != 0   # 0 for a row with no position; a NaN sum (a NaN query) stays NaN
            dtype = out_ptr.dtype.element_ty
            tl.store(row + dc[None, :], tl.where(ok[:, None], out0 / l_run[:, None], 0.0).to(dtype), mask=live[:, None])
            if DVP // DC > 1:
                tl.store(row + (DC + dc)[None, :], tl.where(ok[:, None], out1 / l_run[:, None], 0.0).to(dtype),
                         mask=live[:, None])
            if DVP // DC > 2:
                tl.store(row + (2 * DC + dc)[None, :], tl.where(ok[:, None], out2 / l_run[:, None], 0.0).to(dtype),
                         mask=live[:, None])
            if DVP // DC > 3:
                tl.store(row + (3 * DC + dc)[None, :], tl.where(ok[:, None], out3 / l_run[:, None], 0.0).to(dtype),
                         mask=live[:, None])
            if LSE:
                tl.store(lse_ptr + (start + c) * HQ + kvh * G + g, asm.lse(m_run, l_run, False), mask=live & (b == 0))
        else:
            m_i, l_i, acc0, acc1, acc2, acc3 = _partition(
                b, n_pieces, n_parts, n_keys, qrow, live, lim, anc, first, count, k_ptr, v_ptr, ks_ptr, vs_ptr,
                tab_ptr, trow, tab_stride, tab_width, kvh, sm_scale, k_mult, v_mult, fk_ptr, fv_ptr, stride_fk,
                stride_fv, fshift, ffirst, ones, vofs, win, first + c0 - win + 1, brow, extent, BLOCK_M, PIECE, PAGE,
                HKV, D, DV, DVP, DC, KIND, HW_FP8, TREE, FRESH, DERIVE, DW, ROT, BIAS)
            idx = ((_partial_row(off_ptr, r, COLS, OFFSETS) + c) * HQ + kvh * G + g) * n_parts + b
            _store_partials(po_ptr, idx, live, acc0, acc1, acc2, acc3, DV, DC)
            tl.store(pm_ptr + idx, m_i, mask=live)
            tl.store(pl_ptr + idx, l_i, mask=live)


@triton.jit(do_not_specialize=[])
def _sparse_kernel(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr, trow_ptr, start_ptr, count_ptr, first_ptr, par_ptr,
                   off_ptr, blk_ptr, blk_stride, n_blocks, block_size, po_ptr, pm_ptr, pl_ptr, stride_qt, stride_qh,
                   tab_stride, tab_width, n_parts, sm_scale, k_mult, v_mult, count_all, COLS: tl.constexpr,
                   HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
                   BLOCK_M: tl.constexpr, PIECE: tl.constexpr, PAGE: tl.constexpr, KIND: tl.constexpr,
                   HW_FP8: tl.constexpr, TREE: tl.constexpr, COUNTS: tl.constexpr, OFFSETS: tl.constexpr,
                   DC: tl.constexpr, PDL: tl.constexpr = 0, REGS: tl.constexpr = 0, LIST: tl.constexpr = 1024):
    """Program (partition b, KV head, row x column): one token's query heads of the KV head over the positions of its
    listed KV blocks (blocks[token][0 .. n_blocks - 1], -1 for none), read as one run of n_blocks * block_size
    positions in list order, its tiles b, b + n_parts, ...; positions past the token's own (or outside its tree) are
    not seen. The tiles past the list's last listed block (entries -1 to its end: a sparse indexer's list of a short
    sequence, ascending then -1) are not walked: they see nothing, so a tile of them left the partials as they were
    (p 0, alpha 1), and a decode row of 60 positions walked a 513-entry list's 65 tiles. Writes partials for every b
    below the list's tile count, empty ones included."""
    _dependent(PDL)
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    rc = tl.program_id(2)
    r = rc // COLS
    c = (rc % COLS).to(tl.int64)
    if COUNTS:
        count = tl.minimum(tl.load(count_ptr + r), COLS)
    else:
        count = count_all
    n_tiles = tl.cdiv(n_blocks * block_size, PIECE)
    if (c < count) & (b < n_tiles):
        start = tl.load(start_ptr + r).to(tl.int64)
        first = tl.load(first_ptr + r).to(tl.int64)
        trow = tl.load(trow_ptr + r).to(tl.int64)
        tok = start + c
        g = tl.arange(0, BLOCK_M)
        live = g < G
        qrow = q_ptr + tok * stride_qt + (kvh * G + g) * stride_qh
        if TREE:
            # Every row is the same column: its mask (identical on every row) taken as a scalar.
            anc = tl.max(_ancestors(par_ptr, start, tl.zeros([BLOCK_M], tl.int64) + c, g >= 0, COLS), axis=0)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc0 = tl.zeros([BLOCK_M, DC], tl.float32)
        acc1 = tl.zeros([BLOCK_M, DC], tl.float32)
        acc2 = tl.zeros([BLOCK_M, DC], tl.float32)
        acc3 = tl.zeros([BLOCK_M, DC], tl.float32)
        ones = tl.full([PIECE, 16], 1.0, q_ptr.dtype.element_ty)
        listed = 0   # entries up to the list's last listed block
        for j in range(0, n_blocks, LIST):
            at = j + tl.arange(0, LIST)
            entry = tl.load(blk_ptr + tok * blk_stride + at, mask=at < n_blocks, other=-1)
            listed = tl.maximum(listed, tl.max(tl.where(entry >= 0, at + 1, 0)))
        for i in range(b, tl.cdiv(listed * block_size, PIECE), n_parts):
            u = i * PIECE + tl.arange(0, PIECE)
            e = u // block_size
            blk = tl.load(blk_ptr + tok * blk_stride + e, mask=e < n_blocks, other=-1).to(tl.int64)
            n = blk * block_size + u % block_size
            if TREE:
                w = n - first
                inw = (w >= 0) & (w < count)
                seen = (n < first) | (inw & (((anc >> tl.where(inw, w, 0)) & 1) != 0))
            else:
                seen = n <= first + c
            nm = (blk >= 0) & (n < first + count) & seen
            pg = tl.load(tab_ptr + trow * tab_stride + tl.minimum(n // PAGE, tab_width - 1), mask=nm, other=0)
            slot = pg.to(tl.int64) * PAGE + n % PAGE
            s = _piece_scores(qrow, live, _row(k_ptr, slot, HKV, kvh, D, KIND), nm, BLOCK_M, PIECE, D, DC, KIND,
                              HW_FP8)
            if KIND >= 2:
                ksc = tl.load(ks_ptr + slot * HKV + kvh, mask=nm, other=0.0)
                s = s * (ksc * sm_scale)[None, :]
            else:
                s = s * (k_mult * sm_scale)
            s = tl.where(nm[None, :], s, float("-inf"))
            p, alpha, m_new = asm.step(s, m_i, False)
            if KIND >= 2:
                vsc = tl.load(vs_ptr + slot * HKV + kvh, mask=nm, other=0.0)
                pv = (p * vsc[None, :]).to(ones.dtype)
            else:
                pv = (p * v_mult).to(ones.dtype)
            acc0, acc1, acc2, acc3 = _piece_values(acc0, acc1, acc2, acc3, alpha, pv,
                                                   _row(v_ptr, slot, HKV, kvh, DV, KIND), nm, 0, DV, DV, DC, KIND,
                                                   HW_FP8, REGS)
            l_i = l_i * alpha + asm.row_sum(p, ones, True)
            m_i = m_new
        idx = ((_partial_row(off_ptr, r, COLS, OFFSETS) + c) * HQ + kvh * G + g) * n_parts + b
        _store_partials(po_ptr, idx, live, acc0, acc1, acc2, acc3, DV, DC)
        tl.store(pm_ptr + idx, m_i, mask=live)
        tl.store(pl_ptr + idx, l_i, mask=live)


@triton.jit(do_not_specialize=[])
def _merge_kernel(po_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr, start_ptr, count_ptr, first_ptr, off_ptr, sink_ptr, n_parts,
                  n_fixed, stride_ot, stride_oh, count_all, gate_ptr, stride_gt, stride_gh, COLS: tl.constexpr,
                  HQ: tl.constexpr, DV: tl.constexpr, PIECE: tl.constexpr, COUNTS: tl.constexpr,
                  OFFSETS: tl.constexpr, LSE: tl.constexpr, BLOCK_P: tl.constexpr, CHUNK_P: tl.constexpr,
                  SINKS: tl.constexpr, GATE: tl.constexpr = False, PDL: tl.constexpr = 0):
    """Program (column, query head, row): the partials of the partitions that hold the column's keys folded in
    partition order (asm.fold: a running maximum, the sum and output rescaled to it), into the output row (and its
    log-sum-exp). The loop takes CHUNK_P partitions a turn (their loads issued together), each folded in order, so a
    column's bits are the fused window kernel's too. SINKS: the head's sink logit folded in last. GATE: the output
    row, rounded to its dtype, times sigmoid of the token's gate row (gate_ptr, strides stride_gt and stride_gh, unit
    stride in the row) as _gate_kernel does it. PDL: _dependent."""
    _dependent(PDL)
    c = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.program_id(2)
    if COUNTS:
        count = tl.minimum(tl.load(count_ptr + r), COLS)
    else:
        count = count_all
    if c < count:
        start = tl.load(start_ptr + r).to(tl.int64)
        if n_fixed > 0:
            nb = tl.minimum(n_parts, n_fixed)
        else:
            first = tl.load(first_ptr + r).to(tl.int64)
            nb = tl.minimum(n_parts, tl.cdiv(first + c + 1, PIECE)).to(tl.int32)
        base = ((_partial_row(off_ptr, r, COLS, OFFSETS) + c) * HQ + h) * n_parts
        dv = tl.arange(0, DV)
        m_run = tl.max(tl.full([CHUNK_P], float("-inf"), tl.float32), axis=0)
        l_run = tl.sum(tl.zeros([CHUNK_P], tl.float32), axis=0)
        acc = tl.zeros([DV], tl.float32)
        for b0 in range(0, nb, CHUNK_P):
            for k in tl.static_range(CHUNK_P):
                use = b0 + k < nb
                at = base + b0 + k
                m = tl.load(pm_ptr + at, mask=use, other=float("-inf"))
                l = tl.load(pl_ptr + at, mask=use, other=0.0)
                o = tl.load(po_ptr + at * DV + dv, mask=(dv < DV) & use, other=0.0)
                m_new, l_new, keep, take = asm.fold(m_run, l_run, m, l, False)
                m_run = tl.where(use, m_new, m_run)
                l_run = tl.where(use, l_new, l_run)
                acc = tl.where(use, tl.fma(acc, keep, o * take), acc)
        if SINKS:
            m_run, l_run, keep = asm.sink(m_run, l_run, tl.load(sink_ptr + h), False)
            acc = acc * keep
        ok = l_run != 0   # 0 for a row with no position; a NaN sum (a NaN query) stays NaN
        o = tl.where(ok, acc / l_run, 0.0)
        if GATE:
            g = tl.load(gate_ptr + (start + c) * stride_gt + h * stride_gh + dv).to(tl.float32)
            o = epilogue.act_mul(g, o.to(out_ptr.dtype.element_ty).to(tl.float32), 3)   # 3: sigmoid
        tl.store(out_ptr + (start + c) * stride_ot + h * stride_oh + dv, o.to(out_ptr.dtype.element_ty))
        if LSE:
            tl.store(lse_ptr + (start + c) * HQ + h, asm.lse(m_run, l_run, False))


@triton.jit(do_not_specialize=[])   # its strides: the model's widths
def _gate_kernel(out_ptr, gate_ptr, stride_ot, stride_oh, stride_gt, stride_gh, HQ: tl.constexpr, DV: tl.constexpr,
                 PDL: tl.constexpr = 0):
    """Program (token, query head): the output row times sigmoid of its gate row, in place, in FP32 (the kernel core's
    act_mul with the sigmoid, fused-norms' sigmoid_mul's arithmetic) and rounded to the output's dtype: attend's gate
    where the launch writing the output has no merge to take it. PDL: _dependent."""
    _dependent(PDL)
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    dv = tl.arange(0, DV)
    at = out_ptr + t * stride_ot + h * stride_oh + dv
    g = tl.load(gate_ptr + t * stride_gt + h * stride_gh + dv).to(tl.float32)
    tl.store(at, epilogue.act_mul(g, tl.load(at).to(tl.float32), 3).to(out_ptr.dtype.element_ty))


# -- prompt chunks ----------------------------------------------------------------------------------------------------
# A chunk's length, position, first fresh position and window are values, never constants of the kernel: a chunk of
# one token, or one at position 1, launches the kernel every other chunk does.
@triton.jit(do_not_specialize=["win", "T", "pos0", "first0"])
def _prefill_kernel(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr, out_ptr, lse_ptr, pos_ptr, fk_ptr, fv_ptr, first_ptr,
                    sink_ptr, win, T, pos0, first0, sm_scale, k_mult, v_mult, stride_qt, stride_qh, stride_ot, stride_oh, stride_fk,
                    stride_fv,
                    HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr, PAGE: tl.constexpr, KIND: tl.constexpr, HW_FP8: tl.constexpr,
                    INT8_QK: tl.constexpr, LSE: tl.constexpr, POS_T: tl.constexpr, FRESH: tl.constexpr,
                    FIRST_T: tl.constexpr, SINKS: tl.constexpr, DERIVE: tl.constexpr = False,
                    DW: tl.constexpr = False, ROT: tl.constexpr = 0, map_ptr=None, meta_ptr=None, tab_stride=0,
                    RAGGED: tl.constexpr = False):
    """Program (query block, query head): a chunk of one sequence's queries at positions pos0.. over its positions
    [0, own], causal: through its page table, or with FRESH the positions before `first` through it and the chunk's
    own from `first` on from its fresh keys and values (fk_ptr, fv_ptr: [T][HKV][D] in the queries' dtype, as the
    projections gave them; first: first0, or with FIRST_T read from first_ptr on the device, at least pos0); with POS_T
    pos0 is read from pos_ptr on the device. SINKS: the head's sink logit folded into every row's final state. win > 0:
    each query sees the win positions up to its own, the blocks below the tile's window skipped. DERIVE: the keys
    derived from the value rows (pages or fresh) at their positions (_derived_keys; tables in ks_ptr, eps in k_mult).
    RAGGED: several sequences' chunks in one launch, program 0's index a block of one of them (map_ptr [blocks][2]
    int32: the row, its block; meta_ptr [rows][4] int64: first token, tokens, first position, first fresh position;
    row r's table at tab_ptr + r tab_stride): each block the program the row's own launch gives it, the same bits."""
    mb = tl.program_id(0)
    head = tl.program_id(1)
    if RAGGED:
        r = tl.load(map_ptr + 2 * mb)
        mb = tl.load(map_ptr + 2 * mb + 1)
        start = tl.load(meta_ptr + 4 * r)
        T = tl.load(meta_ptr + 4 * r + 1).to(tl.int32)
        pos0 = tl.load(meta_ptr + 4 * r + 2).to(tl.int32)
        first0 = tl.load(meta_ptr + 4 * r + 3).to(tl.int32)
        tab_ptr += r.to(tl.int64) * tab_stride
        q_ptr += start * stride_qt
        out_ptr += start * stride_ot
        lse_ptr += start * HQ
        fk_ptr += start * stride_fk
        fv_ptr += start * stride_fv
    else:
        if POS_T:
            pos0 = tl.load(pos_ptr).to(tl.int32)
        if FIRST_T:
            first0 = tl.load(first_ptr).to(tl.int32)
    kvh = head // G
    rows = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < T
    d = tl.arange(0, D)
    q = tl.load(q_ptr + rows[:, None] * stride_qt + head * stride_qh + d[None, :], mask=rmask[:, None], other=0.0)
    if INT8_QK:
        # Each query row to INT8 at its own scale (amax / 127, rounded half away from zero), in registers.
        qf = q.to(tl.float32)
        qs = tl.maximum(tl.max(tl.abs(qf), axis=1) / 127.0, 1e-30)
        qf = qf / qs[:, None]
        qi = tl.where(qf >= 0, qf + 0.5, qf - 0.5).to(tl.int8)
        qs = qs * sm_scale
    qpos = pos0 + rows
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    end = tl.minimum(pos0 + (mb + 1) * BLOCK_M, pos0 + T)
    paged = tl.minimum(tl.maximum(first0, pos0), end) if FRESH else end      # the positions read from the pages
    lo = 0
    if win > 0:   # the tile's lowest position seen, rounded down to a block
        lo = tl.maximum(pos0 + mb * BLOCK_M - win + 1, 0) // BLOCK_N * BLOCK_N
    for n0 in range(lo, paged, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nm = n < paged
        pg = tl.load(tab_ptr + n // PAGE, mask=nm, other=0)
        slot = pg.to(tl.int64) * PAGE + n % PAGE
        if DERIVE:
            if KIND >= 2:
                rsc = tl.load(vs_ptr + slot * HKV + kvh, mask=nm, other=0.0)
            else:
                rsc = tl.zeros([BLOCK_N], tl.float32) + (v_mult if KIND == 1 else 1.0)
            vrow = _row(v_ptr, slot, HKV, kvh, D, KIND)
            never = n < 0
            inv = _derive_inv(vrow, vrow, nm, never, rsc, k_mult, D, D, KIND, HW_FP8)
            kd = _derived_keys(vrow, vrow, nm, never, rsc, inv, n, d, ks_ptr, DW, ROT, D, KIND, HW_FP8)
            s = _split_dot(q, kd, tl.zeros([BLOCK_M, BLOCK_N], tl.float32)) * sm_scale
        elif INT8_QK:
            kc = tl.load(k_ptr + (slot * HKV + kvh)[:, None] * D + d[None, :], mask=nm[:, None], other=0)
            ksc = tl.load(ks_ptr + slot * HKV + kvh, mask=nm, other=0.0)
            s = tl.dot(qi, tl.trans(kc)).to(tl.float32) * qs[:, None] * ksc[None, :]
        elif KIND >= 2:
            kc = _page_tile(_row(k_ptr, slot, HKV, kvh, D, KIND), d, nm, D, KIND, HW_FP8, q.dtype)
            ksc = tl.load(ks_ptr + slot * HKV + kvh, mask=nm, other=0.0)
            s = tl.dot(q, tl.trans(kc)) * (ksc * sm_scale)[None, :]
        else:
            kc = _page_tile(_row(k_ptr, slot, HKV, kvh, D, KIND), d, nm, D, KIND, HW_FP8, q.dtype)
            s = tl.dot(q, tl.trans(kc)) * (k_mult * sm_scale)
        vis = (n[None, :] <= qpos[:, None]) & nm[None, :]
        if win > 0:
            vis = vis & (n[None, :] > (qpos - win)[:, None])
        s = tl.where(vis, s, float("-inf"))
        p, alpha, m_new = asm.step(s, m_i, False)
        l_i = l_i * alpha + asm.row_sum(p, p, False)
        vc = _page_tile(_row(v_ptr, slot, HKV, kvh, D, KIND), d, nm, D, KIND, HW_FP8, q.dtype)
        if KIND >= 2:
            vsc = tl.load(vs_ptr + slot * HKV + kvh, mask=nm, other=0.0)
            pv = (p * vsc[None, :]).to(q.dtype)
        else:
            pv = (p * v_mult).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(pv, vc)
        m_i = m_new
    if FRESH:
        # The chunk's own positions from `first` on from its fresh 16-bit keys and values, no page scales.
        for n0 in range(tl.maximum(paged, lo), end, BLOCK_N):
            n = n0 + tl.arange(0, BLOCK_N)
            nm = n < end
            t = (n - pos0).to(tl.int64)
            if DERIVE:
                frow = fv_ptr + t * stride_fv + kvh * D
                never = n < 0
                one = tl.full([BLOCK_N], 1.0, tl.float32)
                # Fresh rows are 16-bit (KIND 0), whatever the pages hold.
                inv = _derive_inv(frow, frow, never, nm, one, k_mult, D, D, 0, HW_FP8)
                kd = _derived_keys(frow, frow, never, nm, one, inv, n, d, ks_ptr, DW, ROT, D, 0, HW_FP8)
                s = _split_dot(q, kd, tl.zeros([BLOCK_M, BLOCK_N], tl.float32)) * sm_scale
            else:
                kc = tl.load(fk_ptr + t[:, None] * stride_fk + kvh * D + d[None, :], mask=nm[:, None], other=0.0)
                s = tl.dot(q, tl.trans(kc.to(q.dtype))) * sm_scale
            vis = (n[None, :] <= qpos[:, None]) & nm[None, :]
            if win > 0:
                vis = vis & (n[None, :] > (qpos - win)[:, None])
            s = tl.where(vis, s, float("-inf"))
            p, alpha, m_new = asm.step(s, m_i, False)
            l_i = l_i * alpha + asm.row_sum(p, p, False)
            vc = tl.load(fv_ptr + t[:, None] * stride_fv + kvh * D + d[None, :], mask=nm[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), vc.to(q.dtype))
            m_i = m_new
    if SINKS:
        m_i, l_i, keep = asm.sink(m_i, l_i, tl.load(sink_ptr + head), False)
        acc = acc * keep[:, None]
    o = acc / l_i[:, None]
    tl.store(out_ptr + rows[:, None] * stride_ot + head * stride_oh + d[None, :], o.to(out_ptr.dtype.element_ty),
             mask=rmask[:, None])
    if LSE:
        tl.store(lse_ptr + rows * HQ + head, m_i + tl.log(l_i), mask=rmask)
