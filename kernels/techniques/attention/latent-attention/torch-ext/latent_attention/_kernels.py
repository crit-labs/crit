"""Triton kernels of latent attention over a paged cache of compressed rows (one row a position: the latent, rank R,
then the rotary key, width P), every query head of a token over the same rows, the latent its value too.

The window kernel reads a tile of query rows (a row's columns times its heads, BLOCK_M of them) over pieces b,
b + n_parts, ... of PIECE positions each, up to the tile's last column; each piece's latents are loaded once and
serve the scores and the values. Its state (running maximum, sum, unnormalized latent output) goes into the partials,
which the merge folds in partition order (the kernel core's attention_softmax). The row sums run on the tensor cores
(a dot with ones): a fixed order whatever the tile, so a token's bits depend only on its own query and positions, the
piece and the partition count, not on the rows or columns beside it. The fused kernel takes the partitions of a tile
one after another in one program and folds them as the merge does: the same bits with no partials.

The listed kernels read a token's listed blocks of positions alone (a sparse indexer's picks), a tile one token's
heads; SLIDE reads the last `win` positions of each token. Every kernel's step over a piece of rows is _piece."""
import triton
import triton.language as tl

from crit_kcore import attention_softmax as asm
from crit_kcore import formats


@triton.jit
def _piece(c_ptr, cs_ptr, slot, nm, seen, ql, qr, sm_scale, m_i, l_i, acc, vs, ones, R: tl.constexpr, P: tl.constexpr,
           DVP: tl.constexpr, VSPLIT: tl.constexpr, FP8: tl.constexpr, HW_FP8: tl.constexpr, SCALES: tl.constexpr):
    """One piece of cached rows into a tile's online softmax: the rows at slot [PIECE] (nm: those that exist), the
    pairs `seen` [rows, PIECE] (or [1, PIECE], every row the same), against queries ql, qr -> (maximum, sum, the
    unnormalized output's DVP latent columns from vs * DVP). The rows' latents are loaded once for the scores and the
    values (VSPLIT 1), else a value part's columns again."""
    row = c_ptr + slot * (R + P)
    kl = tl.load(row[:, None] + tl.arange(0, R)[None, :], mask=nm[:, None], other=0)
    kr = tl.load(row[:, None] + R + tl.arange(0, P)[None, :], mask=nm[:, None], other=0)
    if FP8:
        kl = formats.e4m3_to(kl, ql.dtype, HW_FP8)
        kr = formats.e4m3_to(kr, ql.dtype, HW_FP8)
        sl = tl.load(cs_ptr + slot * SCALES, mask=nm, other=0.0)
        sr = tl.load(cs_ptr + slot * SCALES + (SCALES - 1), mask=nm, other=0.0)
        s = (tl.dot(ql, tl.trans(kl)) * sl[None, :] + tl.dot(qr, tl.trans(kr)) * sr[None, :]) * sm_scale
    else:
        s = tl.dot(qr, tl.trans(kr), tl.dot(ql, tl.trans(kl))) * sm_scale
    s = tl.where(nm[None, :] & seen, s, float("-inf"))
    p, alpha, m_new = asm.step(s, m_i, False)
    if VSPLIT == 1:
        kv = kl
    else:
        kv = tl.load(row[:, None] + (vs * DVP + tl.arange(0, DVP))[None, :], mask=nm[:, None], other=0)
        if FP8:
            kv = formats.e4m3_to(kv, ql.dtype, HW_FP8)
    if FP8:
        pv = (p * sl[None, :]).to(ql.dtype)
    else:
        pv = p.to(ql.dtype)
    acc = acc * alpha[:, None] + tl.dot(pv, kv)
    l_i = l_i * alpha + asm.row_sum(p, ones, True)
    return m_new, l_i, acc


@triton.jit
def _first_piece(lowest, b, n_parts, PIECE: tl.constexpr):
    """The first piece of partition b (pieces b, b + n_parts, ...) at or past the piece that holds position `lowest`
    (0 at least): a sliding window's rows skip the pieces below, and piece i stays partition i mod n_parts's."""
    low = (tl.maximum(lowest, 0) // PIECE).to(tl.int32)
    return low + (b - low % n_parts + n_parts) % n_parts


@triton.jit(do_not_specialize=[])
def _window_kernel(q_ptr, c_ptr, cs_ptr, tab_ptr, trow_ptr, start_ptr, count_ptr, first_ptr, po_ptr, pm_ptr, pl_ptr,
                   stride_qt, stride_qh, tab_stride, tab_width, n_parts, sm_scale, count_all, win,
                   H: tl.constexpr, R: tl.constexpr, P: tl.constexpr, COLS: tl.constexpr, BLOCK_M: tl.constexpr,
                   PIECE: tl.constexpr, PAGE: tl.constexpr, COUNTS: tl.constexpr, VSPLIT: tl.constexpr,
                   FP8: tl.constexpr, HW_FP8: tl.constexpr, SCALES: tl.constexpr, SLIDE: tl.constexpr):
    """Program (query tile, partition b, row): tile rows j -> column j // H, head j % H; the partition's pieces over
    the row's positions up to each column's own, the state into partial row (r * COLS + column, head, b). VSPLIT
    programs share a tile, each computing its scores and R / VSPLIT of the latent output columns (the same bits). FP8:
    the cache holds E4M3 codes (as bytes) with SCALES FP32 scales a position (cs_ptr: 2, the latent's and the rotary
    key's; 1, one for the whole row, a KV pool's fp8:row pages),
    converted exactly to the queries' dtype for the dots; each part's dot takes its scale per position, the values
    the latent's (folded into the probabilities, as paged-kv-attention's fp8:row pages). SLIDE: a column sees the win
    positions up to its own; the pieces below the tile's first column's window are not read."""
    mt = tl.program_id(0) // VSPLIT
    vs = tl.program_id(0) % VSPLIT
    DVP: tl.constexpr = R // VSPLIT
    b = tl.program_id(1)
    r = tl.program_id(2)
    if COUNTS:
        count = tl.minimum(tl.load(count_ptr + r), COLS)
    else:
        count = count_all
    j0 = mt * BLOCK_M
    first = tl.load(first_ptr + r).to(tl.int64)
    c_hi = tl.minimum((j0 + BLOCK_M - 1) // H, count - 1)
    n_keys = first + c_hi + 1
    n_pieces = tl.cdiv(n_keys, PIECE).to(tl.int32)
    if (j0 // H < count) & (b < n_pieces):
        start = tl.load(start_ptr + r).to(tl.int64)
        trow = tl.load(trow_ptr + r).to(tl.int64)
        j = j0 + tl.arange(0, BLOCK_M)
        c = (j // H).to(tl.int64)
        h = j % H
        live = c < count
        rr = tl.arange(0, R)
        pp = tl.arange(0, P)
        qrow = q_ptr + (start + c) * stride_qt + h * stride_qh
        ql = tl.load(qrow[:, None] + rr[None, :], mask=live[:, None], other=0.0)
        qr = tl.load(qrow[:, None] + R + pp[None, :], mask=live[:, None], other=0.0)
        lim = first + c
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, DVP], tl.float32)
        vv = vs * DVP + tl.arange(0, DVP)
        ones = tl.full([PIECE, 16], 1.0, q_ptr.dtype.element_ty)
        i0 = b
        if SLIDE:
            i0 = _first_piece(first + j0 // H + 1 - win, b, n_parts, PIECE)
        for i in range(i0, n_pieces, n_parts):
            n = i * PIECE + tl.arange(0, PIECE)
            nm = n < n_keys
            pg = tl.load(tab_ptr + trow * tab_stride + tl.minimum(n // PAGE, tab_width - 1), mask=nm, other=0)
            slot = pg.to(tl.int64) * PAGE + n % PAGE
            seen = n[None, :] <= lim[:, None]
            if SLIDE:
                seen = seen & (n[None, :] > (lim - win)[:, None])
            m_i, l_i, acc = _piece(c_ptr, cs_ptr, slot, nm, seen, ql, qr, sm_scale, m_i, l_i,
                                   acc, vs, ones, R, P, DVP, VSPLIT, FP8, HW_FP8, SCALES)
        idx = ((r.to(tl.int64) * COLS + c) * H + h) * n_parts + b
        tl.store(po_ptr + idx[:, None] * R + vv[None, :], acc, mask=live[:, None])
        tl.store(pm_ptr + idx, m_i, mask=live & (vs == 0))
        tl.store(pl_ptr + idx, l_i, mask=live & (vs == 0))


@triton.jit(do_not_specialize=[])
def _fused_kernel(q_ptr, c_ptr, cs_ptr, tab_ptr, trow_ptr, start_ptr, count_ptr, first_ptr, out_ptr, lse_ptr, sink_ptr,
                  stride_qt, stride_qh, tab_stride, tab_width, n_parts, sm_scale, count_all, stride_ot, stride_oh,
                  win, H: tl.constexpr, R: tl.constexpr, P: tl.constexpr, COLS: tl.constexpr, BLOCK_M: tl.constexpr,
                  PIECE: tl.constexpr, PAGE: tl.constexpr, COUNTS: tl.constexpr, VSPLIT: tl.constexpr,
                  FP8: tl.constexpr, HW_FP8: tl.constexpr, SCALES: tl.constexpr, LSE: tl.constexpr,
                  SINKS: tl.constexpr, SLIDE: tl.constexpr):
    """Program (query tile, row): the window kernel's work for every partition of the tile in turn, each partition's
    state folded into the running one as the merge folds the partials (partition order, a column only the partitions
    that hold its positions, the sink last), and the output written: the split launch's bits with no partials. A
    prompt chunk read through it as windows has the bits of its tokens decoded one by one. SLIDE: _window_kernel's."""
    mt = tl.program_id(0) // VSPLIT
    vs = tl.program_id(0) % VSPLIT
    DVP: tl.constexpr = R // VSPLIT
    r = tl.program_id(1)
    if COUNTS:
        count = tl.minimum(tl.load(count_ptr + r), COLS)
    else:
        count = count_all
    j0 = mt * BLOCK_M
    first = tl.load(first_ptr + r).to(tl.int64)
    c_hi = tl.minimum((j0 + BLOCK_M - 1) // H, count - 1)
    n_keys = first + c_hi + 1
    n_pieces = tl.cdiv(n_keys, PIECE).to(tl.int32)
    if j0 // H < count:
        start = tl.load(start_ptr + r).to(tl.int64)
        trow = tl.load(trow_ptr + r).to(tl.int64)
        j = j0 + tl.arange(0, BLOCK_M)
        c = (j // H).to(tl.int64)
        h = j % H
        live = c < count
        rr = tl.arange(0, R)
        pp = tl.arange(0, P)
        qrow = q_ptr + (start + c) * stride_qt + h * stride_qh
        ql = tl.load(qrow[:, None] + rr[None, :], mask=live[:, None], other=0.0)
        qr = tl.load(qrow[:, None] + R + pp[None, :], mask=live[:, None], other=0.0)
        lim = first + c
        nb = tl.minimum(n_parts, tl.cdiv(first + c + 1, PIECE)).to(tl.int32)   # the partitions a column's merge folds
        vv = vs * DVP + tl.arange(0, DVP)
        ones = tl.full([PIECE, 16], 1.0, q_ptr.dtype.element_ty)
        m_run = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_run = tl.zeros([BLOCK_M], tl.float32)
        out = tl.zeros([BLOCK_M, DVP], tl.float32)
        for b in range(0, tl.minimum(n_parts, n_pieces)):
            m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
            l_i = tl.zeros([BLOCK_M], tl.float32)
            acc = tl.zeros([BLOCK_M, DVP], tl.float32)
            i0 = b
            if SLIDE:
                i0 = _first_piece(first + j0 // H + 1 - win, b, n_parts, PIECE)
            for i in range(i0, n_pieces, n_parts):
                n = i * PIECE + tl.arange(0, PIECE)
                nm = n < n_keys
                pg = tl.load(tab_ptr + trow * tab_stride + tl.minimum(n // PAGE, tab_width - 1), mask=nm, other=0)
                slot = pg.to(tl.int64) * PAGE + n % PAGE
                seen = n[None, :] <= lim[:, None]
                if SLIDE:
                    seen = seen & (n[None, :] > (lim - win)[:, None])
                m_i, l_i, acc = _piece(c_ptr, cs_ptr, slot, nm, seen, ql, qr, sm_scale, m_i, l_i,
                                       acc, vs, ones, R, P, DVP, VSPLIT, FP8, HW_FP8, SCALES)
            use = live & (b < nb)
            m_new, l_new, keep, take = asm.fold(m_run, l_run, m_i, l_i, False)
            m_run = tl.where(use, m_new, m_run)
            l_run = tl.where(use, l_new, l_run)
            out = tl.where(use[:, None], tl.fma(out, keep[:, None], acc * take[:, None]), out)
        if SINKS:
            m_run, l_run, keep = asm.sink(m_run, l_run, tl.load(sink_ptr + h, mask=live, other=float("-inf")), False)
            out = out * keep[:, None]
        ok = l_run != 0.0   # a row with no position is 0; a NaN sum (a NaN query) stays NaN
        o = tl.where(ok[:, None], out / tl.where(ok, l_run, 1.0)[:, None], 0.0)
        orow = out_ptr + (start + c) * stride_ot + h * stride_oh
        tl.store(orow[:, None] + vv[None, :], o.to(out_ptr.dtype.element_ty), mask=live[:, None])
        if LSE:
            tl.store(lse_ptr + (start + c) * H + h, asm.lse(m_run, l_run, False), mask=live & (vs == 0))


@triton.jit
def _list_end(blk_ptr, n_blocks, LIST: tl.constexpr):
    """The entries of a token's list up to its last listed block (-1: none): nothing past them is read."""
    listed = 0
    for j in range(0, n_blocks, LIST):
        at = j + tl.arange(0, LIST)
        entry = tl.load(blk_ptr + at, mask=at < n_blocks, other=-1)
        listed = tl.maximum(listed, tl.max(tl.where(entry >= 0, at + 1, 0)))
    return listed


@triton.jit
def _listed_piece(i, blk_ptr, tab_ptr, tab_width, n_blocks, block_size, lim, PIECE: tl.constexpr, PAGE: tl.constexpr):
    """Piece i of a token's list, its blocks read as one run of positions in list order -> (each position's slot,
    whether the token sees it: listed, and at or before its own position lim)."""
    u = i * PIECE + tl.arange(0, PIECE)
    e = u // block_size
    blk = tl.load(blk_ptr + e, mask=e < n_blocks, other=-1).to(tl.int64)
    n = blk * block_size + u % block_size
    nm = (blk >= 0) & (n <= lim)
    pg = tl.load(tab_ptr + tl.minimum(n // PAGE, tab_width - 1), mask=nm, other=0)
    return pg.to(tl.int64) * PAGE + n % PAGE, nm


@triton.jit(do_not_specialize=["tab_stride", "tab_width", "blk_stride", "n_blocks", "count_all"])
def _listed_kernel(q_ptr, c_ptr, cs_ptr, tab_ptr, trow_ptr, start_ptr, count_ptr, first_ptr, blk_ptr, po_ptr, pm_ptr,
                   pl_ptr, stride_qt, stride_qh, tab_stride, tab_width, blk_stride, n_blocks, block_size, n_parts,
                   sm_scale, count_all,
                   H: tl.constexpr, R: tl.constexpr, P: tl.constexpr, COLS: tl.constexpr, BLOCK_M: tl.constexpr,
                   PIECE: tl.constexpr, PAGE: tl.constexpr, COUNTS: tl.constexpr, VSPLIT: tl.constexpr,
                   FP8: tl.constexpr, HW_FP8: tl.constexpr, SCALES: tl.constexpr, LIST: tl.constexpr = 1024):
    """Program (head tile, partition b, row x column): one token's query heads over the positions of its listed blocks
    (blk_ptr [token][n_blocks], -1: none), pieces b, b + n_parts, ... of the run its list makes, the state into the
    partials as _window_kernel's. A tile holds one token (each token has a list of its own); its heads alone fill it."""
    mt = tl.program_id(0) // VSPLIT
    vs = tl.program_id(0) % VSPLIT
    DVP: tl.constexpr = R // VSPLIT
    b = tl.program_id(1)
    r = tl.program_id(2) // COLS
    c = (tl.program_id(2) % COLS).to(tl.int64)
    if COUNTS:
        count = tl.minimum(tl.load(count_ptr + r), COLS)
    else:
        count = count_all
    if c < count:
        tok = tl.load(start_ptr + r).to(tl.int64) + c
        lim = tl.load(first_ptr + r).to(tl.int64) + c
        table = tab_ptr + tl.load(trow_ptr + r).to(tl.int64) * tab_stride
        blocks = blk_ptr + tok * blk_stride
        h = mt * BLOCK_M + tl.arange(0, BLOCK_M)
        live = h < H
        qrow = q_ptr + tok * stride_qt + h * stride_qh
        ql = tl.load(qrow[:, None] + tl.arange(0, R)[None, :], mask=live[:, None], other=0.0)
        qr = tl.load(qrow[:, None] + R + tl.arange(0, P)[None, :], mask=live[:, None], other=0.0)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, DVP], tl.float32)
        ones = tl.full([PIECE, 16], 1.0, q_ptr.dtype.element_ty)
        n_pieces = tl.cdiv(_list_end(blocks, n_blocks, LIST) * block_size, PIECE)
        for i in range(b, n_pieces, n_parts):
            slot, nm = _listed_piece(i, blocks, table, tab_width, n_blocks, block_size, lim, PIECE, PAGE)
            m_i, l_i, acc = _piece(c_ptr, cs_ptr, slot, nm, nm[None, :], ql, qr, sm_scale, m_i, l_i, acc, vs, ones,
                                   R, P, DVP, VSPLIT, FP8, HW_FP8, SCALES)
        idx = ((r.to(tl.int64) * COLS + c) * H + h) * n_parts + b
        vv = vs * DVP + tl.arange(0, DVP)
        tl.store(po_ptr + idx[:, None] * R + vv[None, :], acc, mask=live[:, None])
        tl.store(pm_ptr + idx, m_i, mask=live & (vs == 0))
        tl.store(pl_ptr + idx, l_i, mask=live & (vs == 0))


@triton.jit(do_not_specialize=["tab_stride", "tab_width", "blk_stride", "n_blocks", "count_all"])
def _listed_fused_kernel(q_ptr, c_ptr, cs_ptr, tab_ptr, trow_ptr, start_ptr, count_ptr, first_ptr, blk_ptr, out_ptr,
                         lse_ptr, sink_ptr, stride_qt, stride_qh, tab_stride, tab_width, blk_stride, n_blocks,
                         block_size, n_parts, sm_scale, count_all, stride_ot, stride_oh,
                         H: tl.constexpr, R: tl.constexpr, P: tl.constexpr, BLOCK_M: tl.constexpr,
                         PIECE: tl.constexpr, PAGE: tl.constexpr, COUNTS: tl.constexpr, VSPLIT: tl.constexpr,
                         FP8: tl.constexpr, HW_FP8: tl.constexpr, SCALES: tl.constexpr, LSE: tl.constexpr,
                         SINKS: tl.constexpr, LIST: tl.constexpr = 1024):
    """Program (head tile, column, row): _listed_kernel's work for every partition in turn, folded as the merge folds
    the partials, and the output written: the split launch's bits with no partials. With one partition, one online
    softmax over the list in its order (a prompt chunk's rows)."""
    mt = tl.program_id(0) // VSPLIT
    vs = tl.program_id(0) % VSPLIT
    DVP: tl.constexpr = R // VSPLIT
    c = tl.program_id(1).to(tl.int64)
    r = tl.program_id(2)
    if COUNTS:
        count = tl.load(count_ptr + r)
    else:
        count = count_all
    if c < count:
        tok = tl.load(start_ptr + r).to(tl.int64) + c
        lim = tl.load(first_ptr + r).to(tl.int64) + c
        table = tab_ptr + tl.load(trow_ptr + r).to(tl.int64) * tab_stride
        blocks = blk_ptr + tok * blk_stride
        h = mt * BLOCK_M + tl.arange(0, BLOCK_M)
        live = h < H
        qrow = q_ptr + tok * stride_qt + h * stride_qh
        ql = tl.load(qrow[:, None] + tl.arange(0, R)[None, :], mask=live[:, None], other=0.0)
        qr = tl.load(qrow[:, None] + R + tl.arange(0, P)[None, :], mask=live[:, None], other=0.0)
        ones = tl.full([PIECE, 16], 1.0, q_ptr.dtype.element_ty)
        m_run = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_run = tl.zeros([BLOCK_M], tl.float32)
        out = tl.zeros([BLOCK_M, DVP], tl.float32)
        n_pieces = tl.cdiv(_list_end(blocks, n_blocks, LIST) * block_size, PIECE)
        for b in range(0, tl.minimum(n_parts, n_pieces)):   # a partition past the list's end folds as nothing
            m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
            l_i = tl.zeros([BLOCK_M], tl.float32)
            acc = tl.zeros([BLOCK_M, DVP], tl.float32)
            for i in range(b, n_pieces, n_parts):
                slot, nm = _listed_piece(i, blocks, table, tab_width, n_blocks, block_size, lim, PIECE, PAGE)
                m_i, l_i, acc = _piece(c_ptr, cs_ptr, slot, nm, nm[None, :], ql, qr, sm_scale, m_i, l_i, acc, vs,
                                       ones, R, P, DVP, VSPLIT, FP8, HW_FP8, SCALES)
            m_run, l_run, keep, take = asm.fold(m_run, l_run, m_i, l_i, False)
            out = tl.fma(out, keep[:, None], acc * take[:, None])
        if SINKS:
            m_run, l_run, keep = asm.sink(m_run, l_run, tl.load(sink_ptr + h, mask=live, other=float("-inf")), False)
            out = out * keep[:, None]
        ok = l_run != 0.0   # a row with no position is 0; a NaN sum (a NaN query) stays NaN
        o = tl.where(ok[:, None], out / tl.where(ok, l_run, 1.0)[:, None], 0.0)
        orow = out_ptr + tok * stride_ot + h * stride_oh
        vv = vs * DVP + tl.arange(0, DVP)
        tl.store(orow[:, None] + vv[None, :], o.to(out_ptr.dtype.element_ty), mask=live[:, None])
        if LSE:
            tl.store(lse_ptr + tok * H + h, asm.lse(m_run, l_run, False), mask=live & (vs == 0))


@triton.jit(do_not_specialize=["pos0", "T", "tab_stride", "win"])
def _prompt_kernel(q_ptr, c_ptr, cs_ptr, tab_ptr, pos_ptr, out_ptr, lse_ptr, sink_ptr, map_ptr, meta_ptr, T, pos0,
                   stride_qt, stride_qh, stride_ot, stride_oh, tab_stride, sm_scale, win, H: tl.constexpr, R: tl.constexpr,
                   P: tl.constexpr, BLOCK_M: tl.constexpr, PIECE: tl.constexpr, PAGE: tl.constexpr,
                   VSPLIT: tl.constexpr, FP8: tl.constexpr, HW_FP8: tl.constexpr, SCALES: tl.constexpr,
                   POS_T: tl.constexpr, LSE: tl.constexpr, SINKS: tl.constexpr, RAGGED: tl.constexpr,
                   SLIDE: tl.constexpr):
    """Program (query tile, value part): a prompt chunk of one sequence, T tokens at positions pos0 .. (or with POS_T
    pos_ptr[0], read on the device) over its page table, causal; tile rows j -> token j // H, head j % H (the chunk's
    tokens times their heads packed into the tile, each piece of cached rows loaded once for all of them); the pieces
    of PIECE positions in order up to the tile's last token in one online softmax, the head's sink last, the output
    normalized and written (no partitions, no partials). A token's bits do not depend on the chunk's length.
    RAGGED: several sequences' chunks in one launch, program p's tile the map's (map_ptr [p] = sequence, its tile),
    the sequence's first token, tokens and first position from meta_ptr [sequence][3] (int64) and its page table row
    tab_ptr + sequence * tab_stride: each tile is the one prefill() runs for that chunk alone.
    SLIDE: each token sees the win positions up to its own, the pieces below the tile's first token's window not read."""
    mt = tl.program_id(0) // VSPLIT
    vs = tl.program_id(0) % VSPLIT
    DVP: tl.constexpr = R // VSPLIT
    if RAGGED:
        seq = tl.load(map_ptr + 2 * mt)
        mt = tl.load(map_ptr + 2 * mt + 1)
        first = tl.load(meta_ptr + 3 * seq)
        T = tl.load(meta_ptr + 3 * seq + 1).to(tl.int32)
        pos0 = tl.load(meta_ptr + 3 * seq + 2).to(tl.int32)
        q_ptr += first * stride_qt
        out_ptr += first * stride_ot
        lse_ptr += first * H
        tab_ptr += seq.to(tl.int64) * tab_stride
    elif POS_T:
        pos0 = tl.load(pos_ptr).to(tl.int32)
    j = mt * BLOCK_M + tl.arange(0, BLOCK_M)
    t = j // H
    h = j % H
    live = t < T
    t_hi = tl.minimum((mt * BLOCK_M + BLOCK_M - 1) // H, T - 1)
    n_keys = pos0 + t_hi + 1
    rr = tl.arange(0, R)
    pp = tl.arange(0, P)
    vv = vs * DVP + tl.arange(0, DVP)
    qrow = q_ptr + t.to(tl.int64) * stride_qt + h * stride_qh
    ql = tl.load(qrow[:, None] + rr[None, :], mask=live[:, None], other=0.0)
    qr = tl.load(qrow[:, None] + R + pp[None, :], mask=live[:, None], other=0.0)
    lim = pos0 + t
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, DVP], tl.float32)
    ones = tl.full([PIECE, 16], 1.0, q_ptr.dtype.element_ty)
    low = 0
    if SLIDE:   # from the piece that holds the lowest position the tile's first token sees
        low = tl.maximum(pos0 + (mt * BLOCK_M) // H + 1 - win, 0) // PIECE * PIECE
    for n0 in range(low, n_keys, PIECE):
        n = n0 + tl.arange(0, PIECE)
        nm = n < n_keys
        pg = tl.load(tab_ptr + n // PAGE, mask=nm, other=0)
        slot = pg.to(tl.int64) * PAGE + n % PAGE
        seen = n[None, :] <= lim[:, None]
        if SLIDE:
            seen = seen & (n[None, :] > (lim - win)[:, None])
        m_i, l_i, acc = _piece(c_ptr, cs_ptr, slot, nm, seen, ql, qr, sm_scale, m_i, l_i,
                               acc, vs, ones, R, P, DVP, VSPLIT, FP8, HW_FP8, SCALES)
    if SINKS:
        m_i, l_i, keep = asm.sink(m_i, l_i, tl.load(sink_ptr + h, mask=live, other=float("-inf")), False)
        acc = acc * keep[:, None]
    ok = l_i != 0.0   # a token with no position is 0; a NaN sum (a NaN query) stays NaN
    o = tl.where(ok[:, None], acc / tl.where(ok, l_i, 1.0)[:, None], 0.0)
    orow = out_ptr + t.to(tl.int64) * stride_ot + h * stride_oh
    tl.store(orow[:, None] + vv[None, :], o.to(out_ptr.dtype.element_ty), mask=live[:, None])
    if LSE:
        tl.store(lse_ptr + t.to(tl.int64) * H + h, asm.lse(m_i, l_i, False), mask=live & (vs == 0))


@triton.jit(do_not_specialize=[])
def _merge_kernel(po_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr, sink_ptr, start_ptr, count_ptr, first_ptr, n_parts,
                  n_fixed, stride_ot, stride_oh, count_all, H: tl.constexpr, R: tl.constexpr, COLS: tl.constexpr,
                  PIECE: tl.constexpr, COUNTS: tl.constexpr, LSE: tl.constexpr, SINKS: tl.constexpr,
                  CHUNK_P: tl.constexpr):
    """Program (column, head, row): the partials of the partitions holding the column's positions folded in partition
    order, the head's sink (SINKS) last, into the output row in the latent space (and its log-sum-exp)."""
    c = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.program_id(2)
    if COUNTS:
        count = tl.minimum(tl.load(count_ptr + r), COLS)
    else:
        count = count_all
    if c < count:
        start = tl.load(start_ptr + r).to(tl.int64)
        first = tl.load(first_ptr + r).to(tl.int64)
        if n_fixed > 0:   # block lists: the list's pieces, whatever the column's position
            nb = tl.minimum(n_parts, n_fixed)
        else:
            nb = tl.minimum(n_parts, tl.cdiv(first + c + 1, PIECE)).to(tl.int32)
        base = ((r.to(tl.int64) * COLS + c) * H + h) * n_parts
        rr = tl.arange(0, R)
        m_run = tl.max(tl.full([CHUNK_P], float("-inf"), tl.float32), axis=0)
        l_run = tl.sum(tl.zeros([CHUNK_P], tl.float32), axis=0)
        acc = tl.zeros([R], tl.float32)
        for b0 in range(0, nb, CHUNK_P):
            for k in tl.static_range(CHUNK_P):
                use = b0 + k < nb
                at = base + b0 + k
                m = tl.load(pm_ptr + at, mask=use, other=float("-inf"))
                l = tl.load(pl_ptr + at, mask=use, other=0.0)
                o = tl.load(po_ptr + at * R + rr, mask=use, other=0.0)
                m_new, l_new, keep, take = asm.fold(m_run, l_run, m, l, False)
                m_run = tl.where(use, m_new, m_run)
                l_run = tl.where(use, l_new, l_run)
                acc = tl.where(use, tl.fma(acc, keep, o * take), acc)
        if SINKS:
            m_run, l_run, keep = asm.sink(m_run, l_run, tl.load(sink_ptr + h), False)
            acc = acc * keep
        ok = l_run != 0.0   # a row with no position is 0; a NaN sum (a NaN query) stays NaN
        o = tl.where(ok, acc / tl.where(ok, l_run, 1.0), 0.0)
        tl.store(out_ptr + (start + c) * stride_ot + h * stride_oh + rr, o.to(out_ptr.dtype.element_ty))
        if LSE:
            tl.store(lse_ptr + (start + c) * H + h, asm.lse(m_run, l_run, False))
