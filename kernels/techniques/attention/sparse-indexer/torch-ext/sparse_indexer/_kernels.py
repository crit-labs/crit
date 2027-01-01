"""Triton kernels of the sparse indexer: a token's index score over each compressed key, the heads' weighted ReLU sum
of their query-key products, then the top k keys of each token.

score_kernel: program (a block of TM tokens, every STRIPES-th block of BN keys from its own). Its tile rows are the tokens' heads (row j: token
j // H, head j % H), TM x H rows of D values times BN keys of D values on the tensor cores (FP32 sums from 16-bit
operands, or E4M3 keys converted exactly), then ReLU, times the head's factor (its weight times the scale), summed
over the heads in FP32 (an explicit tree: heads 2 i and 2 i + 1, then the pairs' sums) and written; keys at or past
the token's end get -inf. A block whose keys all lie at or past its tokens' ends is not computed: it gets -inf,
or with PAST off leaves them unwritten (select and a round, whose choice reads only below a token's end), so a call
over every key a pool can hold costs what the tokens' own keys cost. A token's score depends on its own query,
weights and keys: never on the tokens beside it, nor on TM, BN or the warps. With SLOTS the keys are read where a pool stores them: key j of the program's tokens is
row slots[group][j] of the store (their group: GROUP tokens share a sequence's slots, and a program's tokens are of
one group), so no gathered copy of a sequence's keys is made; the arithmetic and its bits are the gathered keys'.

topk_kernel: program (one token). The scores' order-preserving 32-bit keys (a NaN below every number, -inf included)
over the token's valid keys; four passes of 8-bit digit histograms find the k-th largest key and how many of its ties
to keep, then one pass writes the chosen keys' positions in ascending order (every key above the threshold, the
threshold's ties from the lowest position), -1 past the token's valid keys.

own_block_kernel: program (one token). Its picks, then the block its position lies in where that block is not complete,
then -1 (own_block); topk_kernel's OWN writes the same list in the select's last program.

block_plan_kernel: program (BT tokens). Each token as the end of the block of positions up to it: the positions
before it in that span, the span's first position, its slot where it does end a block, and the complete blocks it
sees, torch's integer arithmetic (block_plan).

pooled_keys_kernel: program (one token). The store's rows at the token's earlier slots, then its own row, summed in
that order in FP32 from 0, times the scale (pooled_keys: the norms' stream_sum of those rows stacked)."""
import triton
import triton.language as tl

from crit_kcore import radix   # the keys: a NaN as 0, below every number
from crit_kcore.load import gdc_launch_dependents, gdc_wait   # programmatic dependent launch


@triton.jit
def _dependent(PDL: tl.constexpr):
    """A programmatic dependent's start (PDL 1, the launch's launch_pdl): wait for the kernel before it in the stream
    (its writes visible), then let the next kernel start its programs, which wait the same way. Speed only."""
    if PDL != 0:
        gdc_wait()
        gdc_launch_dependents()


# ends, and the ends standing in for key scales and weights a call has not (ks_ptr, w_ptr), are a slice of a request's
# at any offset; slots a row's slice of a step's: one specialization whatever their offsets, so a call after load
# compiles nothing its round or prompt chunk did not (the reads are gathers, no vector load follows their alignment)
@triton.jit(do_not_specialize=["T", "N", "STRIPES", "GROUP", "stride_ot", "stride_sg"],
            do_not_specialize_on_alignment=["end_ptr", "ks_ptr", "w_ptr", "slot_ptr"])
def score_kernel(q_ptr, k_ptr, ks_ptr, w_ptr, end_ptr, out_ptr, slot_ptr, T, N, STRIPES, GROUP, scale, stride_qt, stride_qh,
                 stride_kn, stride_wt, stride_ot, stride_sg, H: tl.constexpr, D: tl.constexpr, TM: tl.constexpr,
                 BN: tl.constexpr, FP8: tl.constexpr, HW_FP8: tl.constexpr, LOG_H: tl.constexpr, SLOTS: tl.constexpr,
                 PAST: tl.constexpr, WEIGHTS: tl.constexpr, PDL: tl.constexpr = 0):
    _dependent(PDL)
    tb = tl.program_id(0)
    t2 = tb * TM + tl.arange(0, TM)
    tm = t2 < T
    ends = tl.load(end_ptr + t2, mask=tm, other=0)
    last = tl.max(ends, 0)                           # a key at or past it is past every end of the program's tokens
    rows = tb * TM * H + tl.arange(0, TM * H)        # (token, head) pairs
    tok = rows // H
    head = rows % H
    live = tok < T
    d = tl.arange(0, D)
    for nb in range(tl.program_id(1), (N + BN - 1) // BN, STRIPES):   # the program's blocks of keys, one or more
        n = nb * BN + tl.arange(0, BN)
        nm = n < N
        if nb * BN < last:   # a key of the block lies below a token's end
            q = tl.load(q_ptr + tok[:, None].to(tl.int64) * stride_qt + head[:, None] * stride_qh + d[None, :],
                        mask=live[:, None], other=0.0)
            if SLOTS:   # the keys in place: the store's rows at the sequence's slots
                at = tl.load(slot_ptr + ((tb * TM) // GROUP).to(tl.int64) * stride_sg + n, mask=nm,
                             other=0).to(tl.int64)
            else:
                at = n.to(tl.int64)
            kc = tl.load(k_ptr + at[:, None] * stride_kn + d[None, :], mask=nm[:, None], other=0)
            if FP8:
                if HW_FP8:
                    kv = kc.to(tl.float8e4nv, bitcast=True).to(q.dtype)
                else:
                    kv = (kc.to(tl.float8e4nv, bitcast=True).to(tl.float32)).to(q.dtype)
            else:
                kv = kc
            s = tl.dot(q, tl.trans(kv))                        # [TM * H, BN] FP32
            if FP8:
                s = s * tl.load(ks_ptr + at, mask=nm, other=0.0)[None, :]
            if WEIGHTS:
                f = tl.load(w_ptr + tok.to(tl.int64) * stride_wt + head, mask=live, other=0.0) * scale
            else:   # every head's weight 1: its factor the scale (1 x scale, the same bits)
                f = tl.full((TM * H,), scale, tl.float32)
            s = tl.maximum(s, 0.0) * f[:, None]
            # The head sum as an explicit tree: heads 2 i and 2 i + 1 added, then the pairs' sums, and so on (tl.sum's
            # tree follows the tile's register layout, so TM, BN and the warps changed a token's bits; this order is
            # the source's).
            tree = tl.permute(tl.reshape(s, (TM, H, BN)), (0, 2, 1))   # [TM, BN, H]
            for level in tl.static_range(LOG_H):
                left, right = tl.split(tl.reshape(tree, (TM, BN, H >> (level + 1), 2)))
                tree = left + right
            total = tl.reshape(tree, (TM, BN))
            total = tl.where(n[None, :] < ends[:, None], total, float("-inf"))
            tl.store(out_ptr + t2[:, None].to(tl.int64) * stride_ot + n[None, :], total,
                     mask=tm[:, None] & nm[None, :])
        else:   # every key at or past every token's end: no key is read, no product made
            if PAST:
                tl.store(out_ptr + t2[:, None].to(tl.int64) * stride_ot + n[None, :],
                         tl.full((TM, BN), float("-inf"), tl.float32), mask=tm[:, None] & nm[None, :])


# ends, and select's out and own_block positions, are slices of a call's at any offset (select's groups of tokens):
# one specialization whatever their offsets, so a call after load compiles nothing its round or prompt chunk did not
@triton.jit(do_not_specialize=["N", "SLICE", "PART", "stride_st", "stride_ot"],
            do_not_specialize_on_alignment=["end_ptr", "out_ptr", "own_ptr"])
def topk_kernel(s_ptr, pos_ptr, end_ptr, out_ptr, sout_ptr, own_ptr, N, K, SLICE, PART, stride_st, stride_ot, block,
                BLOCK: tl.constexpr, KB: tl.constexpr, POS: tl.constexpr, ENDS: tl.constexpr, SOUT: tl.constexpr,
                OWN: tl.constexpr = False, PDL: tl.constexpr = 0):
    """Program (token t, slice p): the k best of the token's valid scores in positions p x SLICE .. (p + 1) x SLICE
    - 1, written at out[t][p x K ..] (ascending, then -1). POS: the scores are candidates whose positions pos_ptr holds
    ([tokens][N], -1 for none): a candidate's position is written, not its index, and its order among equal scores is
    its index's (candidates come in position order); they are the picks of slices of PART positions, K a slice, so those
    of the slices past the token's end, all -1, are not read. A slice of K valid scores or fewer takes them all: no digit
    pass. SOUT: the chosen scores too, beside their positions. OWN (one slice): own_block's list, K + 1 columns: the
    picks, then the block token t's position (own_ptr) lies in where that one is not complete, then -1. PDL:
    _dependent."""
    _dependent(PDL)
    t = tl.program_id(0)
    p = tl.program_id(1)
    end = N
    if ENDS:
        end = tl.maximum(tl.load(end_ptr + t), 0)
        if POS:
            end = tl.cdiv(end, PART) * K
        end = tl.minimum(end, N)
    lo = p * SLICE
    hi = tl.minimum(end, lo + SLICE)
    row = s_ptr + t.to(tl.int64) * stride_st
    prow = pos_ptr + t.to(tl.int64) * stride_st
    orow = out_ptr + t.to(tl.int64) * stride_ot + p * K
    srow = sout_ptr + t.to(tl.int64) * stride_ot + p * K
    every = hi - lo <= K
    ranked = tl.where(every, lo, hi)   # the digit passes' end
    need = K
    prefix = tl.zeros((), tl.uint32)
    bins = tl.arange(0, 512)
    # Four 8-bit passes, the highest digit first: the k-th largest key's digit among the keys matching the prefix.
    for d in tl.static_range(4):
        shift = 24 - 8 * d
        hist = tl.zeros((512,), tl.int32)
        for n0 in range(lo, ranked, BLOCK):
            n = n0 + tl.arange(0, BLOCK)
            nm = n < hi
            if POS:
                nm = nm & (tl.load(prow + n, mask=nm, other=-1) >= 0)
            key = radix.radix_key(tl.load(row + n, mask=nm, other=0.0))
            if d == 0:
                match = nm
            else:
                match = nm & ((key >> (shift + 8)) == (prefix >> (shift + 8)))
            digit = tl.where(match, (key >> shift) & 0xFF, 256).to(tl.int32)
            hist += tl.histogram(digit, 512)
        hist = tl.where(bins < 256, hist, 0)
        total = tl.sum(hist, 0)
        if d == 0:
            need = tl.minimum(need, total)                 # every valid key where there are k or fewer
        ge = total - tl.cumsum(hist, 0) + hist           # keys of this digit or above
        pick = tl.sum(((ge >= need) & (bins < 256)).to(tl.int32), 0) - 1
        pick = tl.maximum(pick, 0)
        need = need - tl.sum(tl.where(bins > pick, hist, 0), 0)
        prefix = prefix | (pick.to(tl.uint32) << shift)
    # The threshold key `prefix`: every key above it and `need` of its ties (lowest positions first), ascending.
    written = tl.zeros((), tl.int32)
    ties = tl.zeros((), tl.int32)
    for n0 in range(lo, hi, BLOCK):
        n = n0 + tl.arange(0, BLOCK)
        nm = n < hi
        where = n
        if POS:
            where = tl.load(prow + n, mask=nm, other=-1)
            nm = nm & (where >= 0)
        x = tl.load(row + n, mask=nm, other=0.0)
        key = radix.radix_key(x)
        tie = nm & (key == prefix)
        tie_rank = ties + tl.cumsum(tie.to(tl.int32), 0) - 1
        take = nm & (every | (key > prefix) | (tie & (tie_rank < need)))
        at = written + tl.cumsum(take.to(tl.int32), 0) - 1
        tl.store(orow + at, where, mask=take)
        if SOUT:
            tl.store(srow + at, x, mask=take)
        written += tl.sum(take.to(tl.int32), 0)
        ties += tl.sum(tie.to(tl.int32), 0)
    width = K
    if OWN:   # own_block_kernel's column: the token's block where it is not complete, right after the picks
        q = tl.load(own_ptr + t).to(tl.int64)
        under = q // block
        under = tl.where((q < 0) & (under * block != q), under - 1, under)   # torch's floor (Triton's // truncates)
        tl.store(orow + written, tl.where((q + 1) % block != 0, under, -1).to(tl.int32))
        written += 1
        width = K + 1
    for k0 in range(0, width, KB):
        j = k0 + tl.arange(0, KB)
        tl.store(orow + j, tl.full((KB,), -1, tl.int32), mask=(j >= written) & (j < width))


@triton.jit(do_not_specialize=[],   # the tokens are the grid; k and the block the model's
            do_not_specialize_on_alignment=["pos_ptr"])   # positions: a row's slice of a step's, any offset
def own_block_kernel(pick_ptr, pos_ptr, out_ptr, K, block, stride_pt, stride_ot, KB: tl.constexpr,
                     PDL: tl.constexpr = 0):
    _dependent(PDL)
    t = tl.program_id(0)
    j = tl.arange(0, KB)
    picks = tl.load(pick_ptr + t.to(tl.int64) * stride_pt + j, mask=j < K, other=-1)
    count = tl.sum((picks >= 0).to(tl.int32), 0)   # picks come first, then -1
    p = tl.load(pos_ptr + t).to(tl.int64)
    # p's block rounded down (torch's floor: a negative position's too; Triton's // truncates)
    under = p // block
    under = tl.where((p < 0) & (under * block != p), under - 1, under)
    own = tl.where((p + 1) % block != 0, under, -1).to(tl.int32)   # a complete block is among the picks' keys
    out = tl.where(j < count, picks, tl.where(j == count, own, -1))
    tl.store(out_ptr + t.to(tl.int64) * stride_ot + j, out, mask=j <= K)


@triton.jit(do_not_specialize=["T"],   # the tokens a call's; the block the model's
            do_not_specialize_on_alignment=["pos_ptr", "slot_ptr"])   # a step's slices, any offset
def block_plan_kernel(pos_ptr, slot_ptr, earlier_ptr, start_ptr, target_ptr, end_ptr, T, block, BT: tl.constexpr,
                      BB: tl.constexpr, PDL: tl.constexpr = 0):
    _dependent(PDL)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    live = t < T
    p = tl.load(pos_ptr + t, mask=live, other=0).to(tl.int64)
    slot = tl.load(slot_ptr + t, mask=live, other=0)
    after = p + 1
    rest = after % block
    rest = tl.where(rest < 0, rest + block, rest)   # torch's remainder (the divisor's sign; Triton's the dividend's)
    tl.store(end_ptr + t, ((after - rest) // block).to(tl.int32), mask=live)   # an exact division: torch's floor
    tl.store(target_ptr + t, tl.where(rest == 0, slot, -1), mask=live)
    first = p - (block - 1)
    tl.store(start_ptr + t, tl.maximum(first, 0), mask=live)
    j = tl.arange(0, BB)
    tl.store(earlier_ptr + t.to(tl.int64)[:, None] * (block - 1) + j[None, :], first[:, None] + j[None, :],
             mask=live[:, None] & (j[None, :] < block - 1))


@triton.jit(do_not_specialize=[],   # the tokens are the grid; the dim and the block the model's
            do_not_specialize_on_alignment=["slot_ptr", "own_ptr", "at_ptr"])   # a step's slices, any offset
def pooled_keys_kernel(store_ptr, slot_ptr, own_ptr, at_ptr, out_ptr, D, stride_store, stride_slot, stride_own,
                       stride_out, scale, EARLIER: tl.constexpr, AT: tl.constexpr, BD: tl.constexpr,
                       PDL: tl.constexpr = 0):
    _dependent(PDL)
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD)
    m = d < D
    acc = tl.zeros([BD], tl.float32)   # fused-norms' stream_sum_kernel: from 0, each row's FP32 value in order
    for s in tl.static_range(EARLIER):
        slot = tl.load(slot_ptr + t * stride_slot + s).to(tl.int64)
        acc += tl.load(store_ptr + slot * stride_store + d, mask=m & (slot >= 0), other=0.0).to(tl.float32)
    row = t
    if AT:
        row = tl.load(at_ptr + t).to(tl.int64)
    acc += tl.load(own_ptr + row * stride_own + d, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * stride_out + d, (acc * scale).to(out_ptr.dtype.element_ty), mask=m)
