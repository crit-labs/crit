"""Sparse indexer: for each query token, a score over every compressed key it may see, then the positions of its top
k keys, which a sparse attention then reads.

    s = scores(q, keys, weights, ends)                # FP32 [tokens][keys]
    picked = topk(s, ends, k)                         # int32 [tokens][k]: ascending positions, -1 past the valid ones
    picked = select(q, keys, weights, ends, k)        # both, tokens in groups so the scores stay within a workspace
    s = scores(q, store, weights, ends, slots=slots)  # keys read in place: key j is store[slots[j]], no gathered copy
    blocks = own_block(picked, positions, block)      # int32 [tokens][k + 1]: the picks, then a token's own block
    blocks = topk(s, ends, k, own=(positions, block))  # the same list in the select's last launch (select's own= too)
    earlier, starts, target, ends = block_plan(positions, slots, block)   # a round's block bookkeeping, one launch
    pooled = pooled_keys(store, earlier_slots, own, scale)  # a block key's sum before its norm, read in place

The score of token t over key s is the sum over its heads h of weights[t][h] x scale x ReLU(q[t][h] . keys[s]) (q
[tokens][heads][dim] BF16 or FP16; keys [n][dim] in q's dtype, or E4M3 codes as float8_e4m3fn with FP32 key_scales
[n], a key's value its code times its scale; weights FP32 [tokens][heads], or None for every weight 1; scale default
dim ** -0.5), for s below ends[t] (int32 [tokens]: the keys token t sees, a causal bound); keys at or past it score
-inf. The products run on the tensor cores with FP32 sums, ReLU, the head factor and the sum over heads in FP32.
Keys past every end of a program's tokens are neither read nor multiplied, so a call over every key a pool can hold
(a captured graph's fixed shape) costs what the keys below the tokens' ends cost; scores(past=False) leaves those
scores unwritten too, for a caller whose choice reads only below a token's end (topk does; select calls it so).

With slots the keys are read where a pool stores them (paged state: a sequence's rows lie wherever its pages
are): keys is the store [rows][dim] (and key_scales FP32 [rows]), slots int32 or int64 [n], or [groups][n] with the
tokens in `groups` equal runs (a round's rows, each a sequence: token t reads slots[t // (tokens / groups)]), and
key j of a token is store[slots[...][j]]. Nothing is gathered: the kernel loads each key row from its slot, and a
token's scores have the bits the gathered keys give.

topk keeps, per token, the k largest scores among its valid keys (all of them where it has k or fewer), ties to the
lower position, a NaN below every number, and writes their positions in ascending order, then -1. With keys that
are blocks of `block` positions (a token at position p sees the complete ones, ends[t] = (p + 1) // block),
own_block appends to a token's picks the block it lies in where that one is not complete (p // block, past every
complete block, so right after the picks), in one launch: a block-sparse attention's list. block_plan treats each
token as the end of the block of positions up to it (a captured round's tokens, at fixed shapes): the positions
before it in that span, the span's first position, its key's slot where it does end a block (else -1) and its ends,
in one launch. pooled_keys sums a block's rows where a pool stores them (its earlier positions' slots, then the
token's own row as computed) in order, times the scale, in one launch: the norms' stream_sum of those rows stacked,
with no gathered copy and no stack. Every allocation is
torch's caching allocator's and nothing syncs with the host, so CUDA graphs capture a call once its shape has run.

Knobs (keyed by heads, dim and the key kind, KIND 0 16-bit or 1 E4M3): structure scores TM (tokens a program), BN,
WARPS and STAGES, speed only (the head sum is an explicit tree: no tile changes a bit); structure topk BLOCK (scores a step), WARPS and SLICE (the
positions a program selects among, the rest by a second pass over the slices' picks: speed only, the same picks),
and CUDA (calls of few tokens select in the CUDA kernel, cuda_select.cu: a slice's scores copied to shared memory
once for the five passes the Triton program reads from global memory; the same picks).
"""
from typing import Optional

import torch
import triton

from crit_kcore.load import HAS_GDC, programmatic_enabled

from . import _crit_cuda, _crit_tuning, _kernels

__all__ = ["block_plan", "own_block", "pooled_keys", "scores", "select", "topk"]

# The calls that take own=(positions, block): own_block's list (the picks, then a token's own block) written by their
# last launch, int32 [tokens][k + 1], with no launch of own_block's.
OWN_BLOCK = ("topk", "select")

FP8 = torch.float8_e4m3fn
PROGRAMS = 8192   # score_kernel's programs a launch, past which a program takes several blocks of keys (scores)
_KNOBS = {}

# The scores, the selects and own_block launch as programmatic dependents where the device has it: each waits for
# the kernel before it, then lets the next start. PDL False (tests and A/Bs) turns the Triton programs' off; the CUDA
# select's follows the kernel core's switch alone (CRIT_PDL=0 turns every one off).
PDL = True
_PDL_DEVICES = {}


def _dependent(device):
    """The launch options of a programmatic dependent where PDL, the kernel core's switch (CRIT_PDL) and the device
    (compute capability 9.0 or newer, a Triton with griddepcontrol) allow it."""
    pdl = 0
    if PDL and HAS_GDC and programmatic_enabled():
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index not in _PDL_DEVICES:
            _PDL_DEVICES[index] = torch.cuda.get_device_capability(index)[0] >= 9
        pdl = int(_PDL_DEVICES[index])
    return dict(PDL=pdl, launch_pdl=bool(pdl))


def _knobs(structure, key, rows):
    if getattr(_crit_tuning, "SELECTED", None):
        return _crit_tuning.knobs(structure, key, rows)
    at = (structure, rows, *key.values())
    if at not in _KNOBS:
        _KNOBS[at] = _crit_tuning.knobs(structure, key, rows)
    return _KNOBS[at]


def _check_slots(slots, tokens, rows):
    """(n, tokens a group) of `slots`: int32 or int64 [n] or [groups][n] on the keys' device, contiguous rows."""
    if slots.dtype not in (torch.int32, torch.int64) or slots.dim() not in (1, 2) or slots.stride(-1) != 1:
        raise ValueError("slots are int32 or int64 [n] or [groups][n], each row contiguous")
    groups = slots.shape[0] if slots.dim() == 2 else 1
    if groups < 1 or tokens % groups:
        raise ValueError(f"{tokens} tokens are not {groups} equal groups (a group's tokens share its slots)")
    return slots.shape[-1], tokens // groups


def _check_scores(q, keys, weights, ends, key_scales):
    if q.dim() != 3 or q.dtype not in (torch.bfloat16, torch.float16) or q.stride(-1) != 1:
        raise ValueError("q is [tokens][heads][dim] BF16 or FP16, each head row contiguous")
    t, h, d = q.shape
    if d not in (64, 128, 256) or h & (h - 1) or h > 128:
        raise ValueError(f"heads a power of two up to 128 and a dim of 64, 128 or 256, not {h} x {d}")
    if keys.dim() != 2 or keys.shape[1] != d or keys.stride(-1) != 1:
        raise ValueError(f"keys are [n][{d}], each row contiguous")
    fp8 = keys.dtype == FP8
    if not fp8 and keys.dtype != q.dtype:
        raise ValueError("keys are in q's dtype, or E4M3 codes (float8_e4m3fn) with key_scales")
    if fp8 and (key_scales is None or key_scales.dtype != torch.float32 or key_scales.shape != (keys.shape[0],)):
        raise ValueError("E4M3 keys take key_scales FP32 [n]")
    if weights is not None and (weights.shape != (t, h) or weights.dtype != torch.float32 or
                                weights.stride(-1) != 1):
        raise ValueError(f"weights are FP32 [{t}][{h}], or None")
    if ends.shape != (t,) or ends.dtype != torch.int32:
        raise ValueError(f"ends are int32 [{t}]")
    return t, h, d, fp8


def scores(q, keys, weights, ends, *, key_scales=None, scale=None, out: Optional[torch.Tensor] = None,
           slots: Optional[torch.Tensor] = None, past=True):
    """Every token's score over keys 0 .. n - 1 (FP32 [tokens][n]; -inf at or past ends[t]). slots: the keys in
    place, key j the store's row slots[j] (the module's description); n is then the slots' count. past: False
    leaves unwritten the scores of keys past every end of the tokens a program scores together (never one below a
    token's end), which topk does not read."""
    t, h, d, fp8 = _check_scores(q, keys, weights, ends, key_scales)
    n, group = (keys.shape[0], max(1, t)) if slots is None else _check_slots(slots, t, keys.shape[0])
    out = torch.empty(t, n, dtype=torch.float32, device=q.device) if out is None else out
    if out.shape[0] < t or out.shape[1] < n or out.dtype != torch.float32 or out.stride(-1) != 1:
        raise ValueError(f"out is FP32 [{t}][{n}] or wider, rows contiguous")
    if t == 0 or n == 0:
        return out
    k = _knobs("scores", {"H": h, "D": d, "KIND": int(fp8)}, t)
    tm = max(1, min(int(k["TM"]), 128 // h, t)) if h <= 128 else 1   # no tile rows for tokens the call has not
    while group % tm:      # a program's tokens are of one group (TM is a speed knob: no bit follows it)
        tm -= 1
    bn = int(k["BN"])
    # A program a block of keys, or, where that is more than PROGRAMS, one for every stripes-th block: a store's room is
    # mostly blocks past every token's end, and a program that finds nothing to do still costs its launch.
    rows, blocks = triton.cdiv(t, tm), triton.cdiv(n, bn)
    grid = (rows, min(blocks, triton.cdiv(PROGRAMS, rows)))
    _kernels.score_kernel[grid](
        q, keys.view(torch.uint8) if fp8 else keys, key_scales if fp8 else ends, ends if weights is None else weights,
        ends, out, slots if slots is not None else ends, t, n, grid[1], group,
        float(scale if scale is not None else d ** -0.5), q.stride(0), q.stride(1), keys.stride(0),
        0 if weights is None else weights.stride(0),
        out.stride(0), slots.stride(0) if slots is not None and slots.dim() == 2 else 0,
        H=h, D=d, TM=tm, BN=bn, FP8=fp8, LOG_H=h.bit_length() - 1,
        HW_FP8=torch.cuda.get_device_capability(q.device) >= (8, 9), SLOTS=slots is not None, PAST=bool(past),
        WEIGHTS=weights is not None,
        num_warps=int(k["WARPS"]), num_stages=int(k["STAGES"]), **_dependent(q.device))
    return out


def _own(own, t):
    """(positions, block) of an own= argument, positions int32 or int64 [t] contiguous; (None, 0) without one."""
    if own is None:
        return None, 0
    positions, block = own
    if positions.shape != (t,) or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"own's positions are int32 or int64 [{t}]")
    if block < 1:
        raise ValueError("own's block is at least 1")
    return positions.contiguous(), int(block)


def topk(s, ends, k, *, out: Optional[torch.Tensor] = None, own=None):
    """The positions of each token's k largest scores below its end (s FP32 [tokens][n]), ascending, then -1 (int32
    [tokens][k]). own=(positions, block): own_block's list instead, int32 [tokens][k + 1], the picks followed by the
    block each token's position lies in where that one is not complete, then -1, written by the select's last launch
    (no launch of own_block's: the same list)."""
    if s.dim() != 2 or s.dtype != torch.float32 or s.stride(-1) != 1:
        raise ValueError("scores are FP32 [tokens][n], rows contiguous")
    t, n = s.shape
    if ends.shape != (t,) or ends.dtype != torch.int32:
        raise ValueError(f"ends are int32 [{t}]")
    if k < 1:
        raise ValueError("k is at least 1")
    positions, block = _own(own, t)
    cols = k + (positions is not None)
    out = torch.empty(t, cols, dtype=torch.int32, device=s.device) if out is None else out
    if out.shape != (t, cols) or out.dtype != torch.int32 or out.stride(-1) != 1:
        raise ValueError(f"out is int32 [{t}][{cols}]")
    if t == 0:
        return out
    knobs = _knobs("topk", {"K": int(k)}, t)
    if int(knobs.get("CUDA", 1)) and n > 0 and 2 * t < _multiprocessors(s.device) and \
            _topk_cuda(s, ends, k, out, int(knobs["SLICE"]), positions, block):
        return out
    return _topk_triton(s, ends, k, out, knobs, positions, block)


def _topk_triton(s, ends, k, out, knobs, positions=None, own_block=0):
    """topk in the Triton programs (every token count); positions: own_block's list in the last program."""
    t, n = s.shape
    block, warps, kb = int(knobs["BLOCK"]), int(knobs["WARPS"]), min(1024, triton.next_power_of_2(k))
    own = dict(OWN=positions is not None)
    own_ptr = positions if positions is not None else s
    width = _slice(t, n, k, int(knobs["SLICE"]), s.device)
    if width >= n:
        _kernels.topk_kernel[(t, 1)](s, s, ends, out, s, own_ptr, n, k, n, s.stride(0), out.stride(0), own_block,
                                     BLOCK=block, KB=kb, POS=False, ENDS=True, SOUT=False, num_warps=warps, **own,
                                     **_dependent(s.device))
        return out
    # Few tokens over many keys: each slice's k best in parallel (positions and scores, in position order), then the
    # k best of those candidates. A token's k best are among its slices' (the same order, ties to the lower
    # position), so the picks are the one pass's.
    parts = -(-n // width)
    pos = torch.empty(t, parts * k, dtype=torch.int32, device=s.device)
    best = torch.empty(t, parts * k, dtype=torch.float32, device=s.device)
    _kernels.topk_kernel[(t, parts)](s, s, ends, pos, best, s, n, k, width, s.stride(0), pos.stride(0), 0,
                                     BLOCK=block, KB=kb, POS=False, ENDS=True, SOUT=True, num_warps=warps,
                                     **_dependent(s.device))
    _kernels.topk_kernel[(t, 1)](best, pos, ends, out, best, own_ptr, parts * k, k, parts * k, best.stride(0),
                                 out.stride(0), own_block, BLOCK=block, KB=kb, POS=True, ENDS=False, SOUT=False,
                                 num_warps=warps, **own, **_dependent(s.device))
    return out


def own_block(picked, positions, block, *, out: Optional[torch.Tensor] = None):
    """Each token's picks (int32 [tokens][k], topk's or select's: ascending, then -1) followed by the block its
    position lies in where that block is not complete, then -1: int32 [tokens][k + 1], in one launch. positions
    [tokens] (any integer dtype): a token at p lies in block p // block (rounded down), complete where (p + 1) % block
    == 0 (then it is among the keys the token's end holds and gets no column of its own)."""
    if picked.dim() != 2 or picked.dtype != torch.int32 or picked.stride(-1) != 1:
        raise ValueError("picks are int32 [tokens][k], rows contiguous")
    t, k = picked.shape
    if positions.shape != (t,):
        raise ValueError(f"positions are [{t}]")
    if block < 1:
        raise ValueError("block is at least 1")
    out = torch.empty(t, k + 1, dtype=torch.int32, device=picked.device) if out is None else out
    if out.shape != (t, k + 1) or out.dtype != torch.int32 or out.stride(-1) != 1:
        raise ValueError(f"out is int32 [{t}][{k + 1}]")
    if t == 0:
        return out
    _kernels.own_block_kernel[(t,)](picked, positions.contiguous(), out, k, int(block), picked.stride(0),
                                    out.stride(0), KB=triton.next_power_of_2(k + 1), num_warps=1 if k < 256 else 4,
                                    **_dependent(picked.device))
    return out


def block_plan(positions, slots, block):
    """Each token at position p (positions [tokens], any integer dtype) as the end of the block of positions up to
    it, in one launch: (earlier int64 [tokens][block - 1]: p - block + 1 .. p - 1, oldest first; starts int64
    [tokens]: max(p - block + 1, 0); target [tokens] in the slots' dtype: slots[t] where p ends a block ((p + 1) %
    block == 0), else -1; ends int32 [tokens]: (p + 1) // block, the complete blocks it sees), torch's floor division
    and remainder for any position. slots [tokens]: the slot each token's block key is written at."""
    t = positions.shape[0] if positions.dim() == 1 else -1
    if t < 0 or slots.shape != (t,) or positions.dtype.is_floating_point or slots.dtype.is_floating_point:
        raise ValueError("positions and slots are integer [tokens] each")
    if block < 1:
        raise ValueError("block is at least 1")
    device = positions.device
    earlier = torch.empty(t, block - 1, dtype=torch.int64, device=device)
    starts = torch.empty(t, dtype=torch.int64, device=device)
    target = torch.empty(t, dtype=slots.dtype, device=device)
    ends = torch.empty(t, dtype=torch.int32, device=device)
    if t:
        bt = min(128, triton.next_power_of_2(t))
        _kernels.block_plan_kernel[(triton.cdiv(t, bt),)](
            positions.contiguous(), slots.contiguous(), earlier, starts, target, ends, t, int(block), BT=bt,
            BB=triton.next_power_of_2(max(1, block - 1)), num_warps=1 if bt * block <= 4096 else 4,
            **_dependent(device))
    return earlier, starts, target, ends


def pooled_keys(store, slots, own, scale, out_dtype=None, *, at=None):
    """Each token's sum of the store's rows at its slots (int64 or int32 [tokens][S], in order; a slot below 0 reads
    zeros) and then its own row (own [rows][dim]: row t, or row at[t] with at [tokens]), in FP32 from 0, times scale,
    rounded to out_dtype (own's by default): [tokens][dim], in one launch. The norms' stream_sum of the rows stacked
    (the gathered rows, then the own row: fused-norms' stream_sum_kernel's arithmetic, its bits) where the store holds
    the rows as they were written (store [rows][dim] in own's dtype: no dequantization), without the gathered copy or
    the stack: a block's key before its norm, its earlier positions read where a pool stores them."""
    if store.dim() != 2 or store.stride(-1) != 1 or own.dim() != 2 or own.stride(-1) != 1:
        raise ValueError("store and own are [rows][dim], each row contiguous")
    if store.dtype != own.dtype or store.shape[1] != own.shape[1] or store.device != own.device:
        raise ValueError("store and own hold rows of one width and dtype on one device")
    if slots.dim() != 2 or slots.dtype not in (torch.int32, torch.int64) or slots.stride(-1) != 1:
        raise ValueError("slots are int32 or int64 [tokens][S], each row contiguous")
    t, d = slots.shape[0], store.shape[1]
    if at is not None and (at.shape != (t,) or at.dtype.is_floating_point):
        raise ValueError(f"at is integer [{t}]")
    if at is None and own.shape[0] != t:
        raise ValueError(f"own holds {own.shape[0]} rows for {t} tokens (at: the row of each)")
    out = torch.empty(t, d, dtype=out_dtype or own.dtype, device=own.device)
    if t:
        bd = triton.next_power_of_2(d)
        _kernels.pooled_keys_kernel[(t,)](store, slots, own, at.contiguous() if at is not None else slots, out, d,
                                          store.stride(0), slots.stride(0), own.stride(0), out.stride(0),
                                          float(scale), EARLIER=slots.shape[1], AT=at is not None, BD=bd,
                                          num_warps=1 if bd <= 256 else 4, **_dependent(own.device))
    return out


# -- the CUDA select (cuda_select.cu, kernel.json "cuda": compiled by the build, _crit_cuda) ----------------------------
_cuda = {}   # device -> (library, a slice's room in scores), or None where the sources do not compile there


def _cuda_lib(device):
    import ctypes
    key = str(device)
    if key not in _cuda:
        try:
            lib = _crit_cuda.library(device)
        except (RuntimeError, OSError):   # no nvcc, or a GPU the sources do not build for: the Triton programs
            _cuda[key] = None
            return None
        lib.crit_si_select.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_longlong] * 2 + \
            [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        lib.crit_si_select.restype = ctypes.c_int
        lib.crit_si_slice_room.restype = ctypes.c_int
        with torch.cuda.device(device):
            room = int(lib.crit_si_slice_room())
        _cuda[key] = (lib, room) if room > 0 else None
    return _cuda[key]


def _topk_cuda(s, ends, k, out, knob, positions=None, block=0):
    """topk of a few tokens in the CUDA kernel: one launch where a token's scores fit a block's shared memory, else
    the slices' k best (positions and scores) and a second launch over those candidates, as the Triton programs
    slice. False where the kernel is not there or the scores do not fit (the caller takes the Triton programs).
    positions: own_block's list in the last launch."""
    found = _cuda_lib(s.device)
    if found is None:
        return False
    lib, room = found
    t, n = s.shape
    width = max(int(knob), 2 * k) if knob else max(4096, 4 * k)
    if not knob and n <= min(2 * width, room):   # a short row: one launch
        width = n
    parts = -(-n // width)
    if parts > 1 and 2 * parts * k > room:   # the candidates of the second launch: fewer, wider slices
        parts = room // (2 * k)
        width = -(-n // max(parts, 1))
        parts = -(-n // width) if parts else 0
    if parts < 1 or width > room:
        return False
    own = (positions.data_ptr(), int(positions.dtype == torch.int64), block) if positions is not None else (None, 0, 0)
    with torch.cuda.device(s.device):
        stream = torch.cuda.current_stream(s.device).cuda_stream
        if parts == 1:
            err = lib.crit_si_select(s.data_ptr(), None, ends.data_ptr(), out.data_ptr(), None, t, 1, n, k, width,
                                     s.stride(0), out.stride(0), *own, stream)
        else:
            pos = torch.empty(t, parts * k, dtype=torch.int32, device=s.device)
            best = torch.empty(t, parts * k, dtype=torch.float32, device=s.device)
            err = lib.crit_si_select(s.data_ptr(), None, ends.data_ptr(), pos.data_ptr(), best.data_ptr(), t, parts,
                                     n, k, width, s.stride(0), pos.stride(0), None, 0, 0, stream)
            err = err or lib.crit_si_select(best.data_ptr(), pos.data_ptr(), None, out.data_ptr(), None, t, 1,
                                            parts * k, k, parts * k, best.stride(0), out.stride(0), *own, stream)
    if err:
        raise RuntimeError(f"sparse-indexer's CUDA select failed ({err})")
    return True


def _slice(tokens, n, k, knob, device):
    """The positions a program of the select takes (n: one pass): the tuning's SLICE, else the rule: slices of
    max(4,096, 4 k) positions where the tokens leave most multiprocessors idle and a row holds two slices or more."""
    if knob:
        return max(int(knob), 2 * k)
    width = max(4096, 4 * k)
    if 2 * tokens >= _multiprocessors(device) or n < 2 * width:
        return n
    return width


_SMS = {}


def _multiprocessors(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SMS:
        _SMS[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _SMS[index]


def select(q, keys, weights, ends, k, *, key_scales=None, scale=None, out: Optional[torch.Tensor] = None,
           workspace: Optional[torch.Tensor] = None, workspace_bytes=64 << 20,
           slots: Optional[torch.Tensor] = None, own=None):
    """topk(scores(...)) over groups of tokens whose scores fit the workspace (FP32; default a buffer of
    workspace_bytes), the same positions as one call (each token's scores and choice are its own). slots: the keys
    in place, as scores takes them (one list of slots for every token). own: topk's (own_block's list, [tokens][k +
    1])."""
    t, h, d, _ = _check_scores(q, keys, weights, ends, key_scales)
    if slots is not None and slots.dim() != 1:
        raise ValueError("select takes one list of slots [n] (its tokens go in groups of its own): scores takes "
                         "[groups][n]")
    positions, block = _own(own, t)
    n = keys.shape[0] if slots is None else slots.shape[0]
    out = torch.empty(t, k + (positions is not None), dtype=torch.int32, device=q.device) if out is None else out
    if t == 0:
        return out
    if n == 0:
        if positions is not None:   # no key: every token's list is its own block alone
            return own_block(torch.full((t, k), -1, dtype=torch.int32, device=q.device), positions, block, out=out)
        return out.fill_(-1)
    room = (workspace.numel() if workspace is not None else workspace_bytes // 4)
    group = max(1, min(t, room // n))
    if workspace is None:
        workspace = torch.empty(group * n, dtype=torch.float32, device=q.device)
    elif workspace.dtype != torch.float32 or workspace.numel() < n:
        raise ValueError(f"the workspace is FP32 with room for one token's {n} scores at least")
    for t0 in range(0, t, group):
        g = min(group, t - t0)
        s = workspace.view(-1)[:g * n].view(g, n)
        scores(q[t0:t0 + g], keys, None if weights is None else weights[t0:t0 + g], ends[t0:t0 + g],
               key_scales=key_scales, scale=scale, out=s, slots=slots, past=False)
        topk(s, ends[t0:t0 + g], k, out=out[t0:t0 + g],
             own=None if positions is None else (positions[t0:t0 + g], block))
    return out
