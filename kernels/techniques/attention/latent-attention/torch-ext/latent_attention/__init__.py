"""Latent attention (multi-head latent attention, absorbed): decode tokens and verify windows over a paged cache of
compressed rows, one row a position holding the latent (rank R) and then the rotary key (width P), shared by every
query head; the latent is each position's value too, so a piece of rows is read once for the scores and the values.

    write(latent, rope, slots, cache)                  # rows into their page slots: cache [pages][page][R + P]
    out = attend(q, cache, tables, rows, starts, firsts, columns, page, rank=R)
    # q [tokens][heads][R + P]: the query's latent part (the key up-projection absorbed) then its rotary part;
    # out [tokens][heads][R]: the attention output in the latent space (the value up-projection follows outside)

Row b of a launch is table row rows[b]'s sequence; its columns are tokens starts[b] .. starts[b] + counts[b] - 1 at
positions firsts[b] + column, each seeing the positions up to its own (causal inside the window, up to MAX_COLUMNS
columns). The scores are scale (q_latent . latent + q_rope . rope) in FP32 from BF16 or FP16 operands on the tensor
cores, the probabilities in the operands' dtype for the value product, the softmax in FP32. A row's positions split
into pieces of PIECE positions, piece i to partition i mod PARTS (both order knobs, one value a shape: a token's bits
depend on its own query and positions, the piece and the partition count, never on the rows or columns beside it),
each partition's state folded by the merge in partition order; attend(..., fused=True) folds them in the reading
program itself (the same bits, no partials: wide windows, and prompt chunks read as windows of MAX_COLUMNS columns
with their tokens' decode bits). sliding: W, each token sees the last W positions up to its own; its rows split into at
most the partitions W positions reach. blocks: int32 [tokens][k] with block_size, each token sees only the positions
of its listed blocks (-1: none), at or before its own (a sparse indexer's picks: block_size 1); its list is read as
one run of positions in list order, split into pieces and partitions as a row's positions are (structure listed, its
own order knobs), a program holding one token's heads. sinks: FP32 [heads], each head's sink logit (natural
log, in the scaled scores' units; -inf: none), one more position with no value, folded in last. lse: FP32
[tokens][heads], the natural log-sum-exp of each token's scaled scores (the sink counted). Every allocation comes from
torch's caching allocator and nothing syncs with the host, so CUDA graphs capture a call; one whose workspace must grow
is captured inside owner(key, lasting) (crit_kcore.workspace).

Knobs (structure window, keyed by R, P, heads, page and the cache kind, KIND 0 16-bit or 1 E4M3): BLOCK_M (query rows a program: a column's heads), PIECE and
PARTS (order), WARPS and STAGES; PARTS 0 is the rule: about two programs a multiprocessor for a decode row, at most
32, from the heads and the device only.
"""
from typing import Optional

import torch
import triton

from crit_kcore import fit
from crit_kcore.workspace import current, owner  # noqa: F401 - owner: a caller's

from . import _crit_tuning, _kernels

__all__ = ["MAX_COLUMNS", "PARTIAL_BYTES", "attend", "partitions", "prefill", "write"]

MAX_COLUMNS = 64
PARTIAL_BYTES = 512 << 20   # a split launch's partials past this take the fused launch (attend's fused=None)
FP8 = torch.float8_e4m3fn
MAX_PARTS = 128
_KNOBS = {}
_SMS = {}


def _knobs(key, rows, structure="window"):
    if getattr(_crit_tuning, "SELECTED", None):
        return _crit_tuning.knobs(structure, key, rows)
    at = (structure, rows, *key.values())
    if at not in _KNOBS:
        _KNOBS[at] = _crit_tuning.knobs(structure, key, rows)
    return _KNOBS[at]


# (launch, its geometry, knobs) -> the knobs that fit the device's shared memory (_fitted)
FITTED = {}


def _smaller(knobs):
    """The knobs one step smaller in shared memory and no other way: a pipeline stage fewer, else half the query rows
    a program (neither an order knob: a token's bits stay its own), or None at STAGES 1 and BLOCK_M 16."""
    if int(knobs["STAGES"]) > 1:
        return {**knobs, "STAGES": int(knobs["STAGES"]) - 1}
    if int(knobs["BLOCK_M"]) > 16:
        return {**knobs, "BLOCK_M": int(knobs["BLOCK_M"]) // 2}
    return None


def _fitted(launch, structure, at, knobs):
    """launch(knobs) with knobs whose tiles this device's shared memory holds (crit_kcore.fit: the structure's knobs,
    else the first of their _smaller steps that fits, found once a geometry and kept in FITTED; the window tiles of
    rank 512 and rotary width 128 at 64 rows and three stages take 110,784 bytes, and sm_120 opts into 101,376). The
    knobs a sweep selected for the structure (crit_kernels.build.select) are launched as they are, so a
    configuration that does not fit fails and the sweep drops it."""
    selected = structure in (getattr(_crit_tuning, "SELECTED", None) or ())
    return fit.fitted(launch, knobs, _smaller, FITTED, at, selected)


def _hardware_fp8(device):
    """The GPU converts E4M3 itself (compute capability 8.9 on)."""
    return torch.cuda.get_device_capability(device) >= (8, 9)


# The multiprocessors the partitions rule counts: a definition (the RTX 5090's 170 SMs, where it was measured), never
# this device's, so a row sums in the same order on every GPU.
ORDER_MULTIPROCESSORS = 170


def _multiprocessors(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SMS:
        _SMS[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _SMS[index]


def partitions(device, heads, rank, rope, page, kind=0, structure="window"):
    """The partitions a launch over this geometry splits a row's positions into: the tuning's PARTS, else the rule
    (about two programs a multiprocessor for one decode token: 2 x SMs over the heads' 16-row tiles, 1 to 32), the SMs
    ORDER_MULTIPROCESSORS's, never the device's: a row's bits follow the partitions, so every GPU takes the same.
    structure: window, or listed (block lists)."""
    parts = int(_knobs({"R": rank, "P": rope, "H": heads, "PAGE": int(page), "KIND": kind}, 1, structure)["PARTS"])
    if parts:
        return parts
    return max(1, min(MAX_PARTS, (2 * ORDER_MULTIPROCESSORS) // max(1, -(-heads // 16))))


def write(latent, rope, slots, cache, scales=None):
    """latent [N][R] and rope [N][P] into their slots (int64 [N], page * page_size + offset) of cache
    [pages][page][R + P], in the cache's dtype (device work only; capture-safe). An E4M3 cache (float8_e4m3fn) takes
    scales FP32 [pages][page][2]: each position's latent and rotary key coded at their own scale, max |x| / 448 (at
    least 1e-30), the codes the nearest E4M3 values of x / scale (IEEE divisions)."""
    rank = latent.shape[-1]
    if cache.shape[-1] != rank + rope.shape[-1] or latent.shape[0] != rope.shape[0] or slots.shape[0] != latent.shape[0]:
        raise ValueError("a cache row is the latent then the rotary key, one row a slot")
    slots = slots.long()
    if cache.dtype == FP8:
        if scales is None or tuple(scales.shape) != (*cache.shape[:2], 2) or scales.dtype != torch.float32:
            raise ValueError("an E4M3 cache takes scales FP32 [pages][page][2] (the latent's, the rotary key's)")
        parts, found = [], []
        for x in (latent.float(), rope.float()):
            amax = x.abs().amax(-1)
            s = (amax / torch.full_like(amax, 448.0)).clamp(min=1e-30)
            parts.append((x / s[:, None]).clamp(-448.0, 448.0).to(FP8))
            found.append(s)
        codes = torch.cat(parts, dim=-1).view(torch.uint8)   # index_copy_ takes bytes, not E4M3
        cache.view(torch.uint8).view(-1, cache.shape[-1]).index_copy_(0, slots, codes)
        scales.view(-1, 2).index_copy_(0, slots, torch.stack(found, dim=-1))
        return
    rows = torch.cat([latent.to(cache.dtype), rope.to(cache.dtype)], dim=-1)
    cache.view(-1, cache.shape[-1]).index_copy_(0, slots, rows)


def _check(q, cache, page, rank, sinks, scales):
    """(R, P, fp8) of a call, its inputs checked."""
    T, H, width = q.shape
    R, P = int(rank), width - int(rank)
    if cache.dim() != 3 or cache.shape[-1] != width or cache.shape[1] != page or not cache.is_contiguous():
        raise ValueError(f"the cache is contiguous [pages][{page}][{width}]: the latent then the rotary key")
    fp8 = cache.dtype == FP8
    if (q.dtype != cache.dtype and not fp8) or q.dtype not in (torch.bfloat16, torch.float16) or q.stride(-1) != 1:
        raise ValueError("q is BF16 or FP16 in the cache's dtype (either over an E4M3 cache), its last dimension "
                         "contiguous")
    if fp8 and (scales is None or tuple(scales.shape) not in ((*cache.shape[:2], 2), (*cache.shape[:2], 1)) or
                scales.dtype != torch.float32 or not scales.is_contiguous()):
        raise ValueError("an E4M3 cache takes its scales FP32 [pages][page][2] (or [pages][page][1]: one a row)")
    if R < 16 or P < 16 or R & (R - 1) or P & (P - 1) or R > 1024 or P > 256:
        raise ValueError("the rank and the rotary width are powers of two (16 to 1024 and 16 to 256)")
    if sinks is not None and (sinks.dtype != torch.float32 or tuple(sinks.shape) != (H,) or not sinks.is_contiguous()
                              or sinks.device != q.device):
        raise ValueError(f"sinks are contiguous FP32 [{H}] on q's device")
    return R, P, fp8


def _sliding(sliding, blocks):
    """The window of a call (0: none), checked."""
    sliding = int(sliding or 0)
    if sliding < 0 or (sliding and blocks is not None):
        raise ValueError("a sliding window is 0 (none) or a number of positions, without block lists")
    return sliding


def _merge(po, pm, pl, out, lse, sinks, starts, counts, firsts, parts, n_fixed, columns, piece):
    """The merge over a split launch's partials (n_fixed: the partitions of a block list, 0: a row's positions')."""
    H, R = out.shape[1], out.shape[2]
    _kernels._merge_kernel[(columns, H, int(starts.shape[0]))](
        po, pm, pl, out, lse if lse is not None else pm, sinks if sinks is not None else pm, starts,
        counts if counts is not None else starts, firsts, parts, n_fixed, out.stride(0), out.stride(1), columns, H=H,
        R=R, COLS=columns, PIECE=piece, COUNTS=counts is not None, LSE=lse is not None, SINKS=sinks is not None,
        CHUNK_P=min(8, triton.next_power_of_2(parts)), num_warps=4)


def _listed(q, cache, tables, rows, starts, firsts, columns, page, R, P, fp8, blocks, block_size, counts, scale, out,
            lse, sinks, scales, fused, prompt=False):
    """attend() and prefill() of tokens that read their listed blocks: a tile holds heads of one token, so a launch is
    a program a token, head tile and value part, times the partitions (split) or not (fused). prompt: one partition,
    the structure listed-prompt's knobs (columns then the chunk's tokens)."""
    T, H, _ = q.shape
    device, B = q.device, int(starts.shape[0])
    if blocks.dtype != torch.int32 or blocks.dim() != 2 or blocks.shape[0] != T or blocks.stride(-1) != 1 \
            or not blocks.shape[1]:
        raise ValueError(f"blocks are int32 [{T}][k], a token's list contiguous")
    if not block_size or int(block_size) < 1:
        raise ValueError("block lists take the blocks' size in positions (block_size)")
    block_size, k = int(block_size), int(blocks.shape[1])
    structure = "listed-prompt" if prompt else "listed"
    key = {"R": R, "P": P, "H": H, "PAGE": int(page), "KIND": int(fp8)}
    knobs = _knobs(key, columns, structure)
    piece = int(knobs["PIECE"])
    pieces = -(-k * block_size // piece)
    parts = 1 if prompt else min(partitions(device, H, R, P, page, int(fp8), structure), pieces)
    out = torch.empty(T, H, R, dtype=q.dtype, device=device) if out is None else out
    partial = B * columns * H * parts
    scale = float(scale if scale is not None else q.shape[-1] ** -0.5)
    count_ptr = counts if counts is not None else starts
    codes = cache.view(torch.uint8) if fp8 else cache
    dummy = out if lse is None else lse
    if fused is None:
        fused = partial * (R + 2) * 4 > PARTIAL_BYTES

    def rows_a_program(at):
        return max(16, min(int(at["BLOCK_M"]), triton.next_power_of_2(H)))

    def fixed(at):
        return dict(H=H, R=R, P=P, BLOCK_M=rows_a_program(at), PIECE=piece, PAGE=page, COUNTS=counts is not None,
                    VSPLIT=int(at["VSPLIT"]), FP8=fp8, HW_FP8=_hardware_fp8(device),
                    SCALES=int(scales.shape[-1]) if fp8 else 2, num_warps=int(at["WARPS"]),
                    num_stages=int(at["STAGES"]))

    def tiles(at):
        return triton.cdiv(H, rows_a_program(at)) * int(at["VSPLIT"])
    at = (*key.values(), counts is not None, device.index)
    if fused:
        def launch(found):
            _kernels._listed_fused_kernel[(tiles(found), columns, B)](
                q, codes, scales if fp8 else dummy, tables, rows, starts, count_ptr, firsts, blocks, out,
                lse if lse is not None else dummy, sinks if sinks is not None else dummy, q.stride(0), q.stride(1),
                tables.stride(0), tables.shape[1], blocks.stride(0), k, block_size, parts, scale, columns,
                out.stride(0), out.stride(1), LSE=lse is not None, SINKS=sinks is not None, **fixed(found))
        _fitted(launch, structure, ("listed_fused", *at, lse is not None, sinks is not None), knobs)
        return out
    po = torch.empty(partial * R, dtype=torch.float32, device=device)
    pm = torch.empty(partial, dtype=torch.float32, device=device)
    pl = torch.empty(partial, dtype=torch.float32, device=device)

    def launch(found):
        _kernels._listed_kernel[(tiles(found), parts, B * columns)](
            q, codes, scales if fp8 else pm, tables, rows, starts, count_ptr, firsts, blocks, po, pm, pl, q.stride(0),
            q.stride(1), tables.stride(0), tables.shape[1], blocks.stride(0), k, block_size, parts, scale, columns,
            COLS=columns, **fixed(found))
    _fitted(launch, structure, ("listed", *at, columns), knobs)
    _merge(po, pm, pl, out, lse, sinks, starts, counts, firsts, parts, parts, columns, piece)
    return out


def prefill(q, cache, table, position, page, *, rank, scale=None, out: Optional[torch.Tensor] = None,
            lse: Optional[torch.Tensor] = None, sinks: Optional[torch.Tensor] = None,
            scales: Optional[torch.Tensor] = None, sliding: int = 0, blocks: Optional[torch.Tensor] = None,
            block_size: Optional[int] = None) -> torch.Tensor:
    """A prompt chunk of one sequence over the latent cache (structure prompt): q [T][heads][R + P] at positions
    position .. position + T - 1 (their rows written), table [pages] int32 its page table, position an int or a
    one-element int64 device tensor read on the device (one CUDA graph for every position) -> out [T][heads][R] in q's
    dtype (and lse [T][heads] when given), causal. The chunk's tokens times their heads are packed into tiles of
    BLOCK_M rows, so each piece of cached rows is read once for BLOCK_M of them; the pieces go in order through one
    online softmax and the output is written directly (no partitions, no partials: a token's bits do not depend on the
    chunk's length; another reduction than attend()'s). Sinks, lse, scale, sliding, blocks and an E4M3 cache's scales as attend(); a
    chunk over block lists (structure listed-prompt) reads each token's list alone, in one online softmax."""
    T, H, width = q.shape
    R, P, fp8 = _check(q, cache, page, rank, sinks, scales)
    if T < 1 or table.dim() != 1:
        raise ValueError("a prompt chunk is one token or more over one page table [pages]")
    device, win = q.device, _sliding(sliding, blocks)
    if blocks is not None:
        zero = torch.zeros(1, dtype=torch.int32, device=device)
        first = (position.view(1).long() if torch.is_tensor(position)
                 else torch.full((1,), int(position), dtype=torch.int64, device=device))
        return _listed(q, cache, table[None], zero, zero, first, T, page, R, P, fp8, blocks, block_size, None, scale,
                       out, lse, sinks, scales, True, prompt=True)
    key = {"R": R, "P": P, "H": H, "PAGE": int(page), "KIND": int(fp8)}
    knobs = _knobs(key, T, "prompt")
    out = torch.empty(T, H, R, dtype=q.dtype, device=device) if out is None else out
    on_device = torch.is_tensor(position)
    codes = cache.view(torch.uint8) if fp8 else cache
    dummy = out if lse is None else lse

    def launch(k):
        vsplit, bm = int(k["VSPLIT"]), int(k["BLOCK_M"])
        _kernels._prompt_kernel[(triton.cdiv(T * H, bm) * vsplit,)](
            q, codes, scales if fp8 else dummy, table, position if on_device else table, out,
            lse if lse is not None else dummy, sinks if sinks is not None else dummy, table, table, T,
            0 if on_device else int(position), q.stride(0), q.stride(1), out.stride(0), out.stride(1), 0,
            float(scale if scale is not None else width ** -0.5), win, H=H, R=R, P=P, BLOCK_M=bm, PIECE=int(k["PIECE"]),
            PAGE=page, VSPLIT=vsplit, FP8=fp8, HW_FP8=_hardware_fp8(device), SCALES=int(scales.shape[-1]) if fp8 else 2,
            POS_T=on_device, LSE=lse is not None, SINKS=sinks is not None, RAGGED=False, SLIDE=win > 0,
            num_warps=int(k["WARPS"]), num_stages=int(k["STAGES"]))
    _fitted(launch, "prompt", ("prompt", *key.values(), win > 0, lse is not None, sinks is not None, on_device, device.index), knobs)
    return out


_ragged_plans = {}   # (owner, device, BLOCK_M, heads, starts, counts, positions) -> (tile map, metadata)


def release(key):
    """Drop an owner's ragged prompt plans (crit_kcore.workspace's owner()), so an engine's close leaves none of its own
    on the device."""
    for at in [at for at in _ragged_plans if at[0] == key]:
        del _ragged_plans[at]


def _ragged_plan(device, block_m, heads, starts, counts, positions):
    """The tile map ([tiles][2] int32: the sequence, its tile) and metadata ([sequences][3] int64: first token, tokens,
    first position) of a ragged prompt launch, made once a set of rows (every layer of a step takes the same) and kept
    for the last 64 sets, the current owner's (release() drops them)."""
    key = (current(), str(device), int(block_m), int(heads), tuple(starts), tuple(counts), tuple(positions))
    found = _ragged_plans.get(key)
    if found is None:
        tiles = [(r, m) for r, n in enumerate(counts) for m in range(triton.cdiv(int(n) * heads, block_m))]
        meta = torch.tensor([[s, n, p] for s, n, p in zip(starts, counts, positions)], dtype=torch.int64)
        found = (torch.tensor(tiles, dtype=torch.int32).to(device, non_blocking=True),
                 meta.to(device, non_blocking=True))
        if len(_ragged_plans) >= 64:
            _ragged_plans.pop(next(iter(_ragged_plans)))
        _ragged_plans[key] = found
    return found


def prefill_rows(q, cache, tables, starts, counts, positions, page, *, rank, scale=None,
                 out: Optional[torch.Tensor] = None, lse: Optional[torch.Tensor] = None,
                 sinks: Optional[torch.Tensor] = None, scales: Optional[torch.Tensor] = None,
                 sliding: int = 0) -> torch.Tensor:
    """Several sequences' prompt chunks in one launch (structure prompt): row i's queries q[starts[i] : starts[i] +
    counts[i]] at positions positions[i] .. (host ints, their rows written), its page table tables[i] (int32 [rows]
    [width]), causal; out, lse, sinks, scale, scales and sliding as prefill(). Each row's tiles are the ones prefill() runs for
    the row alone, so a token has the bits prefill() gives it (the knobs are those of the call's tokens together: the
    order knob PIECE is one a shape). Not under a capture (the rows are host values)."""
    T, H, width = q.shape
    R, P, fp8 = _check(q, cache, page, rank, sinks, scales)
    starts, counts, positions = [int(x) for x in starts], [int(x) for x in counts], [int(x) for x in positions]
    if (not (len(starts) == len(counts) == len(positions) == tables.shape[0]) or tables.dim() != 2 or
            tables.dtype != torch.int32 or tables.stride(1) != 1):
        raise ValueError("tables are int32 [rows][width], one row a chunk, as many as starts, counts and positions")
    if not starts or any(x < 0 or n < 1 or x + n > T for x, n in zip(starts, counts)):
        raise ValueError("each row's tokens lie in q, one row or more")
    device, win = q.device, _sliding(sliding, None)
    key = {"R": R, "P": P, "H": H, "PAGE": int(page), "KIND": int(fp8)}
    knobs = _knobs(key, T, "prompt")
    out = torch.empty(T, H, R, dtype=q.dtype, device=device) if out is None else out
    codes = cache.view(torch.uint8) if fp8 else cache
    dummy = out if lse is None else lse

    def launch(k):
        vsplit, bm = int(k["VSPLIT"]), int(k["BLOCK_M"])
        tiles, meta = _ragged_plan(device, bm, H, starts, counts, positions)
        _kernels._prompt_kernel[(tiles.shape[0] * vsplit,)](
            q, codes, scales if fp8 else dummy, tables, tables, out, lse if lse is not None else dummy,
            sinks if sinks is not None else dummy, tiles, meta, T, 0, q.stride(0), q.stride(1), out.stride(0),
            out.stride(1), tables.stride(0), float(scale if scale is not None else width ** -0.5), win, H=H, R=R, P=P,
            BLOCK_M=bm, PIECE=int(k["PIECE"]), PAGE=page, VSPLIT=vsplit, FP8=fp8, HW_FP8=_hardware_fp8(device),
            SCALES=int(scales.shape[-1]) if fp8 else 2, POS_T=False, LSE=lse is not None, SINKS=sinks is not None,
            RAGGED=True, SLIDE=win > 0, num_warps=int(k["WARPS"]), num_stages=int(k["STAGES"]))
    _fitted(launch, "prompt", ("prompt_rows", *key.values(), win > 0, lse is not None, sinks is not None, device.index), knobs)
    return out


def attend(q, cache, tables, rows, starts, firsts, columns, page, *, rank, counts=None, scale=None,
           out: Optional[torch.Tensor] = None, lse: Optional[torch.Tensor] = None,
           sinks: Optional[torch.Tensor] = None, scales: Optional[torch.Tensor] = None,
           fused: Optional[bool] = None, sliding: int = 0, blocks: Optional[torch.Tensor] = None,
           block_size: Optional[int] = None) -> torch.Tensor:
    """Decode tokens and verify windows over the latent cache (see the module's description). q [tokens][heads][R + P]
    BF16 or FP16 in the cache's dtype, the last dimension contiguous; cache [pages][page][R + P] contiguous; tables
    [S][width] int32; rows, starts [B] int32; firsts [B] int64; counts [B] int32 (None: `columns` each); columns the
    widest row (a Python int, 1 to MAX_COLUMNS). Returns out [tokens][heads][R] in q's dtype (written at the rows'
    tokens); lse [tokens][heads] FP32 when given; sinks FP32 [heads]. scale defaults to (R + P) ** -0.5 (pass the
    model's: the softmax scale of its un-absorbed query and key width). An E4M3 cache takes its scales, with BF16 or
    FP16 queries: write()'s two a position, or one a position for the whole row ([pages][page][1], a KV pool's fp8:row
    pages of one head). fused: False, a program a partition and the merge over their partials (FP32, rank wide, a
    query head, column and partition: the launch for decode rows, whose partitions fill the device); True, a program
    a tile that reads its partitions in turn and folds them itself, the same bits with no partials (wide windows, and
    a prompt chunk read as windows of MAX_COLUMNS columns, whose tokens then have their decode bits); None, fused
    where the partials would take more than PARTIAL_BYTES. sliding: the positions a token sees, its own included (0:
    all). blocks int32 [tokens][k] and block_size: the KV blocks each token reads (-1: none), never with sliding."""
    T, H, width = q.shape
    R, P, fp8 = _check(q, cache, page, rank, sinks, scales)
    win = _sliding(sliding, blocks)
    B = int(starts.shape[0])
    if not 1 <= columns <= MAX_COLUMNS or B == 0:
        raise ValueError(f"1..{MAX_COLUMNS} columns a row, one row or more")
    if blocks is not None:
        return _listed(q, cache, tables, rows, starts, firsts, columns, page, R, P, fp8, blocks, block_size, counts,
                       scale, out, lse, sinks, scales, fused)
    device = q.device
    key = {"R": R, "P": P, "H": H, "PAGE": int(page), "KIND": int(fp8)}
    knobs = _knobs(key, columns)
    parts = partitions(device, H, R, P, page, int(fp8))
    piece = int(knobs["PIECE"])
    if win:   # no more partitions than the pieces a window's positions reach
        parts = min(parts, (win + piece - 2) // piece + 1)

    def rows_a_program(k):
        return max(16, min(int(k["BLOCK_M"]), triton.next_power_of_2(columns * H)))
    out = torch.empty(T, H, R, dtype=q.dtype, device=device) if out is None else out
    partial = B * columns * H * parts
    scale = float(scale if scale is not None else width ** -0.5)
    count_ptr = counts if counts is not None else starts
    codes = cache.view(torch.uint8) if fp8 else cache
    at = (*key.values(), columns, counts is not None, device.index)
    if fused is None:
        fused = partial * (R + 2) * 4 > PARTIAL_BYTES
    if fused:
        dummy = out if lse is None else lse

        def launch(k):
            bm, vsplit = rows_a_program(k), int(k["VSPLIT"])
            _kernels._fused_kernel[(triton.cdiv(columns * H, bm) * vsplit, B)](
                q, codes, scales if fp8 else dummy, tables, rows, starts, count_ptr, firsts, out,
                lse if lse is not None else dummy, sinks if sinks is not None else dummy, q.stride(0), q.stride(1),
                tables.stride(0), tables.shape[1], parts, scale, columns, out.stride(0), out.stride(1), win, H=H, R=R, P=P,
                COLS=columns, BLOCK_M=bm, PIECE=piece, PAGE=page, COUNTS=counts is not None, VSPLIT=vsplit, FP8=fp8,
                HW_FP8=_hardware_fp8(device), SCALES=int(scales.shape[-1]) if fp8 else 2, LSE=lse is not None,
                SINKS=sinks is not None, SLIDE=win > 0, num_warps=int(k["WARPS"]), num_stages=int(k["STAGES"]))
        _fitted(launch, "window", ("fused", *at, win > 0, lse is not None, sinks is not None), knobs)
        return out
    po = torch.empty(partial * R, dtype=torch.float32, device=device)
    pm = torch.empty(partial, dtype=torch.float32, device=device)
    pl = torch.empty(partial, dtype=torch.float32, device=device)

    def launch(k):
        bm, vsplit = rows_a_program(k), int(k["VSPLIT"])
        _kernels._window_kernel[(triton.cdiv(columns * H, bm) * vsplit, parts, B)](
            q, codes, scales if fp8 else pm, tables, rows, starts, count_ptr, firsts, po, pm, pl, q.stride(0),
            q.stride(1), tables.stride(0), tables.shape[1], parts, scale, columns, win, H=H, R=R, P=P, COLS=columns,
            BLOCK_M=bm, PIECE=piece, PAGE=page, COUNTS=counts is not None, VSPLIT=vsplit, FP8=fp8,
            HW_FP8=_hardware_fp8(device), SCALES=int(scales.shape[-1]) if fp8 else 2, SLIDE=win > 0,
            num_warps=int(k["WARPS"]), num_stages=int(k["STAGES"]))
    _fitted(launch, "window", ("window", *at, win > 0), knobs)
    _merge(po, pm, pl, out, lse, sinks, starts, counts, firsts, parts, 0, columns, piece)
    return out
