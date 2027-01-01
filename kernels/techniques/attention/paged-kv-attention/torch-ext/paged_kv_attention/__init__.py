"""Attention over paged KV caches in Triton: writes into pages, decode and speculative-verify windows split over KV
partitions merged by their log-sum-exp (with tree masks and block-sparse selection), and causal prompt chunks.

Pages. A cache layer is keys [pages][page][kv_heads][dim] and values [pages][page][kv_heads][value_dim]; position p of
a sequence lives at slot table[p // page] * page + p % page. Page kinds:

- "bf16", "fp16": 16-bit values;
- "fp8": E4M3 codes with one multiplier per layer for the keys and one for the values (value = code * multiplier);
- "fp8:row": E4M3 codes with an FP32 scale per position and KV head ([pages][page][kv_heads]): scale = max |x| / 448
  (at least 1e-30), code = x / scale rounded to the nearest E4M3 value, ties to even;
- "int8": INT8 codes with an FP32 scale per position and KV head: scale = max |x| / 127 (at least 1e-30), code = x / scale
  rounded to the nearest integer, ties to even;
- "nvfp4": NVFP4 with an FP32 scale per position and KV head: a row of dim values (a multiple of 16) is dim / 2 + dim /
  16 bytes ([pages][page][kv_heads][dim / 2 + dim / 16] uint8), its E2M1 codes two a byte (the low nibble first) and
  an E4M3 scale per 16 values; scale = 1 / g with g = FP32(6 * 448 / max |x|) (1 at or below 2^-100), each block's
  E4M3 scale its max |x| * g / 6 and each code x * g over it, nearest, ties to the even code: the NVFP4 host codec's
  rule (crit_plugins.encodings.nvfp4_kv_rows, which write() matches code for code). The split and fused launches,
  block lists and the Triton prompt chunk read it, decoding in registers (value = e2m1 * e4m3 * scale; the products in
  the queries' 16-bit type, so no FP4 tensor cores are needed); the flash structures and the CUDA tile do not.

Codes convert exactly to BF16 (or FP16) for the tensor cores; the keys' scale multiplies the scores and the values'
the probabilities. Softmax in FP32.

Windows (attend). A launch reads R rows; row r is a run of counts[r] <= columns tokens of one sequence (a decode token,
a verify window of a pending token and its drafts, a short prompt piece): tokens starts[r] .. of q, column c at position
firsts[r] + c, its keys and values written already, its page table tables[rows[r]]. Column c sees every position before
firsts[r] and the window's columns 0..c, or with `parents` (each token's parent column in its row, -1 for none: a draft
tree in topological order) the window columns among its ancestors and itself; with `blocks` ([tokens][k] KV block ids,
-1 for none, block_size positions each) only the positions of its listed blocks.

Keys are read in pieces of `piece` positions (piece_size); piece i belongs to partition i mod P (`partitions`), so
partition b walks pieces b, b + P, ... up to its row's last position: the work follows each row's length, read on the
device, not the cache's capacity, and one launch shape (a CUDA graph) serves every length. Each partition writes its
unnormalized output with its running maximum and sum (the partials: one row per column, rows' columns packed by
`offsets` or `columns` apart); a merge combines the partitions holding a column's keys in partition order.

A window launch's query tile (tile_for) holds the launch's columns of a KV head's query heads: up to 32 rows in two
warps, or 64 rows in four where the GPU multiplies four warps over 64 rows with mma.sync too (not sm_90's wgmma, not
sm_100's tcgen05: there such windows take 32-row tiles): on each GPU one instruction shape and one summation order for
every launch, and the row sums run on the tensor cores in a fixed order too. So a column's bits
depend on its own keys and query, the partitions, the piece and the page kind only: not on the rows beside it, not on
how many columns or rows its launch reads (one column decoded alone equals the same column inside a verify window).
A launch given another tile or warp count keeps that only where the GPU multiplies it with mma.sync too.

Knobs. The partitions rule, the piece size, the tiles' warps and stages, the merge's warps and the prompt chunks'
blocks are defaults measured on one sm_120 GPU (an RTX 5090); crit's sweep tunes them for a model for the engine's device
(kernel.json's structures, read through _crit_tuning.knobs() at each call): "split" (the piece size and the partition
count, order knobs: one per cache, the same in every launch over it), "window", "merge", "fused" and "sparse" (warps
and stages, the merge's warps and partitions a turn, a fused launch's value split: speed only, never the bits), "write"
(warps) and "prefill" (its blocks and warps are order knobs: a GPU with warpgroup MMA may multiply another tile with
another instruction). A knob of 0 keeps the rule described here; a warps knob never turns a tile of 64 rows or more
into four warps on a GPU whose tensor cores take that as warpgroup MMA. Past the first call of a shape nothing is
allocated but an `out` the caller does not give (the partials live in the module's workspace, one an owner (owner()),
or in the caller's), and nothing waits for the host.

Prompt chunks (prefill): one sequence's chunk of queries at positions position.. over its positions up to each query's
own, causal, through its page table; int8_qk quantizes the queries to INT8 per token and head for integer tensor
cores over INT8 pages (an approximation of the queries, twice the BF16 rate).

Low-precision prompt chunks (prefill_low, structure "low-prefill", quality mode speed only): the chunk's tokens times a
KV head's query heads in tiles, the positions in groups of `group` from position 0, each group a row sees wholly
(every position at or below its own) with INT8 queries times the group's smoothed INT8 keys (qk "int8"; "fp4": MXFP4
through dot_scaled, where low_prompt() finds block-scaled FP4 tensor cores) and FP8 probabilities times FP8 values
(pv "fp8", where the GPU multiplies FP8; "16": 16-bit), the group holding its own position in the queries' 16-bit
type. SageAttention2's 8-bit method (arXiv 2411.10958); the arithmetic, host form and torch fallback are
attention-state's code/low_precision.py (prompt_attention). qk "fp8" (structure "cuda-low-prefill", cuda_low.cu) is the
fast one over FP8 pages: their stored codes go to the FP8 tensor cores as they are, the queries as two E4M3 terms,
every group with the probabilities relative to its own largest. A row's bits follow its own position only (row-exact):
not the chunk's start or length, not the prompt's length.

Derived keys (derive=, a Derive): a layer that caches one row per position and KV head and uses it as both value and
key keeps value pages only (write(None, values, ...)); attend (split and fused) and prefill read each row as its value
and derive its key on read, k = rope(rms_norm(r) * weight, position): r the row at its page kind's precision (codes
times their scale or multiplier), rms_norm(r) = r / sqrt(mean(r * r) + eps) and the weight in FP32, rope the "half"
rotation over the first rotary_dim values at the angle fp32(position) * freqs[i] (fused-norms' rms_norm_rope), the FP32
key multiplied on the tensor cores as two parts in q's dtype (its rounding, then the rounding of the rest); fresh rows are derived the same way. The flash structures refuse it.

Output gates (attend's gate=, sigmoid_gate): a gated attention's output times sigmoid of each head's gate, out = out *
sigmoid(gate) in FP32 on the output as rounded to its dtype, by the kernel core's act_mul (crit_kcore.epilogue: 1 / (1
+ exp(-g)), then the product), so fused-norms' sigmoid_mul's bits: in the merge's launch where the split or block-list
launch merges its partials, in a launch of its own (_gate_kernel) on the fused launch and the flash structures.
EPILOGUES names what attend's launches take (crit_plugins.fused's attention hooks).
"""
EPILOGUES = ("sigmoid_mul",)
import ctypes
import functools
import math
from typing import NamedTuple

import torch
import triton

from crit_kcore import attention_softmax, fit
from crit_kcore.load import HAS_GDC, programmatic_enabled
from crit_kcore.workspace import Workspace, current, owner

from . import _crit_cuda, _crit_tuning, _flash, _kernels, _low


# The decode round's kernels (round_slots, write, sparse, merge) launch as programmatic dependents where the device
# has it: each lets the next one start, then waits for the one before it (crit_kcore.load's gdc_relay; tests and A/Bs set
# False).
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

__all__ = ["KINDS", "PIECE", "MAX_COLUMNS", "MAX_WIDTH", "EPILOGUES", "Derive", "attend", "derive", "cuda_block",
           "cuda_chunk", "cuda_parts", "cuda_ramp", "cuda_splits", "flash_block", "flash_chunk", "flash_parts",
           "flash_tile", "head_chunk", "low_prompt", "owner", "partitions", "piece_size", "prefill", "prefill_blocks",
           "low_floats", "prefill_blocks_bytes", "prefill_low", "prefill_rows", "release", "shares_blocks", "sigmoid_gate", "tile_for", "workspace_floats", "write"]

KINDS = {"bf16": 0, "fp16": 0, "fp8": 1, "fp8:row": 2, "int8": 3, "nvfp4": 4, "nvfp4:decoded": 5}
# "nvfp4:decoded" (5): nvfp4 rows decoded to the queries' 16-bit type (e2m1 x e4m3, exact) beside their FP32 scales per
# position and KV head: what an nvfp4 prompt chunk reads on the CUDA tile (decode_nvfp4 makes it once a chunk), the
# operands and factors the tile's nvfp4 form builds block by block, so the same bits.
DECODED = 5
PACKED = 4   # the page kind whose rows pack two values a byte with block scales beside them (nvfp4)
PIECE = 32          # positions per piece of FP8 or INT8 pages at a 256-wide head (piece_size)
MAX_COLUMNS = 64    # columns of one row a launch reads (a tree's ancestor masks are 64-bit)

class Derive(NamedTuple):
    """Keys derived from the value rows on read (attend's and prefill's derive=): weight FP32 [dim] (or None: all
    ones), eps, freqs FP32 [rotary_dim / 2] inverse frequencies (attention-state's rope_table), rotary_dim (even, 2 up
    to the head width). A Derive built once (derive(...)) holds its tables packed on the device, so a call allocates
    nothing; a plain tuple of the four is packed at each call."""
    weight: object
    eps: float
    freqs: object
    rotary_dim: int
    table: object = None


def derive(weight, eps, freqs, rotary_dim):
    """A Derive with its tables packed once (freqs, then the weight), for every call over the layer."""
    return _derived(Derive(weight, eps, freqs, rotary_dim), None, None)[0]


def _derived(given, d, device):
    """given (a Derive or a tuple of its four fields) checked for heads of width d (None: not yet known) on `device`,
    with its packed table: (Derive, has weight)."""
    found = given if isinstance(given, Derive) else Derive(*given)
    weight, eps, freqs, rot = found.weight, float(found.eps), found.freqs, int(found.rotary_dim)
    device = device or freqs.device
    if rot < 2 or rot % 2 or (d is not None and rot > d):
        raise ValueError(f"derive's rotary_dim is even, 2 up to the head width {d}, not {rot}")
    if not torch.is_tensor(freqs) or freqs.dtype != torch.float32 or tuple(freqs.shape) != (rot // 2,) or \
            freqs.device != device:
        raise ValueError(f"derive's freqs are FP32 [{rot // 2}] (rotary_dim / 2 inverse frequencies) on q's device")
    if weight is not None and (not torch.is_tensor(weight) or weight.dtype != torch.float32 or weight.dim() != 1 or
                               (d is not None and weight.shape[0] != d) or weight.device != device):
        raise ValueError(f"derive's weight is FP32 [{d}] (the head width) on q's device, or None")
    if not eps >= 0:
        raise ValueError("derive's eps is 0 or more")
    table = found.table
    if table is None:
        table = freqs.contiguous() if weight is None else torch.cat([freqs, weight.contiguous()])
    elif table.numel() != rot // 2 + (0 if weight is None else weight.shape[0]):
        raise ValueError("a Derive's packed table does not fit its freqs and weight")
    return found._replace(eps=eps, rotary_dim=rot, table=table), weight is not None


def _refuse_flash_derive(derive, flash):
    if derive is not None and flash:
        raise ValueError("derive= reads keys from the value rows on the split and fused launches and prefill's "
                         "default one: the flash structures (flash=True, flash='cuda') take key pages")


# The module's workspaces, one a device and owner (crit_kcore.workspace's owner()).
_partials = Workspace(torch.float32, 4096)           # a window launch's partials
_rings = Workspace(torch.float32, 4096)              # a fused launch's split states, or a serial one's running outputs
_syncs = Workspace(torch.int32, 1024, zeros=True)    # its sync words, zero between launches
_states = Workspace(torch.float32)                   # the state a prompt chunk in passes carries from pass to pass
_low_states = Workspace(torch.float32)               # the ranges' states of a low-precision prompt chunk
_unread = Workspace(torch.float32, zeros=True)       # what the pointers a launch does not read point to


def release(key):
    """Drop an owner's workspaces and its ragged prompt plans (its captured graphs must be gone: they replay into
    them), so an engine's close leaves nothing of it on the device."""
    for held in (_partials, _rings, _syncs, _states, _low_states, _unread):
        held.release(key)
    for at in [at for at in _ragged_plans if at[0] == key]:
        del _ragged_plans[at]


@functools.lru_cache(maxsize=4096)
def _tuned(structure, key, rows, selected):
    return _crit_tuning.knobs(structure, None if key is None else dict(key), rows)


def _knobs(structure, key, rows):
    """The structure's knobs for a shape key (field -> int, None: no key) and row count from the build's tuning
    (kept per call shape; a sweep's selection, _crit_tuning.SELECTED, read at every call)."""
    selected = getattr(_crit_tuning, "SELECTED", {}).get(structure)
    return _tuned(structure, None if key is None else tuple(sorted(key.items())), int(rows), selected)


def _launch(kernel, structure, key, rows, call):
    """Launch a Triton kernel of a structure whose knobs follow a row count that is no constant of its kernel (write,
    prefill): call(knobs) gives the launch's (grid, arguments, options). A compiled kernel's first launch compiles the
    shape key's other knob sets too (_crit_tuning.launch), so a later row count compiles nothing: a prompt chunk of
    any length after load launches what load compiled."""
    return _crit_tuning.launch(kernel, structure, key, _knobs(structure, key, rows), call)


def _warps(knob, rule, rows, capability):
    """A tile's warps: the knob's, unless it would make a tile of 64 rows or more four warps (or a multiple) on a GPU
    whose tensor cores take that as warpgroup MMA (another summation order): there the rule's."""
    if not knob or (rows >= 64 and capability[0] in WARPGROUP_MMA and knob % 4 == 0):
        return rule
    return int(knob)


def _check_sliding(sliding, blocks):
    """A sliding window is a whole number of positions, 0 (none) or more, and reads no block lists."""
    sliding = int(sliding or 0)
    if sliding < 0:
        raise ValueError("a sliding window is 0 (none) or a number of positions")
    if sliding and blocks is not None:
        raise ValueError("a sliding window reads windows without block lists")
    return sliding


def _check_sinks(sinks, q):
    """Sink logits are FP32 [heads], contiguous, on q's device."""
    if sinks is not None and (sinks.dtype != torch.float32 or sinks.dim() != 1 or sinks.shape[0] != q.shape[1] or
                              not sinks.is_contiguous() or sinks.device != q.device):
        raise ValueError(f"sinks are contiguous FP32 [{q.shape[1]}] (one a query head) on q's device")


def _width(stored, k_kind):
    """The values a page row holds from its stored width (its last dimension): nvfp4's dim / 2 + dim / 16 bytes hold
    dim values."""
    stored = int(stored)
    if k_kind == PACKED:
        if stored % 9:
            raise ValueError(f"nvfp4 page rows are dim / 2 + dim / 16 bytes (a multiple of 9), not {stored}")
        return stored // 9 * 16
    return stored


def _refuse_packed_flash(k_kind, flash):
    if k_kind == PACKED and flash and flash != "cuda":
        raise ValueError("nvfp4 pages read through the split and fused launches, the Triton prompt chunk (flash False) "
                         "and the CUDA tile (flash \"cuda\"), not the Triton flash structures")


def _check_kind(kind, key_scales):
    if kind not in KINDS:
        raise ValueError(f"page kinds are {', '.join(KINDS)}, not {kind!r}")
    if (KINDS[kind] >= 2) != (key_scales is not None):
        raise ValueError(f"{kind} pages {'take' if KINDS[kind] >= 2 else 'have no'} scales per position and head")
    return KINDS[kind]


# The multiprocessors the order rules count (partitions, the CUDA tile's chunk, a prompt chunk's splits, the merge's
# depth): a definition, the RTX 5090 (170 SMs) the rules were measured on, never this device's count. A column's
# bits follow the rules, so every GPU sums a row in the same order (ROOT-FIXES class A: one order per operation);
# the speed on a GPU of another size is what that order gives it.
ORDER_MULTIPROCESSORS = 170


@functools.lru_cache(maxsize=None)
def _capability(device):
    return torch.cuda.get_device_capability(device), torch.cuda.get_device_properties(device).multi_processor_count


def _hardware_fp8(device):
    return _capability(device)[0] >= (8, 9)


def _codes(pages, kind, device):
    """Pages as the kernels load them: FP8 pages as their bytes (converted by the GPU where it converts E4M3)."""
    if KINDS[kind] in (1, 2):
        return pages.view(torch.uint8)
    return pages


def _dummy(device):
    """A one-float tensor for the pointers a launch does not read (no scales, no tree, no lse)."""
    return _unread.take(device, 1)


def _split_key(head_dim, value_dim, kv_heads, kind):
    if head_dim is None or kv_heads is None:
        return None
    return {"D": int(head_dim), "DV": int(value_dim or head_dim), "HKV": int(kv_heads), "KIND": KINDS[kind]}


def partitions(device, kv_heads, kind, head_dim=None, value_dim=None):
    """The partition count for a cache of `kv_heads` heads of page kind `kind` on `device`: the tuning's (structure
    "split", knob PARTS, by the cache's head widths when given), else the rule for one long row: about one and a half
    programs per SM over converted pages (FP8, INT8), three quarters of one over 16-bit pages, whose pieces carry four
    times the bytes (a power of two within 8..128; measured best at 200K positions with 2, 4 and 8 KV heads of 256 and
    128 on an sm_120 GPU), the SMs ORDER_MULTIPROCESSORS's, whatever the device. A column's bits depend on it, so
    every GPU takes the same count; `device` is kept for callers."""
    key = _split_key(head_dim, value_dim, kv_heads, kind)
    tuned = _knobs("split", key, 1)["PARTS"] if key else 0
    if tuned:
        return int(tuned)
    sms = ORDER_MULTIPROCESSORS
    programs = (3 * sms) // (2 if KINDS[kind] else 4)
    return max(8, min(128, triton.next_power_of_2(max(1, programs // max(1, kv_heads)))))


def piece_size(head_dim, value_dim, kind="bf16", kv_heads=None):
    """Positions per piece for heads of these widths and a page kind: the tuning's (structure "split", knob PIECE, by
    the cache's KV heads when given), else 16,384 head values for 16-bit pages, 8,192 for codes converted in registers
    (FP8, INT8), half that past 256-wide heads (16 positions of 512: one stage within shared memory), within 16..128
    (measured best at 512-, 256- and 128-wide heads on an sm_120 GPU). A column's bits depend on
    it; it follows the cache's geometry and page kind only."""
    key = _split_key(head_dim, value_dim, kv_heads, kind)
    tuned = _knobs("split", key, 1)["PIECE"] if key else 0
    if tuned:
        return int(tuned)
    values = 16384 if KINDS[kind] == 0 else 8192
    if max(head_dim, value_dim) > 256:
        values //= 2   # 16 positions of a 512-wide head: one stage of its keys and values within shared memory
    return max(16, min(128, values // max(head_dim, value_dim)))


ROUND_SLOTS_BLOCK = 256


def round_slots(capacity, tables, slots, positions, page, dump, rows=None):
    """The KV slots of `positions` ([n], any integer dtype, contiguous) of the sequences bound to round slots, in one
    launch: [n] int64, page * tables[s][position // page] + position % page where 0 <= position < capacity[s], else
    dump * page (the dump page's first slot, which no sequence reads). s is slots[i] ([n]), or with rows ([n]) the
    round slot of each position's row, slots[rows[i]]. slots (rows, where given) may instead hold one entry a group of
    consecutive positions (m entries, n a multiple of m: a row's positions together), position i taking entry
    i // (n / m), so no caller repeats them. capacity [round slots] and tables [round slots][table pages] (any integer
    dtypes; the tables' rows of any stride). The bits of attention-state's torch form."""
    n = positions.numel()
    out = torch.empty(n, dtype=torch.int64, device=positions.device)
    if n == 0:
        return out
    positions, slots = positions.reshape(-1).contiguous(), slots.reshape(-1).contiguous()
    if rows is not None:
        rows = rows.reshape(-1).contiguous()
    entries = (slots if rows is None else rows).numel()
    if entries == 0 or n % entries:
        raise ValueError(f"{n} positions take {'rows' if rows is not None else 'slots'} of a whole number of "
                         f"positions each, not {entries} entries")
    if tables.stride(-1) != 1:
        tables = tables.contiguous()
    grid = (triton.cdiv(n, ROUND_SLOTS_BLOCK),)
    _kernels._round_slots_kernel[grid](capacity, tables, slots, slots if rows is None else rows, positions, out, n,
                                       n // entries, tables.shape[1], tables.stride(0), int(page), int(dump) * int(page),
                                       HAS_ROWS=rows is not None, BLOCK=ROUND_SLOTS_BLOCK, num_warps=4,
                                       **_dependent(positions.device))
    return out


def write(keys, values, slots, key_pages, value_pages, kind, key_scales=None, value_scales=None,
          multipliers=(1.0, 1.0)):
    """A step's keys [tokens][kv_heads][dim] and values [tokens][kv_heads][value_dim] (any float dtype) into their
    slots ([tokens] int64; a slot below 0 is skipped) of one layer's pages (any view whose storage is [slots][kv_heads]
    [dim]), encoded for the page kind (multipliers: an "fp8" layer's key and value multipliers, codes = x / multiplier
    clamped to +-448; the scales of "fp8:row" and "int8" pages are written beside their codes), in one launch.
    values and value_pages None: keys only (a cache of keys alone, an indexer's). keys and key_pages None: values only
    (a layer whose keys are derived from its values on read: attend's and prefill's derive=), at the value multiplier."""
    if keys is None:
        if values is None:
            raise ValueError("write takes keys, values or both")
        return write(values, None, slots, value_pages, None, kind, value_scales, None,
                     multipliers=(multipliers[1], multipliers[1]))
    k_kind = _check_kind(kind, key_scales)
    T, hkv, d = keys.shape
    if k_kind == PACKED and (d % 16 or (values is not None and values.shape[-1] % 16)):
        raise ValueError("nvfp4 pages hold rows of a multiple of 16 values")
    if T == 0:
        return
    if keys.stride(-1) != 1:
        keys = keys.contiguous()
    heads = 2 * hkv
    if values is None:
        values, value_pages, value_scales, heads = keys, key_pages, key_scales, hkv
    elif values.stride(-1) != 1:
        values = values.contiguous()
    dv = values.shape[-1]
    kp, vp = key_pages, value_pages
    if k_kind in (1, 2):
        kp, vp = kp.view(torch.uint8), vp.view(torch.uint8)
    ks = key_scales if key_scales is not None else _dummy(keys.device)
    vs = value_scales if value_scales is not None else ks
    bd = triton.next_power_of_2(max(d, dv))
    args = (keys, values, slots, kp, vp, ks, vs, keys.stride(0), keys.stride(1), values.stride(0), values.stride(1),
            float(multipliers[0]), float(multipliers[1]))
    _launch(_kernels._write_kernel, "write", {"D": d, "DV": dv, "HKV": hkv, "KIND": k_kind}, T, lambda tuned: (
        (T, heads), args, dict(HKV=hkv, D=d, DV=dv, BD=bd, KIND=k_kind,
                               num_warps=tuned["WARPS"] or (1 if bd <= 128 else 2), **_dependent(keys.device))))


MAX_WIDTH = 512                  # the widest head the split, fused, sparse and Triton prompt launches take


def head_chunk(head_dim, value_dim):
    """The width of the chunks a split, fused or sparse launch takes a head in (each a chained dot and one of four
    accumulators), 0 for widths those launches do not take: 64, or the narrower head's width below it, up to 256-wide
    heads (their bits as before); past 256 a quarter of the wider head, so a 512-wide head takes four chunks of 128.
    Both widths powers of two of 16 to MAX_WIDTH, the wider within four chunks, a chunk within the narrower."""
    d, dv = int(head_dim), int(value_dim)
    if not (_pow2(d) and _pow2(dv) and 16 <= min(d, dv) and max(d, dv) <= MAX_WIDTH):
        return 0
    chunk = min(64, d, dv) if max(d, dv) <= 256 else max(d, dv) // 4
    return chunk if chunk <= min(d, dv) and max(d, dv) <= 4 * chunk else 0


WIDE_WARPS, WIDE_VSPLIT = 4, 4   # a window launch over heads wider than 256: four warps, one stage, and a fused
                                 # launch's value columns over four programs (one 128-wide chunk each); measured on an
                                 # RTX 5090 at 64 query heads of 512 (README, Heads wider than 256)


NARROW_ROWS = 32                 # rows of the tiles every GPU multiplies with mma.sync
WARPS, STAGES = 2, 3             # a tile of up to 32 rows
WIDE_ROWS, WIDE_WARPS, WIDE_STAGES = 64, 4, 4   # a 64-row tile, where four warps over it stay mma.sync
WARPGROUP_MMA = (9, 10, 11)      # major capabilities whose tensor cores take four warps over 64 rows as warpgroup MMA
FUSED_WARPS = 4                  # a fused launch's tile in four warps (two output sets),
FUSED_VSPLIT = 2                 # its value columns over two programs past 128 (no spills at 64 rows of 256-wide heads)


def tile_for(columns, group, capability, fused=False):
    """(rows, warps, stages) of a window launch's query tile, for `columns` columns over KV heads serving `group` query
    heads each on a GPU of `capability` (major, minor): the smallest power of two of 16 rows or more holding the
    columns' query rows, up to 32, in two warps; past 32 rows a 64-row tile in four warps (each piece's keys and values
    read once for its columns), except on GPUs whose tensor cores take four warps over 64 rows as warpgroup MMA (sm_90's
    wgmma, sm_100's and sm_110's tcgen05: another summation order), which read such windows in 32-row tiles; past 32
    heads a group, one column a tile of its power of two rows in two warps. So on each GPU every tile is multiplied with
    mma.sync, one instruction shape and summation order whatever the tile, and a column's bits are the same alone and
    in any window (the tests compile each choice for sm_80, sm_90, sm_100, sm_110 and sm_120 and check). Measured on
    one sm_120 GPU (an RTX 5090): 64 rows in four warps read windows of more than 32 query rows fastest there. A fused
    launch (its programs hold a partition's output and the folded one, each over half the value columns) takes the
    same rows in four warps."""
    if group > NARROW_ROWS:
        return triton.next_power_of_2(group), FUSED_WARPS if fused else WARPS, STAGES
    rows = columns * group
    if fused:
        if rows <= NARROW_ROWS or capability[0] in WARPGROUP_MMA:
            return max(16, triton.next_power_of_2(min(rows, NARROW_ROWS))), FUSED_WARPS, STAGES
        return WIDE_ROWS, FUSED_WARPS, STAGES
    if rows <= NARROW_ROWS or capability[0] in WARPGROUP_MMA:
        return max(16, triton.next_power_of_2(min(rows, NARROW_ROWS))), WARPS, STAGES
    return WIDE_ROWS, WIDE_WARPS, WIDE_STAGES


def workspace_floats(tokens, heads, partitions, value_dim):
    """FP32 floats of the partials a launch needs for `tokens` partial rows (attend's workspace): R x columns rows,
    or with offsets the rows' tokens packed."""
    return tokens * heads * partitions * (value_dim + 2)


def _workspace(device, tokens, heads, parts, dv, given=None):
    """Partials for tokens x heads x parts: outputs, maxima and sums, in `given` (one FP32 tensor of
    workspace_floats or more) or in the module's."""
    need, floats = tokens * heads * parts, workspace_floats(tokens, heads, parts, dv)
    if given is None:
        given = _partials.take(device, floats)
    elif given.dtype != torch.float32 or given.numel() < floats:
        raise ValueError(f"attend's workspace holds {given.numel()} floats; this launch needs {floats} "
                         "(workspace_floats)")
    return given[:need * dv], given[need * dv:need * (dv + 1)], given[need * (dv + 1):floats]


def attend(q, key_pages, value_pages, kind, tables, rows, starts, firsts, columns, page, *, counts=None,
           offsets=None, tokens=None, key_scales=None, value_scales=None, multipliers=(1.0, 1.0), scale=None,
           partitions=None, parents=None, blocks=None, block_size=None, out=None, lse=None, workspace=None, piece=None,
           fused=False, fresh=None, vsplit=None, tile=None, num_warps=None, num_stages=None, maxnreg=None,
           flash=False, chunk=None, ramp=None, sinks=None, sliding=0, derive=None, bias=None, gate=None,
           visible=False, regs=None):
    """Decode and verify windows over paged KV (see the module's description).

    q [tokens][heads][dim] BF16 or FP16 (FP16 for "fp16" pages); key_pages/value_pages one layer's pages, key_scales/
    value_scales their scales for "fp8:row" and "int8"; tables [S][width] int32 page tables; rows [R] the table row of
    each batch row; starts [R] int32 its first token in q; firsts [R] int64 its column 0's position; counts [R] int32
    its columns (None: `columns` each; more than `columns` read as `columns`); columns the widest row (<= MAX_COLUMNS),
    a Python int. offsets [R] int32 and tokens: each row's first partial row (its tokens' rank among the launch's,
    nondecreasing, rows' counts apart at least) and the partial rows the launch takes from offsets[0] on (at most
    R x columns), so the partials follow the launch's tokens; without them row r's partials are rows r x columns ...
    parents [tokens] (or a view of them) each token's parent column, -1 for none; blocks [tokens][k] int32 KV block ids
    and block_size. Writes out [tokens][heads][value_dim] (q's dtype; a new tensor each call when not given) at the
    rows' tokens, and lse [tokens][heads] FP32 (natural log of each row's softmax sum over its scaled scores) when
    given; returns out. workspace: an FP32 tensor of workspace_floats(partial rows, heads, partitions, value_dim) or
    more for the partials (default: one the module keeps per device, grown outside a capture). piece: positions per
    piece (default piece_size). fused: each program reads every partition of its columns in turn and folds
    them as the merge does, writing the output itself: the same bits as the split launch, no workspace (a prompt
    chunk's rows, whose partials would not fit; no block lists). fresh: (keys [N][kv_heads][dim], values
    [N][kv_heads][value_dim] in q's dtype, shift, first): each row's positions from first on read from those rows
    instead of the pages (row = position - shift; a prompt chunk's own keys and values as the projections gave them),
    shift and first int64 tensors of one element a row, or of one element for every row (a captured chunk's, on the
    device). vsplit: a fused launch's programs per tile, each holding a part of the value columns (default
    FUSED_VSPLIT past 128 value columns, else 1: fewer registers, each recomputing the scores; the same bits). tile,
    num_warps, num_stages, maxnreg: another launch configuration than tile_for()'s (a measurement's), regs a block-sparse
    launch's REGS knob (a measurement's: its tuning's otherwise),
    whose columns keep their bits only where the GPU multiplies it with mma.sync too.

    flash: the flash structures instead (structures "flash-window" and "flash-fused", _flash.py): a row's keys in
    contiguous splits of `chunk` positions (default flash_chunk(): one per cache, the bits depend on it), its columns
    times the KV head's query heads packed into tiles of up to 128 rows, the splits merged (or with fused folded in
    the program) by their states in split order; another reduction than the split launch's (its own one: a column's
    bits are the same alone and in any window of a flash launch over the cache, fused or not). partitions, piece and
    block lists do not apply (blocks: the split launch); its workspace takes flash_parts() splits a partial row.
    flash "cuda": the CUDA flash tile (cuda_window.cu), its splits cuda_chunk()'s positions with the cache's ramp
    (cuda_ramp(), or `ramp` (R, K)); its workspace takes cuda_parts() splits a partial row.

    sinks: FP32 [heads], each query head's sink logit (natural log, in the scaled scores' units; -inf: none): one more
    position in every row's softmax that carries no value, out = sum p v / (sum p + e^sink), folded into each row's
    final state after its partials (the same steps in a split launch's merge and a fused launch); lse counts it.

    sliding: a sliding window (positions a token sees, its own included: position - sliding < n <= position; 0 for
    all), on every structure but block lists; the pieces, blocks and splits below a tile's window are skipped, which
    changes no bit, so a window over a long cache reads only the window's positions.

    derive: a Derive (or the tuple (weight, eps, freqs, rotary_dim)): the keys derived from the value pages on read (the
    module's "Derived keys"); key_pages and key_scales None (or the value ones), fresh (None, values, shift, first) or
    with keys that are ignored, keys and values of one width; on the split and fused launches without block lists.

    bias: FP32 [tokens][heads][extent], each token's score added (after the scale) for the positions 0 .. extent - 1
    behind its own (d = its position - the key's; nothing further back): a relative-position bias the token computes
    for itself; on the split and fused launches without block lists (not the flash structures).

    gate: [tokens][heads][value_dim] (the token rows of q, unit stride in a head's row, 16-bit or FP32), each head's
    output gate: out = out * sigmoid(gate) on the output as rounded to its dtype (the module's Output gates), in the
    merge's launch on the split launch and block lists, in a launch of its own (sigmoid_gate) on the others.

    visible: every column of a row sees the whole row, up to firsts + count - 1 (a draft block that attends to itself
    in both directions over the cache before it: SoloSpec's draft pass), on flash "cuda" without block lists, trees,
    fresh rows or a sliding window; each column's bits are those of the same column read alone with that reach."""
    if visible and (flash != "cuda" or blocks is not None or parents is not None or fresh is not None or sliding or
                    derive is not None or bias is not None):
        raise ValueError("visible= reads windows through flash \"cuda\", without block lists, trees, fresh rows, a "
                         "sliding window, derived keys or a bias")
    if gate is not None:
        _check_gate(gate, q.shape[0], q.shape[1], _width(value_pages.shape[-1], KINDS.get(kind, 0)), q.device)
        if fused or (flash and blocks is None):
            out = attend(q, key_pages, value_pages, kind, tables, rows, starts, firsts, columns, page, counts=counts,
                         offsets=offsets, tokens=tokens, key_scales=key_scales, value_scales=value_scales,
                         multipliers=multipliers, scale=scale, partitions=partitions, parents=parents, blocks=blocks,
                         block_size=block_size, out=out, lse=lse, workspace=workspace, piece=piece, fused=fused,
                         fresh=fresh, vsplit=vsplit, tile=tile, num_warps=num_warps, num_stages=num_stages,
                         maxnreg=maxnreg, flash=flash, chunk=chunk, ramp=ramp, sinks=sinks, sliding=sliding,
                         derive=derive, bias=bias, visible=visible)
            return sigmoid_gate(out, gate)
    if derive is not None:
        _refuse_flash_derive(derive, flash)
        if blocks is not None:
            raise ValueError("derive= reads windows without block lists")
        if key_pages is not None and key_pages is not value_pages:
            raise ValueError("derive= reads the value pages as keys too: key_pages None")
        key_pages, key_scales = value_pages, value_scales
        if fresh is not None:
            fresh = (fresh[1],) + tuple(fresh[1:])
    k_kind = _check_kind(kind, key_scales)
    T, hq, d = q.shape
    _check_sinks(sinks, q)
    if bias is not None:
        if bias.dtype != torch.float32 or bias.dim() != 3 or tuple(bias.shape[:2]) != (T, hq) or \
                not bias.is_contiguous() or bias.device != q.device or not bias.shape[2]:
            raise ValueError(f"bias is contiguous FP32 [{T}][{hq}][extent] on q's device")
        if blocks is not None or flash:
            raise ValueError("a bias reads the split and fused launches, without block lists or flash structures")
    sliding = _check_sliding(sliding, blocks)
    _refuse_packed_flash(k_kind, flash)
    hkv, dv = key_pages.shape[-2], _width(value_pages.shape[-1], k_kind)
    R = int(starts.shape[0])
    if flash == "cuda" and blocks is None:
        return _attend_cuda(q, key_pages, value_pages, kind, k_kind, tables, rows, starts, firsts, columns, page,
                            counts, offsets, tokens, key_scales, value_scales, multipliers, scale, parents, out, lse,
                            workspace, fused, fresh, vsplit, chunk, num_warps, num_stages, ramp, sinks, sliding,
                            visible=visible)
    if flash and blocks is None:
        return _attend_flash(q, key_pages, value_pages, kind, k_kind, tables, rows, starts, firsts, columns, page,
                             counts, offsets, tokens, key_scales, value_scales, multipliers, scale, parents, out, lse,
                             workspace, fused, fresh, vsplit, chunk, tile, num_warps, num_stages, sinks, sliding)
    if hq % hkv or not 1 <= columns <= MAX_COLUMNS or R == 0:
        raise ValueError("query heads a multiple of the KV heads, 1..64 columns a row, one row or more")
    if q.stride(-1) != 1:
        raise ValueError("q's last dimension is contiguous")
    dc = head_chunk(d, dv)
    if not dc:
        raise ValueError(f"head dims are powers of two of 16 to {MAX_WIDTH}, the wider within four chunks of the "
                         "narrower's width (at most 64 up to 256-wide heads)")
    if (offsets is None) != (tokens is None):
        raise ValueError("offsets come with the partial rows they take (tokens)")
    partial_rows = R * columns if offsets is None else int(tokens)
    g = hq // hkv
    device = q.device
    derived, has_weight = (None, False) if derive is None else _derived(derive, d, device)
    if derived is not None and d != dv:
        raise ValueError("derive= reads one row as key and value: one head width")
    parts = int(partitions or globals()["partitions"](device, hkv, kind, d, dv))
    scale = float(scale if scale is not None else d ** -0.5)
    if fused and blocks is not None:
        raise ValueError("a fused launch reads windows without block lists")
    if fused:
        po = pm = pl = _dummy(device)
    else:
        po, pm, pl = _workspace(device, partial_rows, hq, parts, dv, workspace)
    out = torch.empty(T, hq, dv, dtype=q.dtype, device=device) if out is None else out
    kp, vp = _codes(key_pages, kind, device), _codes(value_pages, kind, device)
    ks = key_scales if key_scales is not None else _dummy(device)
    vs = value_scales if value_scales is not None else ks
    k_mult = float(multipliers[0])
    if derived is not None:   # the tables in the keys' scale pointer, eps in their multiplier: neither read otherwise
        ks, k_mult = derived.table, derived.eps
    tree = parents is not None
    par = parents.reshape(-1) if tree else starts
    count_ptr = counts if counts is not None else starts
    off_ptr = offsets if offsets is not None else starts
    launch = {"maxnreg": int(maxnreg)} if maxnreg else {}
    piece = int(piece or piece_size(d, dv, kind, hkv))
    capability = _capability(device)[0]
    key = {"D": d, "DV": dv, "HQ": hq, "HKV": hkv, "PAGE": int(page), "KIND": k_kind}
    bm, warps, stages = tile_for(columns, g, capability, fused)
    if tile:
        bm = max(16, triton.next_power_of_2(max(int(tile), g)))
    if max(d, dv) > 256:
        warps, stages = max(warps, WIDE_WARPS), 1
    if blocks is None:
        tuned = _knobs("fused" if fused else "window", key, columns)
        warps, stages = _warps(tuned["WARPS"], warps, bm, capability), tuned["STAGES"] or stages
    warps, stages = num_warps or warps, num_stages or stages
    if derived is not None and not num_stages:
        stages = 1   # a derived piece holds its rows, their partners and two key parts: one stage (speed only)
    if bias is not None and not num_stages:
        stages = 1   # a piece's bias rows beside its keys and values: one stage keeps every tile within shared memory
    common = dict(HQ=hq, HKV=hkv, G=g, D=d, DV=dv, PIECE=piece, PAGE=page, KIND=k_kind,
                  HW_FP8=_hardware_fp8(device), TREE=tree, COUNTS=counts is not None, OFFSETS=offsets is not None,
                  DC=dc)
    if blocks is None:
        if fresh is not None:
            fk, fv, fshift, ffirst = fresh
            if fk.shape[1:] != (hkv, d) or fv.shape[1:] != (hkv, dv) or fk.stride(-1) != 1 or fv.stride(-1) != 1 or \
                    fk.stride(1) != d or fv.stride(1) != dv or fshift.numel() != ffirst.numel() or \
                    fshift.numel() not in (1, R):
                raise ValueError(f"fresh rows are [N][{hkv}][dim] each, head rows contiguous, with one shift and first "
                                 "a row or one for every row")
            fstride = 0 if fshift.numel() == 1 else 1
        else:
            fk = fv = q
            fshift = ffirst = firsts
            fstride = 0
        cpt = bm // g
        split = 1
        if fused:
            split = int(vsplit or tuned["VSPLIT"] or (WIDE_VSPLIT if dv > 256 else FUSED_VSPLIT if dv > 128 else 1))
            while split > 1 and (dv // split) % dc:
                split //= 2
        grid = (triton.cdiv(columns, cpt), split if fused else parts, R * hkv)
        _kernels._window_kernel[grid](q, kp, vp, ks, vs, tables, rows, starts, count_ptr, firsts, par, off_ptr, po, pm, pl,
                     out, lse if lse is not None else ks, fk, fv, fshift, ffirst, sinks if sinks is not None else ks,
                     q.stride(0), q.stride(1), out.stride(0), out.stride(1), fk.stride(0), fv.stride(0), fstride,
                     tables.stride(0), tables.shape[1], parts, scale, k_mult, float(multipliers[1]),
                     columns, sliding, bias if bias is not None else ks, int(bias.shape[2]) if bias is not None else 1,
                     COLS=columns, CPT=cpt, BLOCK_M=bm, num_warps=warps, num_stages=stages,
                     FUSED=bool(fused), LSE=bool(fused) and lse is not None, FRESH=fresh is not None, DVP=dv // split,
                     SINKS=bool(fused) and sinks is not None, BIAS=bias is not None, **common, **launch,
                     **({} if derived is None else dict(DERIVE=True, DW=has_weight, ROT=derived.rotary_dim)))
        if fused:
            return out
        fixed = 0
    else:
        if not block_size or block_size < 1:
            raise ValueError("block-sparse attention takes the blocks' size in positions")
        if blocks.stride(-1) != 1:
            blocks = blocks.contiguous()
        k = int(blocks.shape[-1])
        bm = max(16, triton.next_power_of_2(g))   # one token's query heads a program
        tuned = _knobs("sparse", key, R * columns)
        rule = (WIDE_WARPS, 1) if max(d, dv) > 256 else (WARPS, STAGES)
        warps = num_warps or _warps(tuned["WARPS"], rule[0], bm, capability)
        stages = num_stages or tuned["STAGES"] or rule[1]
        regs = int(tuned["REGS"] if regs is None else regs)
        grid = (parts, hkv, R * columns)
        _kernels._sparse_kernel[grid](q, kp, vp, ks, vs, tables, rows, starts, count_ptr, firsts, par, off_ptr,
                                      blocks, blocks.stride(0), k, int(block_size), po, pm, pl, q.stride(0),
                                      q.stride(1), tables.stride(0), tables.shape[1], parts, scale,
                                      float(multipliers[0]), float(multipliers[1]), columns, COLS=columns,
                                      BLOCK_M=bm, num_warps=warps, num_stages=stages, REGS=regs,
                                      LIST=max(16, min(1024, triton.next_power_of_2(k))), **common,
                                      **_dependent(q.device))
        fixed = triton.cdiv(k * int(block_size), piece)
    block_p = triton.next_power_of_2(parts)
    merge = _knobs("merge", key, columns)
    _kernels._merge_kernel[(columns, hq, R)](po, pm, pl, out, lse if lse is not None else pm, starts, count_ptr,
                                             firsts, off_ptr, sinks if sinks is not None else pm, parts, fixed,
                                             out.stride(0), out.stride(1), columns,
                                             gate if gate is not None else out,
                                             gate.stride(0) if gate is not None else 0,
                                             gate.stride(1) if gate is not None else 0,
                                             COLS=columns, HQ=hq, DV=dv,
                                             PIECE=piece, COUNTS=counts is not None, OFFSETS=offsets is not None,
                                             LSE=lse is not None, BLOCK_P=block_p,
                                             CHUNK_P=min(merge["CHUNK"], block_p), num_warps=merge["WARPS"],
                                             SINKS=sinks is not None, GATE=gate is not None, **_dependent(q.device))
    return out


def _check_gate(gate, tokens, heads, value_dim, device):
    if not isinstance(gate, torch.Tensor) or tuple(gate.shape) != (tokens, heads, value_dim) or gate.stride(-1) != 1 \
            or gate.device != device or gate.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"a gate is [{tokens}][{heads}][{value_dim}] (16-bit or FP32) on the queries' device, unit "
                         "stride in a head's row")


def sigmoid_gate(out, gate):
    """out [tokens][heads][value_dim] (BF16, FP16 or FP32, unit stride in a head's row) times sigmoid(gate) in place
    and returned: the module's Output gates in a launch of its own (_gate_kernel), fused-norms' sigmoid_mul's bits
    with out's dtype as its out_dtype."""
    if out.dim() != 3 or out.stride(-1) != 1 or out.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("out is [tokens][heads][value_dim], 16-bit or FP32, unit stride in a head's row")
    _check_gate(gate, out.shape[0], out.shape[1], out.shape[2], out.device)
    if out.shape[2] & (out.shape[2] - 1):
        raise ValueError("a gated output's rows are a power of two wide")
    if out.shape[0] and out.shape[1]:
        _kernels._gate_kernel[(out.shape[0], out.shape[1])](out, gate, out.stride(0), out.stride(1), gate.stride(0),
                                                           gate.stride(1), HQ=out.shape[1], DV=out.shape[2],
                                                           **_dependent(out.device))
    return out


# -- the flash structures ----------------------------------------------------------------------------------------------
FLASH_CHUNK = 1024        # positions a split of a flash launch over a cache (flash_chunk's rule)
FLASH_WARPGROUP_TILE = (64, 4)   # the one flash tile on GPUs with warpgroup MMA (one instruction for every launch)


def _flash_key(d, dv, hq, hkv, page, k_kind):
    return {"D": int(d), "DV": int(dv), "HQ": int(hq), "HKV": int(hkv), "PAGE": int(page), "KIND": int(k_kind)}


def _flash_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind):
    return _knobs("flash-window", _flash_key(head_dim, value_dim, heads, kv_heads, page, KINDS[kind]), 1)


def flash_block(head_dim, value_dim, heads, kv_heads, page, kind="bf16"):
    """Positions a step of a flash launch's online softmax over a cache of this geometry: the tuning's (structure
    "flash-window", knob BLOCK_N, an order knob), else 32."""
    tuned = _flash_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind)["BLOCK_N"]
    return int(tuned) if tuned else 32


def flash_chunk(head_dim, value_dim, heads, kv_heads, page, kind="bf16"):
    """Positions a split of every flash launch over a cache of this geometry (decode, verify windows, fused prompt
    rows): the tuning's (structure "flash-window", knob CHUNK, an order knob), else FLASH_CHUNK; a multiple of the
    block (flash_block). A column's bits depend on it, on the block and on the tile (flash_tile): keep one of each for
    every launch whose results must agree."""
    tuned = _flash_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind)["CHUNK"]
    block = flash_block(head_dim, value_dim, heads, kv_heads, page, kind)
    found = int(tuned) if tuned else FLASH_CHUNK
    return max(block, found // block * block)


def flash_parts(positions, chunk):
    """Splits a flash launch's partial row takes over page tables holding `positions` positions a row."""
    return max(1, -(-int(positions) // int(chunk)))


def flash_tile(head_dim, value_dim, heads, kv_heads, page, kind, capability):
    """(rows, warps) of the query tile of every flash window launch over a cache of this geometry on a GPU of
    `capability`: the tuning's (structure "flash-window", knobs ROWS and WARPS, order knobs), else 32 rows in four
    warps (two along the rows, two along the value columns: the accumulators fit the registers); on GPUs whose
    tensor cores take four warps over 64 rows as warpgroup MMA (sm_90, sm_100, sm_110) FLASH_WARPGROUP_TILE. A row's
    sum is the tile layout's reduction, the same for every row of every tile of one shape, and mma.sync products do not
    depend on the rows beside them: one tile per cache keeps a column's bits the same alone and in any window."""
    if capability[0] in WARPGROUP_MMA:
        return FLASH_WARPGROUP_TILE
    tuned = _flash_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind)
    return int(tuned["ROWS"]) or 32, int(tuned["WARPS"]) or 4


def _flash_fresh(fresh, R, hkv, d, dv):
    fk, fv, fshift, ffirst = fresh
    if fk.shape[1:] != (hkv, d) or fv.shape[1:] != (hkv, dv) or fk.stride(-1) != 1 or fv.stride(-1) != 1 or \
            fk.stride(1) != d or fv.stride(1) != dv or fshift.numel() != ffirst.numel() or fshift.numel() not in (1, R):
        raise ValueError(f"fresh rows are [N][{hkv}][dim] each, head rows contiguous, with one shift and first a row or "
                         "one for every row")
    return fk, fv, fshift, ffirst, 0 if fshift.numel() == 1 else 1


def _pow2(n):
    return n > 0 and n & (n - 1) == 0


def _attend_flash(q, key_pages, value_pages, kind, k_kind, tables, rows, starts, firsts, columns, page, counts, offsets,
                  tokens, key_scales, value_scales, multipliers, scale, parents, out, lse, workspace, fused, fresh,
                  vsplit, chunk, tile, num_warps, num_stages, sinks=None, sliding=0):
    """attend(..., flash=True): windows through the flash kernel (split launch and merge, or fused)."""
    T, hq, d = q.shape
    hkv, dv = key_pages.shape[-2], value_pages.shape[-1]
    R = int(starts.shape[0])
    if hq % hkv or not 1 <= columns <= MAX_COLUMNS or R == 0 or q.stride(-1) != 1:
        raise ValueError("query heads a multiple of the KV heads, 1..64 columns a row, one row or more, q's last "
                         "dimension contiguous")
    if (offsets is None) != (tokens is None):
        raise ValueError("offsets come with the partial rows they take (tokens)")
    if d > 256 or dv > 256 or not (_pow2(d) and _pow2(dv)) or min(d, dv) < 16:
        raise ValueError("flash launches take head dims that are powers of two of 16 to 256")
    g = hq // hkv
    device = q.device
    scale = float(scale if scale is not None else d ** -0.5)
    key = _flash_key(d, dv, hq, hkv, page, k_kind)
    block_n = flash_block(d, dv, hq, hkv, page, kind)
    chunk = int(chunk or flash_chunk(d, dv, hq, hkv, page, kind))
    if chunk % block_n:
        raise ValueError(f"a flash split ({chunk} positions) is a multiple of the block ({block_n})")
    bm, warps = flash_tile(d, dv, hq, hkv, page, kind, _capability(device)[0])
    bm, warps = int(tile or bm), int(num_warps or warps)
    tuned = _knobs("flash-fused" if fused else "flash-window", key, columns)
    stages = int(num_stages or tuned["STAGES"] or (1 if max(d, dv) > 128 else 2))
    parts = flash_parts(tables.shape[1] * page, chunk)
    partial_rows = R * columns if offsets is None else int(tokens)
    if fused:
        po = pm = pl = _dummy(device)
        split = int(vsplit or tuned["VSPLIT"] or (2 if dv >= 128 else 1))
        while split > 1 and ((dv // split) < 16 or dv % split):
            split //= 2
    else:
        po, pm, pl = _workspace(device, partial_rows, hq, parts, dv, workspace)
        split = 1
    out = torch.empty(T, hq, dv, dtype=q.dtype, device=device) if out is None else out
    kp, vp = _codes(key_pages, kind, device), _codes(value_pages, kind, device)
    ks = key_scales if key_scales is not None else _dummy(device)
    vs = value_scales if value_scales is not None else ks
    tree = parents is not None
    par = parents.reshape(-1) if tree else starts
    count_ptr = counts if counts is not None else starts
    off_ptr = offsets if offsets is not None else starts
    if fresh is not None:
        fk, fv, fshift, ffirst, fstride = _flash_fresh(fresh, R, hkv, d, dv)
    else:
        fk = fv = q
        fshift = ffirst = firsts
        fstride = 0
    grid = (triton.cdiv(columns * g, bm), split if fused else parts, R * hkv)
    _flash._flash_kernel[grid](
        q, kp, vp, ks, vs, tables, rows, starts, count_ptr, firsts, par, off_ptr, po, pm, pl, out,
        lse if lse is not None else ks, fk, fv, fshift, ffirst, sinks if sinks is not None else ks, q.stride(0),
        q.stride(1), out.stride(0), out.stride(1), fk.stride(0), fv.stride(0), fstride, tables.stride(0),
        tables.shape[1], parts, chunk,
        scale * attention_softmax.LOG2E, float(multipliers[0]), float(multipliers[1]), columns, 0, 0, sliding,
        HQ=hq, HKV=hkv, G=g, D=d, DV=dv, DVP=dv // split, BLOCK_M=bm, BLOCK_N=block_n, PAGE=page, KIND=k_kind,
        HW_FP8=_hardware_fp8(device), TREE=tree, TREE_COLS=columns if tree else 1, COUNTS=counts is not None,
        OFFSETS=offsets is not None, FUSED=bool(fused), ONE_SPLIT=False, LSE=lse is not None, FRESH=fresh is not None,
        ONE_ROW=False, POS_T=False, FIRST_T=False, DEV_CHUNK=False, INT8_QK=False, SKIP=False,
        SINKS=sinks is not None, num_warps=warps, num_stages=stages)
    if fused:
        return out
    merge = _knobs("merge", {"D": d, "DV": dv, "HQ": hq, "HKV": hkv, "PAGE": int(page), "KIND": k_kind}, columns)
    _flash._flash_merge_kernel[(columns, hq, R)](
        po, pm, pl, out, lse if lse is not None else pm, starts, count_ptr, firsts, off_ptr,
        sinks if sinks is not None else pm, parts, chunk, columns, 0, out.stride(0), out.stride(1), HQ=hq, DV=dv,
        BLOCK_N=block_n, COUNTS=counts is not None, OFFSETS=offsets is not None, LSE=lse is not None, ONE_ROW=False,
        POS_T=False, DEV_CHUNK=False, CHUNK_P=min(merge["CHUNK"], triton.next_power_of_2(parts)),
        num_warps=merge["WARPS"], SINKS=sinks is not None)
    return out


def _prefill_flash(q, kp, vp, kind, k_kind, table, position, page, ks, vs, multipliers, scale, out, lse, int8_qk,
                   fresh, first, sinks=None, sliding=0):
    """prefill(..., flash=True): the chunk as one row of T columns through the flash kernel, its positions split on
    the device over SPLITS programs a tile (merged), or with one split read in one range and written directly."""
    T, hq, d = q.shape
    hkv = kp.shape[-2]
    g = hq // hkv
    device = q.device
    if d > 256 or not _pow2(d) or d < 16:
        raise ValueError("flash launches take head dims that are powers of two of 16 to 256")
    tuned = _knobs("flash-prefill", {"D": d, "HQ": hq, "HKV": hkv, "PAGE": int(page), "KIND": k_kind,
                                     "INT8": int(bool(int8_qk))}, T)
    capability, sms = _capability(device)[0], ORDER_MULTIPROCESSORS
    bm = int(tuned["BLOCK_M"]) or 32
    block_n = int(tuned["BLOCK_N"]) or 32
    warps = int(tuned["WARPS"]) or 4
    stages = int(tuned["STAGES"]) or (1 if d > 128 else 2)
    if capability[0] in WARPGROUP_MMA:
        bm, warps = FLASH_WARPGROUP_TILE
    tiles = triton.cdiv(T * g, bm)
    splits = int(tuned["SPLITS"])
    if not splits:
        # About two programs an SM: the chunk's tiles times its KV heads, split while they are fewer.
        splits = max(1, min(64, (2 * sms) // max(1, tiles * hkv)))
    on_device = torch.is_tensor(position)
    first_t = torch.is_tensor(first)
    one = splits == 1
    if one:
        po = pm = pl = _dummy(device)
    else:
        po, pm, pl = _workspace(device, T, hq, splits, d)
    if fresh is not None:
        fk, fv = fresh[:2]
    else:
        fk = fv = q
    pos = table if not on_device else position
    qk = float(scale if scale is not None else d ** -0.5) * attention_softmax.LOG2E
    _flash._flash_kernel[(tiles, 1 if one else splits, hkv)](
        q, kp, vp, ks, vs, table, table, table, table, pos, table, table, po, pm, pl, out,
        lse if lse is not None else ks, fk, fv, table, first if first_t else table,
        sinks if sinks is not None else ks, q.stride(0), q.stride(1),
        out.stride(0), out.stride(1), fk.stride(0), fv.stride(0), 0, 0, table.shape[0], splits, 0, qk,
        float(multipliers[0]), float(multipliers[1]), T, 0 if on_device else int(position),
        0 if first_t else int(first), sliding,
        HQ=hq, HKV=hkv, G=g, D=d, DV=d, DVP=d, BLOCK_M=bm, BLOCK_N=block_n, PAGE=page, KIND=k_kind,
        HW_FP8=_hardware_fp8(device), TREE=False, TREE_COLS=1, COUNTS=False, OFFSETS=False, FUSED=False,
        ONE_SPLIT=one, LSE=lse is not None, FRESH=fresh is not None, ONE_ROW=True, POS_T=on_device, FIRST_T=first_t,
        DEV_CHUNK=True, INT8_QK=bool(int8_qk), SKIP=True, SINKS=sinks is not None, num_warps=warps,
        num_stages=stages)
    if not one:
        _flash._flash_merge_kernel[(T, hq, 1)](
            po, pm, pl, out, lse if lse is not None else pm, table, table, pos, table,
            sinks if sinks is not None else pm, splits, 0, T, 0 if on_device else int(position), out.stride(0),
            out.stride(1), HQ=hq, DV=d, BLOCK_N=block_n, COUNTS=False, OFFSETS=False, LSE=lse is not None,
            ONE_ROW=True, POS_T=on_device, DEV_CHUNK=True, CHUNK_P=min(16, triton.next_power_of_2(splits)),
            num_warps=4, SINKS=sinks is not None)
    return out


# -- the CUDA flash tile (cuda_window.cu, kernel.json "cuda": compiled by the build, _crit_cuda) ----------------------
CUDA_CHUNK = 512          # positions a split of a cuda launch over a cache where no GPU is visible (cuda_chunk)
CUDA_REACH = 90112        # cuda_chunk's rule: a decode row of this many positions spreads over six programs an SM
CUDA_BLOCK = 32           # positions a step of its online softmax over 8-bit pages (cuda_block's rule; 16-bit: 16)
CUDA_RAMP_SPLITS = 16     # splits a band of a ramp (cuda_ramp)
CUDA_WIDTHS = (64, 128, 256)
CUDA_FLAGS = {"counts": 1, "offsets": 2, "tree": 4, "lse": 8, "fresh": 16, "one_row": 32, "pos_t": 64, "first_t": 128,
              "dev_chunk": 256, "one_split": 512, "par64": 1024, "sinks": 2048, "state_out": 4096, "state_in": 8192,
              "bias": 16384, "segment": 32768, "visible": 65536}
FUSED_GROUP = 16                  # splits a fused tile's program folds at once at most (scheduling only, never a bit)
FUSED_WORKSPACE = 64 << 20        # bytes a fused launch's ring of states may take before its groups shrink
FUSED_PARTIALS = 128 << 20        # workspace bytes (workspace_floats) a fused launch may take as a window launch
FUSED_DEPTH = 2                   # groups of slots a fused tile's ring holds (deeper rings measured slower: their
                                  # programs run ahead of the folds, which then trail the last split)
FUSED_SERIAL = (125, 100)         # a fused launch whose tiles reach this percent of the programs the GPU holds at once
                                  # walks each tile's splits in turn (cuda-fused's knob SERIAL, 0: this; never a bit),
                                  # by one program a tile or by a chain of them, which spreads the last tiles over the
                                  # GPU; below it the ring form's programs a split fill the GPU better (measured, RTX
                                  # 5090: README)
SERIAL_SEGMENT = 8192             # positions a program of a chain walks before the next one takes its tile's state
                                  # (scheduling only, never a bit); tables of no more positions: a program a tile
_CUDA_WINDOW, _CUDA_FUSED, _CUDA_PREFILL, _CUDA_SERIAL, _CUDA_CHAIN = 0, 1, 2, 3, 4


class _Params(ctypes.Structure):
    """cuda_window.cu's Params, field for field."""
    _fields_ = ([(n, ctypes.c_void_p) for n in ("q", "kp", "vp", "ks", "vs", "tables", "rows", "starts", "counts",
                                                "firsts", "parents", "offsets", "po", "pm", "pl", "out", "lse", "fk",
                                                "fv", "fshift", "ffirst", "run", "sync", "sinks", "state", "bias",
                                                "list_n", "list_id", "list_in")]
                + [(n, ctypes.c_longlong) for n in ("stride_qt", "stride_qh", "stride_ot", "stride_oh", "stride_fk",
                                                    "stride_fv", "first0", "ffirst0")]
                + [(n, ctypes.c_int) for n in ("stride_fr", "tab_stride", "tab_width", "hq", "hkv", "g", "page",
                                               "n_parts", "chunk", "cols", "flags", "page_shift", "block", "group",
                                               "tiles", "merge", "ring", "ramp", "ramp_k", "window", "state_part",
                                               "extent", "list_cap", "list_block")]
                + [(n, ctypes.c_float) for n in ("qk_scale", "k_mult", "v_mult", "pad2")])


_cuda_libs = {}


def _cuda_lib(device, B=0, L=0, **variant):
    """The CUDA flash tile's library for a variant (query dtype T, page kind, head widths, the caller's warps W, stages
    S and value split VS or 0, B 1 for launches that add a distance bias, L 1 for prompt chunks over block lists),
    compiled by the build for this GPU on first use."""
    key = (str(device), tuple(sorted(dict(variant, B=B, L=L).items())))
    lib = _cuda_libs.get(key)
    if lib is None:
        lib = _crit_cuda.library(device, B=B, L=L, Q=0, **variant)
        lib.crit_cw_plan.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.POINTER(ctypes.c_int)]
        lib.crit_cw_plan.restype = ctypes.c_int
        lib.crit_cw_launch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_Params), ctypes.c_void_p,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.crit_cw_launch.restype = ctypes.c_int
        lib.crit_cw_merge.argtypes = [ctypes.POINTER(_Params), ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int]
        lib.crit_cw_merge.restype = ctypes.c_int
        lib.crit_cw_union.argtypes = [ctypes.c_void_p, ctypes.c_longlong] + [ctypes.c_void_p] * 4 + \
            [ctypes.c_int] * 4 + [ctypes.c_void_p]
        lib.crit_cw_union.restype = ctypes.c_int
        lib.crit_cw_error.restype = ctypes.c_char_p
        lib.crit_cw_error.argtypes = [ctypes.c_int]
        lib.crit_cw_resident.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.crit_cw_resident.restype = ctypes.c_int
        if lib.crit_cw_params_size() != ctypes.sizeof(_Params):
            raise RuntimeError("cuda_window.cu's Params and the package's _Params differ")
        _cuda_libs[key] = lib
    return lib


_PLAN_FIELDS = 9   # crit_cw_plan's out


def _cuda_plan(lib, structure, hq, hkv, page, rows, fresh=False, length=-1):
    """(entry, warps, stages, block, value split) of a call: the build's tuning for its shape, rows and length (the
    positions its page tables hold: a tuning's length ranges, kernel.json "lengths"), the rules resolved for its
    variant, whether it reads fresh rows and the GPU's shared memory. structure _CUDA_SERIAL (a fused launch's serial
    form): with the FP32 floats of running outputs a tile keeps in the launch's workspace as a sixth value (0: in
    registers) and the warps a row group as a seventh."""
    out = (ctypes.c_int * _PLAN_FIELDS)()
    err = lib.crit_cw_plan(structure, hq, hkv, int(page), int(rows), int(bool(fresh)), int(length), out)
    if err == 1:
        raise RuntimeError("this build of paged-kv-attention holds no such cuda configuration (a sweep build of "
                           "another structure)")
    if err == 2:
        raise ValueError(f"a cuda tile of blocks of {out[3]} does not fit the GPU's shared memory")
    return tuple(out[:5]) + ((out[8], out[6]) if structure == _CUDA_SERIAL else ())


_held_programs = {}


def _cuda_resident(lib, structure, entry, device):
    """The programs of a configuration's tile `device` holds at once (crit_cw_resident: its multiprocessors times the
    tiles one holds, by its shared memory, registers and threads), read once a library, entry and device."""
    key = (id(lib), structure, entry, str(device))
    found = _held_programs.get(key)
    if found is None:
        with torch.cuda.device(device):
            found = _held_programs[key] = int(lib.crit_cw_resident(structure, entry))
    return found


def _cuda_converts(lib, structure, hq, hkv, page, rows, fresh=False):
    """(warps, block, codes converted in registers) of a call's plan (where its configuration fits the GPU)."""
    out = (ctypes.c_int * _PLAN_FIELDS)()
    err = lib.crit_cw_plan(structure, hq, hkv, int(page), int(rows), int(bool(fresh)), -1, out)
    return None if err else (out[1], out[3], bool(out[7]))


def _cuda_launch(lib, structure, entry, params, device, grid):
    # The library launches on the thread's current device (the tile's shared-memory limit is that device's): the
    # operands' device, not whichever one is current.
    stream = torch.cuda.current_stream(device).cuda_stream
    with torch.cuda.device(device):
        err = lib.crit_cw_launch(structure, entry, ctypes.byref(params), ctypes.c_void_p(stream),
                                 *[int(x) for x in grid])
    if err:
        raise RuntimeError(f"paged-kv-attention cuda launch: {lib.crit_cw_error(err).decode()}")


def _cuda_merge(lib, params, device, grid):
    stream = torch.cuda.current_stream(device).cuda_stream
    with torch.cuda.device(device):
        err = lib.crit_cw_merge(ctypes.byref(params), ctypes.c_void_p(stream), *[int(x) for x in grid])
    if err:
        raise RuntimeError(f"paged-kv-attention cuda merge: {lib.crit_cw_error(err).decode()}")


def _cuda_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind):
    return _knobs("cuda-window", _flash_key(head_dim, value_dim, heads, kv_heads, page, KINDS[kind]), 1)


def _reads(position, tokens, first, fresh, held):
    """The positions a prompt chunk reads from its pages: up to its last token's (position + tokens), or before its
    fresh rows (first); the page table's span where the position lives on the device (not known on the host)."""
    if torch.is_tensor(position) or (fresh and torch.is_tensor(first)):
        return int(held)
    return min(int(held), int(first) if fresh else int(position) + int(tokens))


class DecodeBuffer:
    """Where decode_nvfp4 decodes: at most `nbytes` (keys and values of a range together), taken by take(kbytes,
    vbytes) -> (keys, values) uint8 buffers, e.g. an engine's planned scratch (crit_plugins.memory's Scratch.take), or
    by default tensors of the buffer's own, kept and grown to the largest range. A range past it reads in segments."""

    def __init__(self, nbytes, take=None):
        self.nbytes, self._take, self.held = int(nbytes), take, None

    def positions(self, kv_heads, dim, value_dim, dtype, page):
        """The most positions (whole pages) a decode into it holds."""
        per = kv_heads * (dim + value_dim) * torch.empty(0, dtype=dtype).element_size() + 2 * kv_heads * 4
        return self.nbytes // per // int(page) * int(page)

    def take(self, kbytes, vbytes, device):
        if self._take is not None:
            return self._take(kbytes, vbytes)
        if self.held is None or self.held.numel() < kbytes + vbytes:
            self.held = torch.empty(kbytes + vbytes, dtype=torch.uint8, device=device)
        return self.held[:kbytes], self.held[kbytes:kbytes + vbytes]


def decode_nvfp4(key_pages, value_pages, key_scales, value_scales, table, page, positions, dim, dtype, buffer=None,
                 start=0):
    """A sequence's nvfp4 pages (its page `table`), positions start .. start + positions - 1 (start a multiple of
    `page`), as "nvfp4:decoded" pages: (keys, values, key scales, value scales, table), the rows e2m1 x e4m3 in `dtype`
    (exact: the operands the CUDA tile's nvfp4 form builds), the scales as stored, in pages of `page` positions in
    table order (the new table 0, 1, ...). One Triton launch a page kind, nothing written but the outputs: into
    `buffer` (a DecodeBuffer) where given, else fresh tensors. None where the rows do not fit the buffer."""
    page, hkv = int(page), key_pages.shape[-2]
    count = max(1, -(-int(positions) // page))
    device = key_pages.device
    element = torch.empty(0, dtype=dtype).element_size()
    rows = count * page * hkv
    kbytes = vbytes = -(-(rows * dim * element + rows * 4) // 64) * 64   # each part 64-byte aligned
    if buffer is not None:
        if kbytes + vbytes > buffer.nbytes:
            return None
        kb, vb = buffer.take(kbytes, vbytes, device)
    else:
        kb = torch.empty(kbytes, dtype=torch.uint8, device=device)
        vb = torch.empty(vbytes, dtype=torch.uint8, device=device)
    out = []
    for stored, scales, held in ((key_pages, key_scales, kb), (value_pages, value_scales, vb)):
        values = held[:rows * dim * element].view(dtype).view(count, page, hkv, dim)
        found = held[rows * dim * element:rows * dim * element + rows * 4].view(torch.float32).view(count, page, hkv)
        width = stored.shape[-1]
        _kernels._decode_nvfp4_kernel[(-(-rows // 16),)](
            stored, scales, table, values, found, rows, int(start) // page, PAGE=page, HKV=hkv, N=dim, W=width,
            BLOCK_R=16, OUT=tl_dtype(dtype), HW_FP8=_hardware_fp8(device))
        out.append((values, found))
    (k, ks), (v, vs) = out
    return k, v, ks, vs, torch.arange(count, dtype=torch.int32, device=device)


def tl_dtype(dtype):
    import triton.language as tl
    return tl.float16 if dtype == torch.float16 else tl.bfloat16


def _prefill_decoded(q, key_pages, value_pages, key_scales, value_scales, table, position, page, reads, d, buffer,
                     multipliers, scale, out, lse, fresh, first, sinks, sliding, splits, workspace, bias):
    """prefill(..., flash="cuda") over nvfp4 pages through decoded rows: one decode and one tile launch where the rows
    fit the buffer, else segments of whole blocks and pages, each decoded in turn into the buffer and read as a pass
    over one range that continues the state the pass before it left (the tile's F_SEGMENT): the nvfp4 form's bits
    either way. None where it does not apply (then the nvfp4 form reads)."""
    hkv = key_pages.shape[-2]
    cap = buffer.positions(hkv, d, d, q.dtype, page) if buffer is not None else int(reads)
    if cap <= 0:
        return None
    if reads <= cap:
        found = decode_nvfp4(key_pages, value_pages, key_scales, value_scales, table, page, reads, d, q.dtype, buffer)
        if found is None:
            return None
        dk, dv, dks, dvs, dtable = found
        return _prefill_cuda(q, dk, dv, "nvfp4:decoded", DECODED, dtable, position, page, dks, dvs, multipliers, scale,
                             out, lse, fresh, first, sinks, sliding, splits, workspace, bias)
    if bias is not None or torch.is_tensor(position) or torch.is_tensor(first) or (splits or 1) != 1:
        return None   # a bias spans the range; positions on the device give the host no segments
    whole = math.lcm(64, int(page))   # segments of whole blocks (of every block size the tile takes) and pages
    cap = cap // whole * whole
    if cap <= 0:
        return None
    held = table.shape[0]

    def segment(lo, n):
        def make():
            dk, dv, dks, dvs, _ = decode_nvfp4(key_pages, value_pages, key_scales, value_scales, table, page, n, d,
                                               q.dtype, buffer, start=lo)
            tab = torch.zeros(held, dtype=torch.int32, device=q.device)   # the range's pages: this segment's own
            first_page, count = lo // int(page), -(-n // int(page))
            tab[first_page:first_page + count] = torch.arange(count, dtype=torch.int32, device=q.device)
            return dk, dv, dks, dvs, tab
        return make
    bounds = list(range(0, int(reads), cap))
    segments = [(lo, (lo + cap) if i + 1 < len(bounds) else 0, segment(lo, min(cap, int(reads) - lo)))
                for i, lo in enumerate(bounds)]
    dk, dv, dks, dvs, tab = segments[0][2]()   # the first pass's, which the launch's parameters start from
    segments[0] = (segments[0][0], segments[0][1], lambda: (dk, dv, dks, dvs, tab))
    return _prefill_cuda(q, dk, dv, "nvfp4:decoded", DECODED, tab, position, page, dks, dvs, multipliers, scale, out,
                         lse, fresh, first, sinks, sliding, 1, workspace, None, segments=segments)


def cuda_prompt(head_dim, value_dim, dtype, kind, device):
    """Whether prompt chunks of these heads, query dtype and page kind run on the CUDA flash tile on `device`
    (prefill(..., flash="cuda", splits=1): one range a tile, row-invariant, faster than the Triton prompt chunk on the
    GPUs measured): 64-, 128- or 256-wide heads, keys and values of one width, BF16 queries (FP16 over fp16 pages),
    and a GPU of compute capability 8.0 or newer. nvfp4 pages too: the tile stages their packed rows and converts them
    a block at a time to 16-bit values, exactly."""
    import torch as _t
    want = _t.float16 if kind == "fp16" else _t.bfloat16
    ok = dtype == want if kind in ("bf16", "fp16") else dtype in (_t.bfloat16, _t.float16)
    if head_dim not in CUDA_WIDTHS or value_dim != head_dim or not ok:
        return False
    return _t.cuda.is_available() and _t.cuda.get_device_capability(_t.device(device))[0] >= 8


def cuda_block(head_dim, value_dim, heads, kv_heads, page, kind="bf16"):
    """Positions a step of a cuda launch's online softmax over a cache of this geometry: the tuning's (structure
    "cuda-window", knob BLOCK_N, an order knob), else CUDA_BLOCK."""
    tuned = _cuda_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind)["BLOCK_N"]
    return int(tuned) if tuned else (16 if KINDS[kind] == 0 else CUDA_BLOCK)


def cuda_ramp(head_dim, value_dim, heads, kv_heads, page, kind="bf16"):
    """(R, K) of every cuda launch over a cache of this geometry: the first positions of a row in R bands of K splits,
    band b's of cuda_chunk() / 2^(R - b) positions, the rest in splits of cuda_chunk() (the tuning's structure
    "cuda-window", knob RAMP, an order knob; K CUDA_RAMP_SPLITS); R lowered where the chunk would not split into whole
    blocks. (0, K): every split of cuda_chunk() positions."""
    ramp = int(_cuda_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind)["RAMP"])
    chunk = cuda_chunk(head_dim, value_dim, heads, kv_heads, page, kind)
    block = cuda_block(head_dim, value_dim, heads, kv_heads, page, kind)
    while ramp and chunk % (block << ramp):
        ramp -= 1
    return ramp, CUDA_RAMP_SPLITS


def cuda_splits(positions, chunk, ramp=(0, CUDA_RAMP_SPLITS)):
    """Splits of a row of `positions` positions (at least one) under a split of `chunk` and a ramp (R, K), as
    cuda_window.cu's splits_to: a cuda launch's partials hold this many a row of its page tables' positions."""
    r, k = ramp
    positions = max(1, int(positions))
    if not r:
        return -(-positions // chunk)
    s0 = chunk >> r
    band = k * s0
    edge = band * ((1 << r) - 1)
    if positions > edge:
        return k * r + -(-(positions - edge) // chunk)
    last = positions - 1
    b = ((last + band) // band).bit_length() - 1
    return k * b + (last - band * ((1 << b) - 1)) // (s0 << b) + 1


def cuda_parts(head_dim, value_dim, heads, kv_heads, page, kind, positions, chunk=None):
    """Splits a cuda launch over this cache takes a row of `positions` table positions (its partials' count a row and
    head, workspace_floats): the cache's chunk (or `chunk`) and ramp (cuda_ramp)."""
    chunk = int(chunk or cuda_chunk(head_dim, value_dim, heads, kv_heads, page, kind))
    return cuda_splits(positions, chunk, cuda_ramp(head_dim, value_dim, heads, kv_heads, page, kind))


def cuda_chunk(head_dim, value_dim, heads, kv_heads, page, kind="bf16"):
    """Positions a split of every cuda launch over a cache of this geometry (decode, verify windows, fused prompt rows):
    the tuning's (structure "cuda-window", knob CHUNK, an order knob), else CUDA_CHUNK; a multiple of the block
    (cuda_block). A column's bits depend on it and on the block only (each warp owns 16 query rows and their softmax:
    the warps and the tile change no bit): keep one of each for every launch whose results must agree."""
    tuned = _cuda_split_knobs(head_dim, value_dim, heads, kv_heads, page, kind)["CHUNK"]
    block = cuda_block(head_dim, value_dim, heads, kv_heads, page, kind)
    found = int(tuned) if tuned else _cuda_chunk_rule(kv_heads)
    return max(block, found // block * block)


@functools.lru_cache(maxsize=64)
def _cuda_chunk_rule(kv_heads):
    """The untuned split, from the order's multiprocessors (ORDER_MULTIPROCESSORS): a decode row of CUDA_REACH
    positions over six programs an SM, its KV heads counted by their square root (a row's KV heads share its splits'
    pages and queries' tiles: four times the heads want about twice the split, measured), to the nearest 128
    positions, 128 to 2,048, with the untuned RAMP 1 (a row's first 16 splits half as long). Short rows then take a
    few splits a KV head and long rows few enough that their merge stays short; fixed per cache (the order's SMs and
    the cache's KV heads), never by the batch or the device. On an RTX 5090
    (170 SMs: 128 positions at 2 KV heads, 256 at 8) over 1 to 32 rows of 1K to 64K positions it decodes at 0.885x
    the split-KV reader's time (geometric mean of 92 cases over four cache geometries, the worst 1.18x), where two
    programs an SM without the ramp took 1.05-1.10x (the worst 3.3x, short rows)."""
    sms = ORDER_MULTIPROCESSORS   # the order's, never this device's (a column's bits follow the chunk)
    found = CUDA_REACH * math.sqrt(int(kv_heads)) / (6 * sms)
    return int(min(2048, max(128, round(found / 128) * 128)))


def _cuda_dtype(q, kind):
    want = torch.float16 if kind == "fp16" else torch.bfloat16
    if q.dtype not in (torch.bfloat16, torch.float16) or (kind in ("bf16", "fp16") and q.dtype != want):
        raise ValueError("cuda launches take BF16 queries (FP16 over fp16 pages)")
    return 1 if q.dtype == torch.float16 else 0


def _aligned16(*tensors):
    return all(t is None or t.data_ptr() % 16 == 0 for t in tensors)


def _cuda_params(q, kp, vp, ks, vs, out, lse, scale, multipliers, hq, hkv, page):
    P = _Params()
    P.q, P.kp, P.vp = q.data_ptr(), kp.data_ptr(), vp.data_ptr()
    P.ks = ks.data_ptr() if ks is not None else 0
    P.vs = vs.data_ptr() if vs is not None else 0
    P.out = out.data_ptr()
    P.lse = lse.data_ptr() if lse is not None else 0
    P.stride_qt, P.stride_qh = q.stride(0), q.stride(1)
    P.stride_ot, P.stride_oh = out.stride(0), out.stride(1)
    P.hq, P.hkv, P.g, P.page = hq, hkv, hq // hkv, int(page)
    P.page_shift = int(page).bit_length() - 1 if _pow2(int(page)) else -1
    P.qk_scale = scale * attention_softmax.LOG2E
    P.k_mult, P.v_mult = float(multipliers[0]), float(multipliers[1])
    return P


def _as(t, dtype):
    """t as a contiguous tensor of dtype (itself where it is one already, else a copy)."""
    return t if t.dtype == dtype and t.is_contiguous() else t.to(dtype).contiguous()


def _cuda_rows_ok(q, out):
    if out.dtype != q.dtype:   # the tile writes q's 16-bit type: another buffer would take its bits as garbage
        raise ValueError(f"cuda launches write out in q's dtype ({q.dtype}), not {out.dtype}")
    if q.stride(-1) != 1 or q.stride(0) % 8 or q.stride(1) % 8 or out.stride(-1) != 1 or out.stride(0) % 2 or \
            out.stride(1) % 2 or q.data_ptr() % 16 or out.data_ptr() % 4:
        raise ValueError("cuda launches take q rows 16-byte aligned and out rows 4-byte aligned")


def _fused_workspace(device, chains, rows, dvp, parts):
    """A fused launch's ring of split states (FUSED_DEPTH groups of `group` slots a tile: BF16 outputs, maxima, sums),
    the tiles' running states (FP32, needed only where a tile has more splits than a group) and its sync words (zero
    between launches: each launch leaves them so). The group and the ring's depth are scheduling only (the fold order
    is the splits'): a group of up to FUSED_GROUP splits, shrunk where the ring would not fit FUSED_WORKSPACE. Returns
    (group, depth, slots, run, sync), from the module's workspaces."""
    group = max(1, min(FUSED_GROUP, 16, parts))   # the kernel folds 16 states a group at most
    depth = FUSED_DEPTH

    def floats(k, depth):
        ring = chains * depth * k * rows * (dvp // 2 + 2)
        return ring, (chains * rows * (dvp + 2) if parts > k else 0)
    while group > 1 and 4 * sum(floats(group, depth)) > FUSED_WORKSPACE:
        group //= 2
    ring, run = floats(group, depth)
    buffer, sync = _rings.take(device, ring + run), _syncs.take(device, 2 + (1 + depth) * chains)
    return group, depth, buffer[:ring], buffer[ring:ring + run], sync


def _cuda_serial(lib, device, d, dv, hq, hkv, page, k_kind, columns, rows, fresh, length, chained):
    """A fused cuda launch's serial form where it runs that way, as _cuda_plan gives it, else None: the launch's tiles
    (its rows' columns times the query heads a KV head, in the plan's tiles, times the value split and the KV heads)
    reach cuda-fused's SERIAL percent (0: FUSED_SERIAL; 1: every launch) of the programs the device holds at once
    (_cuda_resident). A tile's splits are then walked in turn, by one program or, `chained` (the tables hold more
    positions than SERIAL_SEGMENT), by a chain of them, a segment of splits each; below that the launch's programs take
    a split each, so that short launches over long rows still fill the GPU. The same bits either way."""
    out = (ctypes.c_int * _PLAN_FIELDS)()
    if lib.crit_cw_plan(_CUDA_SERIAL, hq, hkv, int(page), int(columns), int(bool(fresh)), int(length), out):
        return None   # a sweep build of another structure, or a tile the GPU does not hold
    plan = tuple(out[:5]) + (out[8], out[6])
    held = _cuda_resident(lib, _CUDA_SERIAL, plan[0], device)
    tiles = -(-columns * (hq // hkv) // (16 * plan[1])) * plan[4] * rows * hkv
    share = int(_knobs("cuda-fused", _flash_key(d, dv, hq, hkv, page, k_kind), columns)["SERIAL"])
    share = share or FUSED_SERIAL[chained]
    return plan if held > 0 and (share <= 1 or tiles * 100 >= held * share) else None


def _fused_as_window(partial_rows, heads, parts, dv):
    """Whether a fused cuda launch runs as the window launch and its merge: where the partials of every split the
    page tables hold (partial_rows x heads x parts) fit FUSED_PARTIALS bytes."""
    return 4 * workspace_floats(partial_rows, heads, parts, dv) <= FUSED_PARTIALS


def _attend_cuda(q, key_pages, value_pages, kind, k_kind, tables, rows, starts, firsts, columns, page, counts, offsets,
                 tokens, key_scales, value_scales, multipliers, scale, parents, out, lse, workspace, fused, fresh,
                 vsplit, chunk, num_warps, num_stages, ramp=None, sinks=None, sliding=0, visible=False):
    """attend(..., flash="cuda"): windows through the CUDA flash tile (split launch and merge, or fused)."""
    T, hq, d = q.shape
    hkv, dv = key_pages.shape[-2], _width(value_pages.shape[-1], k_kind)
    R = int(starts.shape[0])
    if hq % hkv or not 1 <= columns <= MAX_COLUMNS or R == 0:
        raise ValueError("query heads a multiple of the KV heads, 1..64 columns a row, one row or more")
    if (offsets is None) != (tokens is None):
        raise ValueError("offsets come with the partial rows they take (tokens)")
    if d not in CUDA_WIDTHS or dv not in CUDA_WIDTHS:
        raise ValueError("cuda launches take head widths of 64, 128 or 256")
    if not _aligned16(key_pages, value_pages):
        raise ValueError("cuda launches take pages 16-byte aligned")
    # The launch reads int32 tables, rows, starts, counts and offsets and int64 positions: others are converted.
    tables, rows, starts = _as(tables, torch.int32), _as(rows, torch.int32), _as(starts, torch.int32)
    firsts = _as(firsts, torch.int64)
    counts = _as(counts, torch.int32) if counts is not None else None
    offsets = _as(offsets, torch.int32) if offsets is not None else None
    t_kind = _cuda_dtype(q, kind)
    g = hq // hkv
    device = q.device
    scale = float(scale if scale is not None else d ** -0.5)
    block = cuda_block(d, dv, hq, hkv, page, kind)
    chunk = int(chunk or cuda_chunk(d, dv, hq, hkv, page, kind))
    if chunk % block:
        raise ValueError(f"a cuda split ({chunk} positions) is a multiple of the block ({block})")
    lib = _cuda_lib(device, T=t_kind, KIND=k_kind, D=d, DV=dv, W=int(num_warps or 0), S=int(num_stages or 0),
                    VS=int(vsplit or 0) if fused else 0)
    serial, chained = None, tables.shape[1] * page > SERIAL_SEGMENT
    if fused and parents is None:
        # Each tile's splits in turn, by one program or a chain of them, where the launch's tiles fill the GPU that way
        # (the same bits: a speed choice, by the programs the device holds at once).
        serial = _cuda_serial(lib, device, d, dv, hq, hkv, page, k_kind, columns, R, fresh is not None,
                              tables.shape[1] * page, chained)
    if serial is None and fused and offsets is None and workspace is None and _fused_as_window(
            R * columns, hq, cuda_splits(tables.shape[1] * page, chunk,
                                         tuple(ramp) if ramp is not None else cuda_ramp(d, dv, hq, hkv, page, kind)),
            dv):
        # Few partials: the window launch and the staged merge (the same bits), whose merge spreads over the GPU
        # where a fused tile's folds run one after another.
        fused = False
        lib = _cuda_lib(device, T=t_kind, KIND=k_kind, D=d, DV=dv, W=int(num_warps or 0), S=int(num_stages or 0),
                        VS=0)
    structure = (_CUDA_CHAIN if chained else _CUDA_SERIAL) if serial else _CUDA_FUSED if fused else _CUDA_WINDOW
    entry, warps, _, built_block, split = serial[:5] if serial else _cuda_plan(
        lib, structure, hq, hkv, page, columns, fresh is not None, tables.shape[1] * page)
    if built_block != block:
        raise RuntimeError(f"the build's cuda block ({built_block}) differs from cuda_block() ({block})")
    ramp = tuple(ramp) if ramp is not None else cuda_ramp(d, dv, hq, hkv, page, kind)
    if ramp[0] and chunk % (block << ramp[0]):
        raise ValueError(f"a cuda ramp of {ramp[0]} splits a chunk of {chunk} positions into whole blocks of {block}")
    parts = cuda_splits(tables.shape[1] * page, chunk, ramp)
    tiles = -(-columns * g // (16 * warps))
    out = torch.empty(T, hq, dv, dtype=q.dtype, device=device) if out is None else out
    _cuda_rows_ok(q, out)
    P = _cuda_params(q, key_pages, value_pages, key_scales, value_scales, out, lse, scale, multipliers, hq, hkv, page)
    if serial:
        # The tiles' running outputs where a thread's registers do not hold them (FP32, a tile's rows x value columns),
        # and what a chain's segments hand on: those the registers hold, the maxima and the sums.
        chains, segments = tiles * split * R * hkv, 1
        run = chains * serial[5]
        floats = run
        if chained:
            P.group = -(-SERIAL_SEGMENT // chunk)
            segments = -(-parts // P.group)
            floats += chains * ((0 if serial[5] else 16 * warps * (dv // split)) + 128 * warps * serial[6])
            P.sync = _syncs.take(device, 2 + chains).data_ptr()
        if floats:
            fits = workspace is not None and workspace.dtype == torch.float32 and workspace.numel() >= floats
            held = workspace if fits else _rings.take(device, floats)
            P.run, P.po = held.data_ptr(), held[run:].data_ptr()
        P.tiles = tiles
    elif fused:
        dvp = dv // split
        group, depth, slots, run, sync = _fused_workspace(device, tiles * split * R * hkv, 16 * warps, dvp, parts)
        states = slots.numel() // (dvp // 2 + 2)   # one a row of a slot
        P.po = slots.data_ptr()
        P.pm = slots[states * (dvp // 2):].data_ptr()
        P.pl = slots[states * (dvp // 2 + 1):].data_ptr()
        P.run = run.data_ptr() if run.numel() else 0
        P.sync = sync.data_ptr()
        P.group, P.tiles, P.ring = group, tiles, depth
    else:
        partial_rows = R * columns if offsets is None else int(tokens)
        po, pm, pl = _workspace(device, partial_rows, hq, parts, dv, workspace)
        P.po, P.pm, P.pl = po.data_ptr(), pm.data_ptr(), pl.data_ptr()
    flags = 0
    P.tables, P.rows, P.starts, P.firsts = tables.data_ptr(), rows.data_ptr(), starts.data_ptr(), firsts.data_ptr()
    P.tab_stride, P.tab_width = tables.stride(0), tables.shape[1]
    if counts is not None:
        flags |= CUDA_FLAGS["counts"]
        P.counts = counts.data_ptr()
    if offsets is not None:
        flags |= CUDA_FLAGS["offsets"]
        P.offsets = offsets.data_ptr()
    if parents is not None:
        par = parents.reshape(-1)
        if par.stride(0) != 1 or par.dtype not in (torch.int32, torch.int64):
            raise ValueError("parents are contiguous int32 or int64")
        flags |= CUDA_FLAGS["tree"] | (CUDA_FLAGS["par64"] if par.dtype == torch.int64 else 0)
        P.parents = par.data_ptr()
    if lse is not None:
        flags |= CUDA_FLAGS["lse"]
    if visible:
        flags |= CUDA_FLAGS["visible"]
    if sinks is not None:
        flags |= CUDA_FLAGS["sinks"]
        P.sinks = sinks.data_ptr()
    P.window = sliding
    if fresh is not None:
        fk, fv, fshift, ffirst, fstride = _flash_fresh(fresh, R, hkv, d, dv)
        if fk.dtype != q.dtype or fv.dtype != q.dtype or fk.stride(0) % 8 or fv.stride(0) % 8 or not _aligned16(fk, fv):
            raise ValueError("fresh rows in q's dtype, 16-byte aligned")
        fshift, ffirst = _as(fshift, torch.int64), _as(ffirst, torch.int64)
        flags |= CUDA_FLAGS["fresh"]
        P.fk, P.fv, P.fshift, P.ffirst = fk.data_ptr(), fv.data_ptr(), fshift.data_ptr(), ffirst.data_ptr()
        P.stride_fk, P.stride_fv, P.stride_fr = fk.stride(0), fv.stride(0), fstride
    P.n_parts, P.chunk, P.cols, P.flags, P.block = parts, chunk, columns, flags, block
    P.ramp, P.ramp_k = ramp
    _cuda_launch(lib, structure, entry, P, device, (tiles, segments if serial else parts, R * hkv))
    if not fused:
        # The staged merge: deep batches where its programs fit the GPU at once, shallow ones where they do not.
        P.merge = 1 if columns * hq * R <= ORDER_MULTIPROCESSORS else 2
        _cuda_merge(lib, P, device, (columns, hq, R))
    return out


def _prefill_cuda(q, kp, vp, kind, k_kind, table, position, page, ks, vs, multipliers, scale, out, lse, fresh, first,
                  sinks=None, sliding=0, splits=None, workspace=None, bias=None, segments=None, visible=False):
    """prefill(..., flash="cuda"): the chunk as one row of T columns through the CUDA flash tile, its positions split on
    the device over SPLITS programs a tile (merged), or with one split read in one range and written directly."""
    T, hq, d = q.shape
    hkv = kp.shape[-2]
    g = hq // hkv
    device = q.device
    if d not in CUDA_WIDTHS or not _aligned16(kp, vp):
        raise ValueError("cuda launches take head widths of 64, 128 or 256 and pages 16-byte aligned")
    table = _as(table, torch.int32)
    position = _as(position, torch.int64) if torch.is_tensor(position) else position
    first = _as(first, torch.int64) if torch.is_tensor(first) else first
    t_kind = _cuda_dtype(q, kind)
    _cuda_rows_ok(q, out)
    tuned = _knobs("cuda-prefill", {"D": d, "HQ": hq, "HKV": hkv, "PAGE": int(page),
                                    "KIND": PACKED if k_kind == DECODED else k_kind, "INT8": 0}, T)
    sms = ORDER_MULTIPROCESSORS
    biased = int(bias is not None)
    lib = _cuda_lib(device, T=t_kind, KIND=k_kind, D=d, DV=d, W=0, S=0, VS=0, B=biased)
    entry, warps, _, block, _ = _cuda_plan(lib, _CUDA_PREFILL, hq, hkv, page, T, fresh=fresh is not None)
    tiles = -(-T * g // (16 * warps))
    splits = int(splits if splits is not None else tuned["SPLITS"])
    if not splits:
        # About two programs an SM: the chunk's tiles times its KV heads, split while they are fewer.
        splits = max(1, min(64, (2 * sms) // max(1, tiles * hkv)))
    one = splits == 1
    P = _cuda_params(q, kp, vp, ks if k_kind >= 2 else None, vs if k_kind >= 2 else None, out, lse,
                     float(scale if scale is not None else d ** -0.5), multipliers, hq, hkv, page)
    flags = CUDA_FLAGS["one_row"] | CUDA_FLAGS["dev_chunk"] | (CUDA_FLAGS["one_split"] if one else 0)
    P.tables, P.tab_stride, P.tab_width = table.data_ptr(), 0, table.shape[0]
    if torch.is_tensor(position):
        flags |= CUDA_FLAGS["pos_t"]
        P.firsts = position.data_ptr()
    else:
        P.first0 = int(position)
    if lse is not None:
        flags |= CUDA_FLAGS["lse"]
    if sinks is not None:
        flags |= CUDA_FLAGS["sinks"]
        P.sinks = sinks.data_ptr()
    P.window = sliding
    if visible:   # the window counts from the row's last position there: every token sees the same ones before the row
        flags |= CUDA_FLAGS["visible"]
        P.window = sliding + T - 1 if sliding else 0
    if bias is not None:
        flags |= CUDA_FLAGS["bias"]
        P.bias, P.extent = bias.data_ptr(), int(bias.shape[2])
    if fresh is not None:
        fk, fv = fresh[:2]
        if fk.dtype != q.dtype or fv.dtype != q.dtype or not _aligned16(fk, fv) or fk.stride(0) % 8 or \
                fv.stride(0) % 8:
            raise ValueError("fresh rows in q's dtype, 16-byte aligned")
        flags |= CUDA_FLAGS["fresh"]
        P.fk, P.fv, P.stride_fk, P.stride_fv = fk.data_ptr(), fv.data_ptr(), fk.stride(0), fv.stride(0)
        if torch.is_tensor(first):
            flags |= CUDA_FLAGS["first_t"]
            P.ffirst = first.data_ptr()
        else:
            P.ffirst0 = int(first)
    if not one:
        po, pm, pl = _workspace(device, T, hq, splits, d)
        P.po, P.pm, P.pl = po.data_ptr(), pm.data_ptr(), pl.data_ptr()
    P.n_parts, P.chunk, P.cols, P.flags, P.block = splits, 0, T, flags, block
    if fresh is not None and one and k_kind != 0:
        # 8-bit pages and fresh rows in one range, three passes each continuing the state the one before it left: the
        # blocks below the first fresh position's block with their codes converted in registers (no fresh rows), that
        # block through the 16-bit block (its paged positions converted, its fresh ones copied), and the blocks past
        # it, all fresh rows, through the 16-bit pages' tile (their rows staged as its pages are). Every position
        # takes the one range's arithmetic (a code converted exactly to 16 bits times its scale; a fresh row times
        # the softmax scale alone), in its order: the same bits.
        plain = _cuda_converts(lib, _CUDA_PREFILL, hq, hkv, page, T, fresh=False)
        lib16 = _cuda_lib(device, T=t_kind, KIND=0, D=d, DV=d, W=0, S=0, VS=0, B=biased)
        rows16 = _cuda_converts(lib16, _CUDA_PREFILL, hq, hkv, page, T, fresh=True)
        if plain is not None and plain[2] and plain[:2] == (warps, block) and rows16 is not None and \
                rows16[:2] == (warps, block):
            a_entry = _cuda_plan(lib, _CUDA_PREFILL, hq, hkv, page, T)[0]
            c_entry = _cuda_plan(lib16, _CUDA_PREFILL, hq, hkv, page, T, fresh=True)[0]
            need = tiles * hkv * warps * 32 * (4 * (d // 8) + 4)
            if workspace is None:
                state = _states.take(device, need)
            else:
                fits = workspace.numel() >= need and workspace.dtype == torch.float32
                state = workspace.view(-1)[:need] if fits else None
        else:
            state = None
        if state is not None:
            P.state = state.data_ptr()
            P.flags, P.state_part = (flags & ~CUDA_FLAGS["fresh"]) | CUDA_FLAGS["state_out"], 0
            _cuda_launch(lib, _CUDA_PREFILL, a_entry, P, device, (tiles, 1, hkv))
            P.flags, P.state_part = flags | CUDA_FLAGS["state_in"] | CUDA_FLAGS["state_out"], 1
            _cuda_launch(lib, _CUDA_PREFILL, entry, P, device, (tiles, 1, hkv))
            P.flags, P.state_part = flags | CUDA_FLAGS["state_in"], 2
            _cuda_launch(lib16, _CUDA_PREFILL, c_entry, P, device, (tiles, 1, hkv))
            return out
    if segments is not None:
        # One range in passes (F_SEGMENT), each over its own segment's pages: [(lo, hi or 0, make)], make() giving
        # the pass's (keys, values, key scales, value scales, table), the state carried from pass to pass.
        if not one or bias is not None:
            raise ValueError("segments read one range (splits 1), without a bias")
        P.state = _states.take(device, tiles * hkv * warps * 32 * (4 * (d // 8) + 4)).data_ptr()
        for i, (lo, hi, make) in enumerate(segments):
            skp, svp, sks, svs, stab = make()
            P.kp, P.vp, P.ks, P.vs = skp.data_ptr(), svp.data_ptr(), sks.data_ptr(), svs.data_ptr()
            P.tables, P.tab_width = stab.data_ptr(), stab.shape[0]
            P.flags = flags | CUDA_FLAGS["segment"] | (CUDA_FLAGS["state_in"] if i else 0) | \
                (CUDA_FLAGS["state_out"] if i + 1 < len(segments) else 0)
            P.state_part, P.extent = int(lo), int(hi)
            _cuda_launch(lib, _CUDA_PREFILL, entry, P, device, (tiles, 1, hkv))
        return out
    _cuda_launch(lib, _CUDA_PREFILL, entry, P, device, (tiles, 1 if one else splits, hkv))
    if not one:
        _cuda_merge(lib, P, device, (T, hq, 1))
    return out


def prefill(q, key_pages, value_pages, kind, table, position, page, *, key_scales=None, value_scales=None,
            multipliers=(1.0, 1.0), scale=None, out=None, lse=None, int8_qk=False, fresh=None, flash=False,
            decoded=None,
            sinks=None, sliding=0, splits=None, workspace=None, derive=None, bias=None,
            visible=False):
    """A prompt chunk of one sequence: q [T][heads][dim] at positions position.. (their keys and values written),
    table [pages] int32 -> out [T][heads][dim] in q's dtype (and lse [T][heads] FP32 when given), causal. position: an
    int, or a one-element int64 device tensor read on the device (one launch for every position: a captured graph of
    the chunk replays at any; its keys reach position + T). fresh: (keys, values) [T][kv_heads][dim] in q's dtype, the
    chunk's own as the projections gave them, or (keys, values, first): the chunk then reads its own positions from
    `first` on (default: all of them; an int or a one-element int64 device tensor, position + T or more: none) from
    them, not from the pages (where they were stored at the page kind's precision), and the earlier positions from
    the pages.

    flash: the flash structure (structure "flash-prefill", _flash.py) instead: the chunk's tokens times a KV head's
    query heads packed into tiles of up to 128 rows, its positions split on the device over the tuning's splits
    (0: about two programs an SM) and merged by their states, blocks every row of a tile sees in full read without
    the causal mask, exp2 with the scale folded in. Another reduction than the split launch's and than this one's:
    a token's bits follow the chunk's length (its split), not only its own positions.

    sinks: FP32 [heads] sink logits, as attend() takes them; sliding: a sliding window, as attend() takes it.
    splits (flash "cuda"): the programs a tile's positions split over instead of the tuning's; 1 reads them in one
    range, so a token's bits follow its own positions only, not the chunk's length (row-invariant: cuda_prompt).
    workspace (flash "cuda"): an FP32 tensor the passes of a chunk over 8-bit pages with fresh rows keep their state in
    (a caller's declared memory; one too small reads the chunk in one pass, the same bits); default: the package's
    own buffer.

    derive: a Derive (or its tuple), as attend() takes it: the keys derived from the value pages (and from the fresh
    values: fresh (None, values) or (None, values, first)); key_pages and key_scales None; not with int8_qk or flash.

    bias (flash "cuda"): FP32 [T][heads][extent], contiguous: each token's scores for the positions 0 .. extent - 1
    behind its own (a distance bias, as attend() takes it), added after the scale.

    visible (flash False, or "cuda" with splits 1): a span, tokens computed together that all see each other: every
    token sees the whole chunk, later tokens too, and the positions before it. With sliding W every token sees the same
    last W - 1 positions before the chunk, and the whole chunk however long. The chunk's own keys and values are
    `fresh`, which the pages need not hold."""
    if visible and (flash not in (False, "cuda") or (flash and splits != 1) or int8_qk or derive is not None or
                    bias is not None or fresh is None or len(fresh) > 2):
        raise ValueError("a visible chunk is read in one range (flash False, or \"cuda\" with splits 1) with its own rows "
                         "fresh, without int8_qk, derived keys or a distance bias")
    if bias is not None:
        if flash != "cuda" or int8_qk or derive is not None:
            raise ValueError("a prompt chunk's distance bias reads the CUDA flash tile (flash \"cuda\"), without "
                             "int8_qk or derived keys")
        if bias.dtype != torch.float32 or bias.dim() != 3 or tuple(bias.shape[:2]) != tuple(q.shape[:2]) or \
                not bias.is_contiguous() or bias.device != q.device or not bias.shape[2]:
            raise ValueError(f"bias is contiguous FP32 [{q.shape[0]}][{q.shape[1]}][extent] on q's device")
    if derive is not None:
        _refuse_flash_derive(derive, flash)
        if int8_qk:
            raise ValueError("derive= derives 16-bit keys: not with int8_qk")
        if key_pages is not None and key_pages is not value_pages:
            raise ValueError("derive= reads the value pages as keys too: key_pages None")
        key_pages, key_scales = value_pages, value_scales
        if fresh is not None:
            fresh = (fresh[1],) + tuple(fresh[1:])
    k_kind = _check_kind(kind, key_scales)
    _check_sinks(sinks, q)
    sliding = _check_sliding(sliding, None)
    if int8_qk and k_kind != 3:
        raise ValueError("int8_qk multiplies INT8 queries with INT8 keys: int8 pages only")
    T, hq, d = q.shape
    hkv = key_pages.shape[-2]
    _refuse_packed_flash(k_kind, flash)
    if _width(value_pages.shape[-1], k_kind) != d:
        raise ValueError("prompt chunks read keys and values of one width")
    device = q.device
    out = torch.empty_like(q) if out is None else out
    kp, vp = _codes(key_pages, kind, device), _codes(value_pages, kind, device)
    ks = key_scales if key_scales is not None else _dummy(device)
    vs = value_scales if value_scales is not None else ks
    derived, has_weight = (None, False) if derive is None else _derived(derive, d, device)
    k_mult = float(multipliers[0])
    if derived is not None:   # the tables in the keys' scale pointer, eps in their multiplier
        ks, k_mult = derived.table, derived.eps
    on_device = torch.is_tensor(position)
    first = 0
    if fresh is not None:
        fk, fv = fresh[:2]
        first = fresh[2] if len(fresh) > 2 else position
        if fk.shape != (T, hkv, d) or fv.shape != (T, hkv, d) or fk.stride(-1) != 1 or fv.stride(-1) != 1 or \
                fk.stride(1) != d or fv.stride(1) != d:
            raise ValueError(f"fresh keys and values are [{T}][{hkv}][{d}], each head row contiguous")
    else:
        fk = fv = q
    if flash == "cuda" and not int8_qk:
        if k_kind == PACKED and decoded is not False and not visible and not torch.cuda.is_current_stream_capturing():
            # The rows the chunk reads decoded once (in segments past the buffer), then the 16-bit tile over them:
            # within a segment the bits of the tile's nvfp4 form, which decodes every block again in every query tile.
            reads = _reads(position, T, first, fresh is not None, table.shape[0] * page)
            found = _prefill_decoded(q, key_pages, value_pages, key_scales, value_scales, table, position, page,
                                     reads, d, decoded, multipliers, scale, out, lse, fresh, first, sinks, sliding,
                                     splits, workspace, bias)
            if found is not None:
                return found
        return _prefill_cuda(q, kp, vp, kind, k_kind, table, position, page, ks, vs, multipliers, scale, out, lse,
                             fresh, first, sinks, sliding, splits, workspace, bias, visible=visible)
    if flash:
        return _prefill_flash(q, kp, vp, kind, k_kind, table, position, page, ks, vs, multipliers, scale, out, lse,
                              int8_qk, fresh, first, sinks, sliding)
    first_t = torch.is_tensor(first)
    args = (q, kp, vp, ks, vs, table, out, lse if lse is not None else ks, position if on_device else table, fk, fv,
            first if first_t else table, sinks if sinks is not None else ks,
            sliding + T - 1 if visible and sliding else sliding, T,
            0 if on_device else int(position), 0 if first_t else int(first),
            float(scale if scale is not None else d ** -0.5), k_mult, float(multipliers[1]),
            q.stride(0), q.stride(1), out.stride(0), out.stride(1), fk.stride(0), fv.stride(0))
    fixed = dict(HQ=hq, HKV=hkv, G=hq // hkv, D=d, PAGE=page, KIND=k_kind, HW_FP8=_hardware_fp8(device),
                 INT8_QK=int8_qk, LSE=lse is not None, POS_T=on_device, FRESH=fresh is not None, FIRST_T=first_t,
                 SINKS=sinks is not None, **({"VISIBLE": True} if visible else {}),
                 **({} if derived is None else dict(DERIVE=True, DW=has_weight, ROT=derived.rotary_dim)))
    key = {"D": d, "HQ": hq, "HKV": hkv, "PAGE": int(page), "KIND": k_kind, "INT8": int(bool(int8_qk))}

    def call(tuned):
        return ((triton.cdiv(T, tuned["BLOCK_M"]), hq), args,
                dict(fixed, BLOCK_M=tuned["BLOCK_M"], BLOCK_N=tuned["BLOCK_N"] or _prefill_block(d, derived is None),
                     num_warps=tuned["WARPS"],
                     # A derived chunk holds a block of rows, their partners and keys in FP32: one stage (speed only,
                     # the same bits)
                     num_stages=1 if derived is not None else tuned["STAGES"] or (3 if int8_qk else 2)))
    knobs = _knobs("prefill", key, T)
    if visible and d > 256 and not knobs["BLOCK_N"]:
        # Untuned, a span of wide heads steps 32 positions at 32 rows a tile: the same shared memory as 64 rows by 16,
        # twice the programs and half the reads of a sequence's rows. On an RTX 5090, 256 tokens of 16 heads of 512 over
        # 10,000 FP8 positions take 1.08 ms, against 1.70 at the chunk's defaults (stepped down to fit).
        knobs = {**knobs, "BLOCK_N": 32, "BLOCK_M": min(32, int(knobs["BLOCK_M"]))}
    # A 512-wide head's pages and fresh rows, each a loop of its own, pass an SM's shared memory at the default knobs
    fit.fitted(lambda tuned: _crit_tuning.launch(_kernels._prefill_kernel, "prefill", key, tuned, call),
               knobs, _low_smaller, PREFILL_FITTED,
               (tuple(sorted(key.items())), tuple(sorted((name, value) for name, value in fixed.items())), q.dtype,
                device.index), "prefill" in (getattr(_crit_tuning, "SELECTED", None) or ()))
    return out


PREFILL_FITTED = {}   # (geometry, knobs) -> the prefill knobs that fit the device's shared memory (crit_kcore.fit)


def shares_blocks(kind, dim, value_dim, heads, kv_heads, page, dtype, device):
    """Whether prefill_blocks reads such a prompt chunk: pages of a kind the CUDA flash tile takes, key and value
    heads of one width of 64, 128 or 256, and a tile of 2 to 64 whole columns. The answer holds at every chunk
    length: a rule by length would give a prompt's first tokens other bits as the prompt grows."""
    if kind not in KINDS or dim != value_dim or dim not in CUDA_WIDTHS or dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        plan = _blocks_plan(kind, dim, heads, kv_heads, page, dtype, device)
    except (RuntimeError, ValueError, OSError):   # no nvcc, or a GPU the sources or the tile do not fit
        return False
    return plan is not None


BLOCKS_ROWS = 2048   # the rows prefill_blocks' tile is planned for, whatever the chunk's: a tuning may choose the block and the
# tile by rows, which would give a prompt's first tokens other bits as the prompt grows


def _blocks_plan(kind, d, hq, hkv, page, dtype, device):
    """(library, entry, row groups, block, columns a tile) of a chunk over block lists, the same for every chunk; None
    where its tile holds no 2 to 64 whole columns."""
    lib = _cuda_lib(device, L=1, T=int(dtype == torch.float16), KIND=KINDS[kind], D=d, DV=d, W=0, S=0, VS=0)
    entry, warps, _, block, _ = _cuda_plan(lib, _CUDA_PREFILL, hq, hkv, page, BLOCKS_ROWS)
    rows, g = 16 * warps, hq // hkv
    if rows % g or not 2 <= rows // g <= 64:
        return None
    return lib, entry, warps, block, rows // g


def blocks_workspace(tokens, k, columns, positions, block_size):
    """(tiles, the blocks a tile's list holds at most, bytes) of prefill_blocks' lists: a tile's `columns` tokens list
    at most columns x k blocks, and no more than the `positions` its page table holds."""
    tiles = -(-tokens // columns)
    cap = min(columns * k, -(-positions // block_size))
    return tiles, cap, tiles * (12 * cap + 8)


def prefill_blocks_bytes(tokens, k, heads, kv_heads, kind, dim, page, dtype, device, positions, block_size):
    """The bytes prefill_blocks' lists take for such a chunk (its workspace)."""
    columns = _blocks_plan(kind, dim, heads, kv_heads, page, dtype, device)[4]
    return blocks_workspace(tokens, k, columns, positions, block_size)[2]


def prefill_blocks(q, key_pages, value_pages, kind, table, position, page, blocks, block_size, *, key_scales=None,
                   value_scales=None, multipliers=(1.0, 1.0), scale=None, out=None, lse=None, sinks=None, live=None,
                   workspace=None):
    """prefill() of a chunk whose tokens each see their listed KV blocks only (a block-sparse attention's prompt
    chunk): blocks [T][k] int32 block ids of block_size positions, each token's ascending and then -1. Neighbouring
    tokens list mostly the same blocks, so a tile of them (its 64 query rows: 8 tokens of 8 query heads a KV head)
    walks the union of their lists once, a block's keys and values loaded and staged for all of them, and masks each
    token's scores to its own blocks and positions; attend(blocks=) reads every token's list apart, on a tile the one
    token fills an eighth of. Two launches: the lists merged a tile (crit_cw_union: ascending ids and the tokens that
    list each), then the prompt tile over them (cuda_window.cu's L variant, structure cuda-prefill).

    A token's sums run over its tile's list in blocks of 32 positions, so its bits follow the lists of the tokens in
    its tile (those of its own multiple of the tile's columns in the chunk), never the chunk's length or what lies
    outside the tile: the same chunk gives the same bits (repeatable), another reduction than attend's.

    position: an int or a one-element int64 device tensor; live: a one-element int64 device tensor, the chunk's tokens
    (a padded chunk's tokens past it read nothing: zeros). workspace: a tensor whose bytes hold the lists
    (blocks_workspace; a caller's declared memory), 8-byte aligned; default: torch's allocator's."""
    k_kind = _check_kind(kind, key_scales)
    _check_sinks(sinks, q)
    T, hq, d = q.shape
    hkv, device = key_pages.shape[-2], q.device
    if blocks.dtype != torch.int32 or blocks.dim() != 2 or blocks.shape[0] != T or blocks.stride(-1) != 1:
        raise ValueError(f"blocks are int32 [{T}][k], rows contiguous")
    if block_size < 1:
        raise ValueError("block-sparse attention takes the blocks' size in positions")
    if d not in CUDA_WIDTHS or _width(value_pages.shape[-1], k_kind) != d or \
            not _aligned16(key_pages, value_pages):
        raise ValueError("a chunk over block lists reads keys and values of one width of 64, 128 or 256, pages 16-byte "
                         "aligned")
    plan = _blocks_plan(kind, d, hq, hkv, page, q.dtype, device)
    if plan is None:
        raise ValueError(f"a tile holds no 2 to 64 whole columns of {hq // hkv} query heads (shares_blocks)")
    lib, entry, _, block, columns = plan
    out = torch.empty_like(q) if out is None else out
    _cuda_rows_ok(q, out)
    table = _as(table, torch.int32)
    k = int(blocks.shape[1])
    tiles, cap, need = blocks_workspace(T, k, columns, table.shape[0] * page, block_size)
    if workspace is None:
        workspace = torch.empty(need, dtype=torch.uint8, device=device)
    elif workspace.numel() * workspace.element_size() < need or workspace.data_ptr() % 8:
        raise ValueError(f"the lists take {need} bytes, 8-byte aligned (blocks_workspace)")
    members = workspace.data_ptr()
    ids = members + 8 * tiles * cap
    counts = ids + 4 * tiles * cap
    stream = torch.cuda.current_stream(device).cuda_stream
    with torch.cuda.device(device):
        err = lib.crit_cw_union(blocks.data_ptr(), blocks.stride(0), None if live is None else live.data_ptr(), counts,
                                ids, members, T, k, columns, cap, ctypes.c_void_p(stream))
    if err:
        raise RuntimeError(f"paged-kv-attention block lists: {lib.crit_cw_error(err).decode()}")
    kp, vp = _codes(key_pages, kind, device), _codes(value_pages, kind, device)
    P = _cuda_params(q, kp, vp, key_scales if k_kind >= 2 else None,
                     (value_scales if value_scales is not None else key_scales) if k_kind >= 2 else None, out, lse,
                     float(scale if scale is not None else d ** -0.5), multipliers, hq, hkv, page)
    flags = CUDA_FLAGS["one_row"] | CUDA_FLAGS["one_split"]
    P.tables, P.tab_stride, P.tab_width = table.data_ptr(), 0, table.shape[0]
    if torch.is_tensor(position):
        position = _as(position, torch.int64)
        flags |= CUDA_FLAGS["pos_t"]
        P.firsts = position.data_ptr()
    else:
        P.first0 = int(position)
    if lse is not None:
        flags |= CUDA_FLAGS["lse"]
    if sinks is not None:
        flags |= CUDA_FLAGS["sinks"]
        P.sinks = sinks.data_ptr()
    P.list_n, P.list_id, P.list_in, P.list_cap, P.list_block = counts, ids, members, cap, int(block_size)
    P.n_parts, P.chunk, P.cols, P.flags, P.block = 1, 0, T, flags, block
    _cuda_launch(lib, _CUDA_PREFILL, entry, P, device, (tiles, 1, hkv))
    return out


def _prefill_block(d, plain=True):
    """Positions a step of the Triton prompt chunk's online softmax where its BLOCK_N knob is 0: 64 up to 128-wide
    heads (keys not derived), 32 up to 256, 16 past (a step's keys and values of a 512-wide head then take 32 KiB, two
    stages within an SM's shared memory)."""
    return 64 if d <= 128 and plain else 32 if d <= 256 else 16


_ragged_plans = {}   # (owner, device, BLOCK_M, rows' tokens, positions and first tokens) -> (block map, metadata)


def _ragged_plan(device, block_m, starts, counts, positions, firsts):
    """The block map ([blocks][2] int32: the row, its block) and metadata ([rows][4] int64: first token, tokens, first
    position, first fresh position) of a ragged prompt launch, made once a set of rows (every layer of a step takes
    the same) and kept for the last 64 sets, the current owner's (release() drops them)."""
    key = (current(), str(device), int(block_m), tuple(starts), tuple(counts), tuple(positions), tuple(firsts))
    found = _ragged_plans.get(key)
    if found is None:
        blocks = [(r, b) for r, n in enumerate(counts) for b in range(-(-int(n) // block_m))]
        if not blocks:
            raise ValueError("a ragged prompt launch holds at least one token")
        meta = torch.tensor([[s, n, p, f] for s, n, p, f in zip(starts, counts, positions, firsts)], dtype=torch.int64)
        found = (torch.tensor(blocks, dtype=torch.int32).to(device, non_blocking=True), meta.to(device, non_blocking=True))
        if len(_ragged_plans) >= 64:
            _ragged_plans.pop(next(iter(_ragged_plans)))
        _ragged_plans[key] = found
    return found


def prefill_rows(q, key_pages, value_pages, kind, tables, starts, counts, positions, page, *, key_scales=None,
                 value_scales=None, multipliers=(1.0, 1.0), scale=None, out=None, lse=None, int8_qk=False, fresh=None,
                 sinks=None, sliding=0):
    """Several sequences' prompt chunks in one launch of the prompt reader (structure "prefill"): row i's queries
    q[starts[i] : starts[i] + counts[i]] at positions positions[i].. (host ints, their keys and values written), its
    page table tables[i] (int32 [rows][width]), causal; out and lse as prefill() writes them. fresh: (keys, values)
    [tokens][kv_heads][dim] in q's dtype of the whole call, each row's own positions from them (the earlier ones from
    the pages). Each row's tokens are the programs prefill() runs for the row alone (blocks of the row's own tokens,
    the same blocks of positions), so a token has the bits prefill() gives it; the knobs are those of the call's
    tokens together. Not with derived keys; not under a capture (the rows are host values)."""
    k_kind = _check_kind(kind, key_scales)
    _check_sinks(sinks, q)
    sliding = _check_sliding(sliding, None)
    if int8_qk and k_kind != 3:
        raise ValueError("int8_qk multiplies INT8 queries with INT8 keys: int8 pages only")
    T, hq, d = q.shape
    hkv = key_pages.shape[-2]
    if _width(value_pages.shape[-1], k_kind) != d:
        raise ValueError("prompt chunks read keys and values of one width")
    starts, counts, positions = [int(s) for s in starts], [int(c) for c in counts], [int(p) for p in positions]
    if not (len(starts) == len(counts) == len(positions) == tables.shape[0]) or tables.dim() != 2 or \
            tables.dtype != torch.int32 or tables.stride(1) != 1:
        raise ValueError("tables are int32 [rows][width], one row a chunk, as many as starts, counts and positions")
    if any(s < 0 or n < 1 or s + n > T for s, n in zip(starts, counts)):
        raise ValueError("each row's tokens lie in q")
    device = q.device
    out = torch.empty_like(q) if out is None else out
    kp, vp = _codes(key_pages, kind, device), _codes(value_pages, kind, device)
    ks = key_scales if key_scales is not None else _dummy(device)
    vs = value_scales if value_scales is not None else ks
    if fresh is not None:
        fk, fv = fresh[:2]
        if fk.shape != (T, hkv, d) or fv.shape != (T, hkv, d) or fk.stride(-1) != 1 or fv.stride(-1) != 1 or \
                fk.stride(1) != d or fv.stride(1) != d:
            raise ValueError(f"fresh keys and values are [{T}][{hkv}][{d}], each head row contiguous")
    else:
        fk = fv = q
    fixed = dict(HQ=hq, HKV=hkv, G=hq // hkv, D=d, PAGE=page, KIND=k_kind, HW_FP8=_hardware_fp8(device),
                 INT8_QK=int8_qk, LSE=lse is not None, POS_T=False, FRESH=fresh is not None, FIRST_T=False,
                 SINKS=sinks is not None, RAGGED=True)
    key = {"D": d, "HQ": hq, "HKV": hkv, "PAGE": int(page), "KIND": k_kind, "INT8": int(bool(int8_qk))}

    def call(tuned):
        blocks, meta = _ragged_plan(device, tuned["BLOCK_M"], starts, counts, positions, positions)
        args = (q, kp, vp, ks, vs, tables, out, lse if lse is not None else ks, tables, fk, fv, tables,
                sinks if sinks is not None else ks, sliding, T, 0, 0, float(scale if scale is not None else d ** -0.5),
                float(multipliers[0]), float(multipliers[1]), q.stride(0), q.stride(1), out.stride(0), out.stride(1),
                fk.stride(0), fv.stride(0))
        return ((blocks.shape[0], hq), args,
                dict(fixed, map_ptr=blocks, meta_ptr=meta, tab_stride=tables.stride(0), BLOCK_M=tuned["BLOCK_M"],
                     BLOCK_N=tuned["BLOCK_N"] or _prefill_block(d), num_warps=tuned["WARPS"],
                     num_stages=tuned["STAGES"] or (3 if int8_qk else 2)))
    _launch(_kernels._prefill_kernel, "prefill", key, T, call)
    return out


# -- low-precision prompt chunks (structure "low-prefill") ------------------------------------------------------------
LOW_QK = {"int8": 8, "fp4": 4, "fp8": 9, "fp8x1": 10}   # the tuning key's numbers
LOW_PV = {"fp8": 8, "16": 16}
LOW_GROUPS = (32, 64, 128)   # positions a group: the FP8 products' k-step needs 32 at least
LOW_CODES = {"fp8": 2, "fp8x1": 1}   # the qk that multiply the pages' codes as stored: the E4M3 terms a query takes
LOW_FP8_KINDS = ("fp8", "fp8:row")   # their page kinds


def low_group(qk, head_dim):
    """The positions a group of a low-precision chunk: 64; 32 for qk "fp8" past 128-wide heads (a warp's share of them)."""
    return 32 if qk == "fp8" and head_dim > 128 else 64


def low_prompt(head_dim, value_dim, dtype, kind, qk, pv, device, group=None):
    """None where prefill_low serves prompt chunks of these heads, query dtype, page kind and arithmetic on `device`,
    else why not, a sentence. The feature checks: a CUDA GPU of compute capability 8.0 or newer (INT8 tensor cores);
    pv "fp8" where the GPU multiplies FP8 (8.9 on); qk "fp4" where it multiplies block-scaled FP4 (10.0 on: elsewhere
    Triton's dot_scaled emulates it in BF16, slower than the 8-bit form beside it). Heads of one width, a power of two
    from 32 to 256, 16-bit queries. qk "fp8" and "fp8x1" (the CUDA tile of cuda_low.cu) multiply the codes
    FP8 pages store: those page kinds, pv "fp8", low_group()'s groups, 64-, 128- or 256-wide heads and BF16 queries."""
    if qk not in LOW_QK or pv not in LOW_PV:
        return f"qk is {' or '.join(LOW_QK)} and pv {' or '.join(LOW_PV)}, not {qk!r} and {pv!r}"
    group = low_group(qk, head_dim) if group is None else group
    if group not in LOW_GROUPS:
        return f"group is one of {LOW_GROUPS}, not {group}"
    if kind not in KINDS:
        return f"page kinds are {', '.join(KINDS)}, not {kind!r}"
    if value_dim != head_dim or head_dim not in (32, 64, 128, 256):
        return "low-precision prompt chunks read keys and values of one width, a power of two from 32 to 256"
    if dtype not in (torch.bfloat16, torch.float16):
        return "low-precision prompt chunks take 16-bit queries"
    if qk in LOW_CODES:
        if kind not in LOW_FP8_KINDS or pv != "fp8" or group != low_group(qk, head_dim):
            return (f"qk {qk} multiplies the codes of {' and '.join(LOW_FP8_KINDS)} pages, with pv fp8 and groups of "
                    f"{low_group(qk, head_dim)} at this width")
        if head_dim not in CUDA_WIDTHS or dtype != torch.bfloat16:
            return f"qk {qk} takes 64-, 128- or 256-wide heads and BF16 queries"
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return "low-precision prompt chunks run on CUDA GPUs (elsewhere: attention-state's torch form)"
    capability = _capability(device)[0]
    if capability < (8, 0):
        return "INT8 tensor cores need compute capability 8.0 or newer"
    if pv == "fp8" and not _hardware_fp8(device):
        return "FP8 P V needs FP8 tensor cores (compute capability 8.9 or newer): pv 16"
    if qk in LOW_CODES and not _hardware_fp8(device):
        return "FP8 Q K^T needs FP8 tensor cores (compute capability 8.9 or newer): qk int8"
    if qk == "fp4" and capability[0] < 10:
        return "FP4 queries and keys need block-scaled FP4 tensor cores (compute capability 10.0 or newer): qk int8"
    return None


def prefill_low(q, key_pages, value_pages, kind, table, position, page, *, qk="int8", pv="fp8", group=None,
                key_scales=None, value_scales=None, multipliers=(1.0, 1.0), scale=None, out=None, lse=None,
                fresh=None, sinks=None, workspace=None):
    """A prompt chunk of one sequence as prefill() takes it (q [T][heads][dim] at positions position.., an int or a
    one-element int64 device tensor; table [pages] int32; fresh (keys, values) or (keys, values, first); sinks; out
    and lse), in low precision (the module's "Low-precision prompt chunks"): qk "int8", "fp4", "fp8" or "fp8x1" (the
    stored FP8 codes as they are, a query as two E4M3 terms or as one, structure "cuda-low-prefill"; no fresh rows), pv
    "fp8" or "16", `group` positions a group (32, 64 or 128: the arithmetic's own, not a knob; low_group()'s without
    one). No sliding window, distance bias or derived keys (prefill serves those). workspace: an FP32 tensor for the
    ranges' states of a qk "fp8" or "fp8x1" chunk past LOW_RANGE positions (low_floats a token; a chunk it does not hold
    whole runs in several launches), else the module's. ValueError where low_prompt() refuses the call."""
    k_kind = _check_kind(kind, key_scales)
    _check_sinks(sinks, q)
    T, hq, d = q.shape
    hkv = key_pages.shape[-2]
    dv = _width(value_pages.shape[-1], k_kind)
    group = low_group(qk, d) if group is None else group
    why = low_prompt(d, dv, q.dtype, kind, qk, pv, q.device, group)
    if why:
        raise ValueError(f"prefill_low: {why}")
    if hq % hkv:
        raise ValueError("query heads are a multiple of the KV heads")
    device = q.device
    out = torch.empty_like(q) if out is None else out
    if qk in LOW_CODES:
        if fresh is not None:
            raise ValueError(f"prefill_low: qk {qk} reads every position from the pages (no fresh rows)")
        return _prefill_low_cuda(q, key_pages, value_pages, k_kind, table, position, page, key_scales, value_scales,
                                 multipliers, scale, out, lse, sinks, workspace, qk)
    kp, vp = _codes(key_pages, kind, device), _codes(value_pages, kind, device)
    ks = key_scales if key_scales is not None else _dummy(device)
    vs = value_scales if value_scales is not None else ks
    on_device = torch.is_tensor(position)
    first = 0
    if fresh is not None:
        fk, fv = fresh[:2]
        first = fresh[2] if len(fresh) > 2 else position
        if fk.shape != (T, hkv, d) or fv.shape != (T, hkv, d) or fk.stride(-1) != 1 or fv.stride(-1) != 1 or                 fk.stride(1) != d or fv.stride(1) != d:
            raise ValueError(f"fresh keys and values are [{T}][{hkv}][{d}], each head row contiguous")
    else:
        fk = fv = q
    first_t = torch.is_tensor(first)
    args = (q, kp, vp, ks, vs, table, out, lse if lse is not None else ks, position if on_device else table, fk, fv,
            first if first_t else table, sinks if sinks is not None else ks, T,
            0 if on_device else int(position), 0 if first_t else int(first),
            float(scale if scale is not None else d ** -0.5), float(multipliers[0]), float(multipliers[1]),
            q.stride(0), q.stride(1), out.stride(0), out.stride(1), fk.stride(0), fv.stride(0))
    fixed = dict(HQ=hq, HKV=hkv, G=hq // hkv, D=d, GROUP=int(group), PAGE=page, KIND=k_kind,
                 HW_FP8=_hardware_fp8(device), QK=LOW_QK[qk], PV8=pv == "fp8", LSE=lse is not None, POS_T=on_device,
                 FRESH=fresh is not None, FIRST_T=first_t, SINKS=sinks is not None)
    key = {"D": d, "HQ": hq, "HKV": hkv, "PAGE": int(page), "KIND": k_kind, "QK": LOW_QK[qk], "PV": LOW_PV[pv],
           "GROUP": int(group)}
    rows = T * (hq // hkv)

    def call(tuned):
        return ((triton.cdiv(rows, tuned["BLOCK_M"]), hkv), args,
                dict(fixed, BLOCK_M=tuned["BLOCK_M"], num_warps=tuned["WARPS"], num_stages=tuned["STAGES"] or 2))
    selected = "low-prefill" in (getattr(_crit_tuning, "SELECTED", None) or ())
    fit.fitted(lambda tuned: _crit_tuning.launch(_low._low_prefill_kernel, "low-prefill", key, tuned, call),
               _knobs("low-prefill", key, T), _low_smaller, LOW_FITTED,
               (tuple(sorted(key.items())), fixed["LSE"], fixed["POS_T"], fixed["FRESH"], fixed["SINKS"], device.index),
               selected)
    return out


class _LowParams(ctypes.Structure):
    """cuda_low.cu's LowParams, field for field."""
    _fields_ = ([(n, ctypes.c_void_p) for n in ("q", "kp", "vp", "ks", "vs", "table", "first", "out", "lse", "sinks",
                                              "part_out", "part_state")]
                + [(n, ctypes.c_longlong) for n in ("stride_qt", "stride_qh", "stride_ot", "stride_oh", "first0")]
                + [(n, ctypes.c_int) for n in ("cols", "hq", "hkv", "page", "ranges", "terms")]
                + [(n, ctypes.c_float) for n in ("scale", "k_mult", "v_mult", "pad")])


def _low_lib(device, k_kind, d):
    """The library of cuda_low.cu's tile for a page kind and head width, compiled by the build on first use."""
    key = ("low", str(device), k_kind, d)
    lib = _cuda_libs.get(key)
    if lib is None:
        lib = _crit_cuda.library(device, T=0, KIND=k_kind, D=d, DV=d, W=0, S=0, VS=0, B=0, L=0, Q=1)
        lib.crit_cl_launch.argtypes = [ctypes.POINTER(_LowParams), ctypes.c_void_p]
        lib.crit_cl_launch.restype = ctypes.c_int
        lib.crit_cl_error.argtypes, lib.crit_cl_error.restype = [ctypes.c_int], ctypes.c_char_p
        if lib.crit_cl_params_size() != ctypes.sizeof(_LowParams) or lib.crit_cl_range() != LOW_RANGE:
            raise RuntimeError("cuda_low.cu's LowParams or RANGE and the package's _LowParams or LOW_RANGE differ")
        _cuda_libs[key] = lib
    return lib


LOW_RANGE = 32768   # positions a program of cuda_low.cu's tile reads (its RANGE: the arithmetic's own, not a knob)


def low_floats(heads, value_dim, positions):
    """The FP32 floats a token of a qk "fp8" or "fp8x1" chunk takes in prefill_low's workspace over a table of `positions`
    positions: each range's output (BF16), maximum and sum; 0 where one range holds them."""
    ranges = -(-int(positions) // LOW_RANGE)
    return ranges * heads * (value_dim // 2 + 2) if ranges > 1 else 0


def _prefill_low_cuda(q, key_pages, value_pages, k_kind, table, position, page, ks, vs, multipliers, scale, out, lse,
                      sinks, workspace=None, qk="fp8"):
    """prefill_low(..., qk="fp8" or "fp8x1", pv="fp8"): the chunk through cuda_low.cu's tile, each tile's positions in
    ranges of LOW_RANGE (as many as the table holds where the position is read on the device), their states in the workspace."""
    T, hq, d = q.shape
    device = q.device
    _cuda_rows_ok(q, out)
    if not _aligned16(key_pages, value_pages):
        raise ValueError("cuda launches take pages 16-byte aligned")
    table = _as(table, torch.int32)
    P = _LowParams()
    P.q, P.kp, P.vp, P.table, P.out = (t.data_ptr() for t in (q, key_pages, value_pages, table, out))
    if ks is not None:
        P.ks, P.vs = ks.data_ptr(), vs.data_ptr()
    on_device = torch.is_tensor(position)
    if on_device:
        position = _as(position, torch.int64)
    if sinks is not None:
        P.sinks = sinks.data_ptr()
    P.stride_qt, P.stride_qh, P.stride_ot, P.stride_oh = q.stride(0), q.stride(1), out.stride(0), out.stride(1)
    P.hq, P.hkv, P.page, P.terms = hq, key_pages.shape[-2], int(page), LOW_CODES[qk]
    P.scale = float(scale if scale is not None else d ** -0.5) * attention_softmax.LOG2E
    P.k_mult, P.v_mult = float(multipliers[0]), float(multipliers[1])
    positions = table.numel() * int(page) if on_device else int(position) + T
    floats, most = low_floats(hq, d, positions), T
    P.ranges = max(1, -(-positions // LOW_RANGE)) if floats else 1
    if floats:
        given = workspace is not None and workspace.dtype == torch.float32 and workspace.numel() >= floats
        most = min(T, workspace.numel() // floats) if given else T
        states = workspace if given else _low_states.take(device, floats * most)
        P.part_state = states.data_ptr()
        P.part_out = P.part_state + 8 * P.ranges * most * hq
    lib = _low_lib(device, k_kind, d)
    stream = torch.cuda.current_stream(device).cuda_stream
    for t in range(0, T, most):   # (a row's bits do not follow its launch)
        P.cols = min(most, T - t)
        P.q, P.out = q[t:].data_ptr(), out[t:].data_ptr()
        if lse is not None:
            P.lse = lse[t:].data_ptr()
        if on_device:
            P.first, P.first0 = position.data_ptr(), t
        else:
            P.first0 = int(position) + t
        with torch.cuda.device(device):
            err = lib.crit_cl_launch(ctypes.byref(P), ctypes.c_void_p(stream))
        if err:
            raise RuntimeError(f"paged-kv-attention cuda-low-prefill launch: {lib.crit_cl_error(err).decode()}")
    return out


# (geometry, knobs) -> the low-prefill knobs that fit the device's shared memory (crit_kcore.fit)
LOW_FITTED = {}


def _low_smaller(knobs):
    """The low-prefill or prefill knobs one step smaller in shared memory: a pipeline stage fewer (STAGES 0 is two),
    else half the rows a tile (on GPUs without warpgroup MMA a row's bits do not follow the tile), or None at one stage
    and 32 rows."""
    stages = int(knobs["STAGES"]) or 2
    if stages > 1:
        return {**knobs, "STAGES": stages - 1}
    if int(knobs["BLOCK_M"]) > 32:
        return {**knobs, "BLOCK_M": int(knobs["BLOCK_M"]) // 2}
    return None
