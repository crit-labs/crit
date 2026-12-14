"""Projections of 1 to 64 activation rows on tensor cores in one fixed tile, from crit's quantized-projections
technique: an NVFP4, FP8, MXFP8 or BF16 matrix [N][K] times BF16 rows [M][K], the activations used as they are
(weight only: W4A16, W8A16) or quantized as a prompt's are (FP8 per row: W8A8; NVFP4 per 16-value block: W4A4), FP32
sums. Every value enters mma.m16n8k16 exactly (BF16 operands, FP32 accumulate) and each weight is read once a call.
The order of every output's sum depends on N, K and `splits` only, and plan()'s splits on the matrix only
(order_splits: the shipped table's count for the shape, else its rule; the same on every device and in every tuning): a row gets the same bits alone, in a decode call of up to
16 rows, in a prompt's tile of any length, on any GPU. plan() picks `groups` and `warps` (speed only) from the build's
tuning for the matrix (kernel.json's structures decode-tile and fp4-tile).

Quantized activations go through a pre-pass into `scratch` (scratch_bytes); splits > 1 store their partial sums in
`partial` (partial_elements) and a launch after the tiles' adds them in split order (acts nvfp4_mma: a row tile's last
CTA, by one int32 counter a row tile in `counters`, row_tiles(N, 1, warps): calls of more than 32 rows take one group
a warp; zeros, left zero; mm_rows takes both buffers whatever the acts). Calls that share those buffers run in stream order; nothing allocates and nothing waits for the host, so a CUDA graph captures a
call. The activations' quantizers alone (quantize_fp8_rows, quantize_nvfp4) give a provider's GEMM the same
activations (cuBLASLt's FP8 and NVFP4 block-scaled GEMMs for prompt rows).

Matrices as checkpoints store them: NVFP4 codes [N][K / 2] uint8 (element 2i in the low nibble of byte i), E4M3 block
scales [N][K / 16] row major or in cuBLASLt's 128 x 4 tiled layout (blocked), row_scale [N] FP32: one over each row's
global scale. FP8: E4M3 codes [N][K] and row_scale [N]. MXFP8: E4M3 codes [N][K] and E8M0 scales [N][K / 32]. BF16
[N][K]. INT4 with a zero point a group (int4_zp: AWQ, GPTQ in crit's rows, decode-gemv's repack_awq / repack_gptq):
codes [N][K / 2] uint8 (unsigned, element 2i in the low nibble of byte i), FP16 scales and uint8 zeros [N][K / group]
(the group a multiple of 32 dividing K), a value (code - zero) * scale: it does not fit BF16, so the decoder gives it as
two BF16 parts and each MMA runs twice (hi, then lo), every product exact; BF16 activations. K is a multiple of 32."""
import math

import torch

from ._crit_formats import ops_for
from ._crit_tuning import knobs
from ._ops import ops
from .orders import ORDERS

WEIGHTS = {"nvfp4": 0, "fp8": 1, "mxfp8": 2, "bf16": 3, "int4_zp": 4}
ACTS = {"bf16": 0, "fp8_rows": 1, "nvfp4": 2, "nvfp4_mma": 3}
FP4_STEP = 128     # K the FP4 MMA's step covers (its splits are of these steps)
MAX_ROWS = 64     # activation rows a call takes
STEP = 32         # K is a multiple of it
VALUES = {name: int(ops.step_values(code)) for name, code in WEIGHTS.items()}   # K a step takes (the kernel's)
MAX_WARPS, MAX_SPLITS = 4, 32
WARPS = 4          # warps a CTA, each its own 16 x groups matrix rows
PROMPT_TOKENS = 64   # activation rows a CTA of mm_prompt takes, untuned (structure prompt-tile's PT)
QUANTIZED = ("fp8_rows",)   # the acts mm_rows and mm_prompt take already quantized (act_scale)

__all__ = ["ACTS", "FP4_STEP", "ORDERS", "MAX_ROWS", "PROMPT_TOKENS", "QUANTIZED", "STEP", "VALUES", "WEIGHTS", "eligible", "fp4_mma",
           "interleave_glu", "mm_prompt", "mm_rows", "order_splits", "partial_elements", "plan", "prompt_ctas", "quantize_fp8_rows", "quantize_nvfp4", "row_tiles",
           "scratch_bytes"]


def eligible(rows: int, columns: int) -> bool:
    """Whether mm_rows takes a matrix of this shape (K a multiple of STEP)."""
    return rows >= 1 and columns >= STEP and columns % STEP == 0


# The sums' order: a matrix's splits of K, each a chain from zero, added in split order (every tile of this kernel and
# its prompt tiles, mm_rows and mm_prompt alike). It is a function of the matrix alone, never of the device, the build's
# tuning or the row count, so every GPU and every tuning gives an output the same bits: the shipped table's count for
# the shape (orders.ORDERS, chosen once by benchmarks/order_sweep.py as the count whose decode calls cost least), else
# the fewest splits whose canonical tiles (64 matrix rows each: one 16-row group a warp, WARPS warps) reach ORDER_CTAS
# CTAs, at least two steps of K a split, at most MAX_SPLITS. Neither tunes per device: a GPU with more or fewer
# resident CTAs runs the same splits.
ORDER_CTAS = 512


def order_splits(rows: int, columns: int, weights: str, acts: str = "bf16") -> int:
    """The splits of K that fix the order of every output's sum for a rows x columns matrix of `weights` (with
    `acts`): the shipped table's (orders.ORDERS, keyed by weights, the MMA, N and K), else ORDER_CTAS's rule; the
    same on every device and in every tuning."""
    mma = "fp4" if acts == "nvfp4_mma" else "bf16"
    found = ORDERS.get((weights, mma, int(rows), int(columns)))
    if found is not None:
        return int(found)
    steps = columns // FP4_STEP if acts == "nvfp4_mma" else math.ceil(columns / VALUES[weights])
    tiles = row_tiles(rows, 1, WARPS)
    return max(1, min(math.ceil(ORDER_CTAS / tiles), max(1, steps // 2), MAX_SPLITS))


def plan(rows: int, columns: int, weights: str, device=None, acts: str = "bf16"):
    """(groups, warps, splits) for a rows x columns matrix of `weights` (with `acts`) on `device`. splits, the sums'
    order, is order_splits(): the matrix's alone, never the device's or the tuning's (a swept tuning that changed the
    splits changed the outputs' bits, and two GPUs gave the same engine two answers). groups and warps change no bits:
    the build's tuning for the matrix (structure fp4-tile for acts nvfp4_mma, else decode-tile; one plan for every row
    count), else one 16-row group a warp and WARPS warps a CTA. `device` is kept for callers; the plan does not
    depend on it."""
    if weights not in WEIGHTS:
        raise ValueError(f"weights are {', '.join(WEIGHTS)}, not {weights!r}")
    if not eligible(rows, columns):
        raise ValueError(f"mm_rows takes K a multiple of {STEP}, not {columns}")
    if acts == "nvfp4_mma" and (weights != "nvfp4" or columns % FP4_STEP):
        raise ValueError(f"the FP4 MMA takes NVFP4 weights with K a multiple of {FP4_STEP}, not {weights} x {columns}")
    if acts == "nvfp4_mma":
        tuned = knobs("fp4-tile", {"N": rows, "K": columns}, 1)
        groups = 1
    else:
        tuned = knobs("decode-tile", {"weights": WEIGHTS[weights], "N": rows, "K": columns}, 1)
        groups = tuned["GROUPS"]
    return groups, tuned["WARPS"], order_splits(rows, columns, weights, acts)


def row_tiles(rows: int, groups: int, warps: int) -> int:
    return math.ceil(rows / (16 * groups * warps))


def scratch_bytes(tokens: int, columns: int, acts: str = "fp8_rows") -> int:
    """Bytes of scratch quantized activations take for `tokens` rows of `columns` (acts nvfp4_mma: their codes and
    blocked scales, rows padded to 128)."""
    if acts == "nvfp4_mma":
        return int(ops.fp4_scratch_bytes(tokens, columns))
    return (tokens * columns * 2 + 15) // 16 * 16 + tokens * 4


def fp4_mma(device=None) -> bool:
    """Whether acts nvfp4_mma (the activations in NVFP4 on the block-scaled FP4 MMA) runs on `device` with this build:
    the sm_120 family (sm_120a, sm_121a code). The first call per device runs a probe kernel and waits for it."""
    device = torch.device(device or "cuda")
    return device.type == "cuda" and bool(ops.fp4_mma(torch.empty(0, device=device)))


def partial_elements(tokens: int, rows: int, splits: int) -> int:
    return splits * tokens * rows if splits > 1 else 0


def mm_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, weights: str, scales=None, row_scale=None,
            acts: str = "bf16", input_scale: float = 1.0, blocked: bool = False, groups: int = 1, warps: int = WARPS,
            splits: int = 1, scratch=None, partial=None, counters=None, zeros=None, group: int = 0, glu: bool = False,
            act_scale=None):
    """out [M][N] (FP32, BF16 or FP16) = x [M][K] (M 1..64, BF16, rows on 16-byte boundaries) times the matrix w.
    acts: bf16 (x as it is), fp8_rows (FP8 weights: each row in E4M3 by its own scale amax * fp32(1 / 448), at least
    1e-12; out = sum * row_scale * the row's scale), nvfp4 (NVFP4 weights: each 16-value block in E2M1 under
    input_scale, the block scale e4m3(min(amax * fp32(1 / 6) * input_scale, 448)), multiplied as BF16 values; out =
    sum * row_scale * fp32(1 / input_scale)), nvfp4_mma (the same NVFP4 activations multiplied as codes with their
    block scales on the FP4 MMA, NVFP4 weights with blocked scales, K a multiple of FP4_STEP, where fp4_mma(); its own
    order). groups, warps, splits: plan()'s (with the acts). int4_zp weights: scales FP16 and zeros uint8 [N][K /
    group]. glu: w holds an MLP's gate and up rows interleaved by eights (interleave_glu), N a multiple of 16, and
    out [M][N / 2] is silu(gate) * up of the two projections as they would be stored (each rounded to out's dtype),
    one rounding after the product. act_scale (FP32 [M], acts fp8_rows: QUANTIZED): x holds the rows as the
    quantizer gives them, each E4M3 value in BF16 (what quantize_fp8_rows' codes decode to), and act_scale their
    scales, written by the kernel that made the rows: the call launches no pre-pass and takes no scratch, and every
    output has the bits it has with x the unquantized rows."""
    ops_for(weights).mm_rows(x, w, scales, row_scale, WEIGHTS[weights], ACTS[acts], float(input_scale), blocked, groups, warps,
                splits, scratch, partial, counters, out, zeros, int(group), int(bool(glu)), act_scale)
    return out


def mm_prompt(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, weights: str, scales=None, row_scale=None,
              acts: str = "bf16", input_scale: float = 1.0, blocked: bool = False, splits: int = 1, scratch=None,
              zeros=None, group: int = 0, glu: bool = False, partial=None, counters=None, act_scale=None):
    """out [M][N] = x [M][K] times the matrix w for any number of rows M >= 1 (the prompt tile), every element with
    the bits mm_rows gives it for the same matrix, acts and splits (plan()'s, the matrix's): a prompt row equals the
    same row decoded alone or batched, so a prompt's tokens score as they are served. Each decoded weight serves
    PROMPT_TOKENS rows a CTA (a GEMM's reuse); quantized activations take scratch_bytes(M, K, acts) of scratch. acts
    nvfp4_mma (NVFP4 weights with blocked scales, K a multiple of FP4_STEP, where fp4_mma()): the FP4 prompt tile, every
    element with the bits mm_rows gives it on the FP4 MMA with plan(..., acts="nvfp4_mma")'s splits. glu: as
    mm_rows'. partial (FP32) and counters (int32 zeros, left zero), given together: with splits > 1, a tile's splits
    run in several CTAs (prompt_ctas) where the partial sums fit, each split's chain stored and added in split order,
    so the bits stay those of one CTA running them all; a short prompt or a narrow matrix then fills the GPU.
    act_scale: as mm_rows' (rows already quantized: no pre-pass, no scratch)."""
    ops_for(weights).mm_prompt(x, w, scales, row_scale, WEIGHTS[weights], ACTS[acts], float(input_scale), blocked, splits, scratch,
                  out, zeros, int(group), int(bool(glu)), partial, counters, act_scale)
    return out


def prompt_ctas(tokens: int, rows: int, columns: int, weights: str, acts: str = "bf16", splits: int = 1,
                partial_elements: int = 0, counters: int = 0) -> int:
    """The CTAs mm_prompt launches for `tokens` rows of a rows x columns matrix with this build's tuning, given a
    partial buffer of partial_elements FP32 elements and `counters` counters (its quantizing pre-pass not counted)."""
    return int(ops_for(weights).prompt_ctas(tokens, rows, columns, WEIGHTS[weights], ACTS[acts], splits, partial_elements,
                               counters))


def interleave_glu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """An MLP's gate and up rows [I][...] each (codes, row-major block scales, row scales, zero points, BF16 weights:
    any per-row tensor) as one matrix [2 I][...] interleaved by eights for glu: rows 16 j .. 16 j + 7 are gate rows
    8 j .. 8 j + 7, rows 16 j + 8 .. 16 j + 15 the up rows of the same eight. I a multiple of 8. Interleave NVFP4 block
    scales row major, then put them in the blocked layout."""
    if gate.shape != up.shape or gate.dim() < 1 or gate.shape[0] % 8:
        raise ValueError(f"gate and up rows of one shape, a multiple of 8 rows: {tuple(gate.shape)}, {tuple(up.shape)}")
    rest = gate.shape[1:]
    pairs = torch.stack((gate.reshape(-1, 8, *rest), up.reshape(-1, 8, *rest)), dim=1)
    return pairs.reshape(2 * gate.shape[0], *rest).contiguous()


def quantize_fp8_rows(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor):
    """q [M][K] (float8_e4m3fn or uint8) and scale [M] FP32: BF16 rows in E4M3, each by its own scale, as mm_rows'
    fp8_rows activations (any M and K)."""
    ops.quantize_fp8_rows(x, q.view(torch.uint8), scale)
    return q, scale


def quantize_nvfp4(x: torch.Tensor, input_scale: float, codes: torch.Tensor, scales: torch.Tensor):
    """codes [M][K / 2] (uint8 or float4_e2m1fn_x2) and scales (E4M3 bytes, cuBLASLt's 128 x 4 tiled layout of
    [M][K / 16], rows padded to 128 and blocks to 4, the padding zero): BF16 rows in NVFP4 under input_scale, as
    mm_rows' nvfp4 activations (K a multiple of 16)."""
    ops.quantize_nvfp4(x, float(input_scale), codes.view(torch.uint8), scales.view(torch.uint8))
    return codes, scales
