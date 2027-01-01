"""Projections of 1 to 64 activation rows on tensor cores in one fixed order a matrix, from crit's quantized-projections
technique: an NVFP4, FP8, MXFP8, BF16 or INT4 matrix [N][K] times BF16 rows [M][K], the activations used as they are
(weight only: W4A16, W8A16) or quantized as a prompt's are (FP8 per row: W8A8; NVFP4 per 16-value block: W4A4), FP32
sums. On mma.m16n8k16 every value enters exactly (BF16 operands, FP32 accumulate); acts fp8_mma and nvfp4_mma multiply
the quantized rows as codes on the FP8 and the block-scaled FP4 MMA, acts nvfp4_pair and fp8_pair a row as the sum of
two quantized ones there. Each weight is read once a launch. The order of
every output's sum is the matrix's alone (order_splits, the same on every device and in every tuning): a row gets the
same bits alone, in a decode call of up to 16 rows, in a prompt's tile of any length, on any GPU. The build's tuning
picks how a tile runs (speed only; kernel.json's structures decode-tile, fp8-tile and fp4-tile).

A sum's parts of K meet in its CTA's shared memory, so a call of up to 16 rows needs no buffer but `scratch`
(scratch_bytes) for the quantized activations of a pre-pass, where the tile does not quantize the rows itself
(owns_rows); a longer one, whose tile may run them in several CTAs, takes partial sums too (partial_elements,
counters). Calls that share buffers run in stream order; nothing allocates and nothing waits for the host, so a CUDA
graph captures a call. The activations' quantizers alone (quantize_fp8_rows, quantize_nvfp4) give a provider's GEMM the
same activations (cuBLASLt's FP8 and NVFP4 block-scaled GEMMs for prompt rows).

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
from ._ops import ops

WEIGHTS = {"nvfp4": 0, "fp8": 1, "mxfp8": 2, "bf16": 3, "int4_zp": 4}
ACTS = {"bf16": 0, "fp8_rows": 1, "nvfp4": 2, "nvfp4_mma": 3, "fp8_mma": 4, "nvfp4_pair": 5, "fp8_pair": 6}
PAIRS = {"nvfp4": "nvfp4_pair", "fp8": "fp8_pair"}   # weights -> the acts that take each row as two quantized ones
# K a step of the FP8 MMA, of the FP4 MMA and of FP8 pairs covers (their splits are of these steps)
FP8_STEP, FP4_STEP, PAIR_STEP = 256, 128, 64
CODE_STEPS = {"nvfp4_mma": FP4_STEP, "nvfp4_pair": FP4_STEP, "fp8_pair": PAIR_STEP}   # the code tiles' acts
MAX_ROWS = 64     # activation rows a call takes
STEP = 32         # K is a multiple of it
VALUES = {name: int(ops.step_values(code)) for name, code in WEIGHTS.items()}   # K a step of the BF16 MMA takes
PROMPT_TOKENS = 64   # activation rows a CTA of mm_prompt takes, untuned (structure prompt-tile's PT)
QUANTIZED = ("fp8_rows", "fp8_mma")   # the acts mm_rows takes already quantized (act_scale)
EPILOGUES = ("silu_gates", "stream_sum")   # the functions mm_rows finishes its products with (epilogue)
STREAM_PARTS = (2, 4)       # the streams stream_sum takes, each of a multiple of 8 values

__all__ = ["ACTS", "CODE_STEPS", "EPILOGUES", "FP4_STEP", "FP8_STEP", "MAX_ROWS", "PAIRS", "PAIR_STEP", "PROMPT_TOKENS",
           "QUANTIZED", "STEP", "STREAM_PARTS", "VALUES", "WEIGHTS", "eligible", "fp4_mma", "fp8_mma", "interleave_glu",
           "mm_prompt", "mm_rows", "order_splits", "owns_rows", "pair_mma", "partial_elements", "plan", "prompt_ctas", "quantize_fp8_rows",
           "quantize_nvfp4", "quantize_nvfp4_rows", "row_tiles", "scratch_bytes"]


def eligible(rows: int, columns: int) -> bool:
    """Whether mm_rows takes a matrix of this shape (K a multiple of STEP)."""
    return rows >= 1 and columns >= STEP and columns % STEP == 0


# The sums' order: a matrix's splits of K, each a chain from zero, added in split order (every tile of this kernel and
# its prompt tiles, mm_rows and mm_prompt alike). It is a function of the matrix and the instruction alone, never of the
# device, the build's tuning or the row count, so every GPU and every tuning gives an output the same bits. A chain is a
# warp's work, one MMA after another, so a sum takes many short ones: as many as leave every chain of the matrix a warp
# of its own in ORDER_CTAS CTAs of ORDER_WARPS warps, what a large GPU runs at once (a second round of chains costs more
# than shorter ones save; a smaller GPU's warps take several chains each), each of a step or more, two on the FP8 and
# FP4 MMAs, whose steps are a few MMAs; then the fewest that are no longer than those.
ORDER_WARPS, ORDER_CTAS = 16, 170


def order_splits(rows: int, columns: int, weights: str, acts: str = "bf16") -> int:
    """The splits of K that fix the order of every output's sum for a rows x columns matrix of `weights` (with
    `acts`), the same on every device and in every tuning."""
    if weights not in WEIGHTS:
        raise ValueError(f"weights are {', '.join(WEIGHTS)}, not {weights!r}")
    if not eligible(rows, columns):
        raise ValueError(f"mm_rows takes K a multiple of {STEP}, not {columns}")
    if acts == "fp8_mma" and weights != "fp8":
        raise ValueError(f"the FP8 MMA takes FP8 weights, not {weights}")
    if acts == "nvfp4_mma" and (weights != "nvfp4" or columns % FP4_STEP):
        raise ValueError(f"the FP4 MMA takes NVFP4 weights with K a multiple of {FP4_STEP}, not {weights} x {columns}")
    if acts in PAIRS.values() and (PAIRS.get(weights) != acts or columns % CODE_STEPS[acts]):
        raise ValueError(f"{acts} takes {'NVFP4' if acts == 'nvfp4_pair' else 'FP8'} weights with K a multiple of "
                         f"{CODE_STEPS[acts]}, not {weights} x {columns}")
    step = {"fp8_mma": FP8_STEP, **CODE_STEPS}.get(acts)
    step, least = (step, 2) if step else (VALUES[weights], 1)
    steps, groups, splits = math.ceil(columns / step), math.ceil(rows / 16), 1
    for more in range(2, min(ORDER_WARPS, steps // least) + 1):
        if math.ceil(groups / (ORDER_WARPS // more)) <= ORDER_CTAS:
            splits = more
    return math.ceil(steps / math.ceil(steps / splits))


def partial_elements(tokens: int, rows: int, splits: int, acts: str = "bf16") -> int:
    """The FP32 elements of `partial` that hold the partial sums of a call of `tokens` rows for a matrix of `rows` rows in
    `splits` splits of K, whatever the build's tuning: 0 where the call takes none (up to 16 rows, whose sums meet in
    shared memory; one split; acts fp8_mma, which has no prompt tile). A call given fewer runs more of the splits in one
    CTA."""
    if tokens <= 16 or splits < 2 or acts == "fp8_mma":
        return 0
    codes = tokens * (2 if acts in PAIRS.values() else 1)   # a pair's tile sums both of its code rows
    return splits * math.ceil(rows / 512) * 512 * math.ceil(codes / 128) * 128


# An engine keeps the copies of quantized-projections and gguf-projections it was built with, and they run on the
# installed crit's kernel. Those of crit 0.33 and before plan a call's CTAs and counters with these two; the tile
# chooses its CTAs itself.
def plan(rows: int, columns: int, weights: str, device=None, acts: str = "bf16"):
    """(groups, warps, splits): the splits are order_splits(), and mm_rows reads neither of the others."""
    return 0, 0, order_splits(rows, columns, weights, acts)


def row_tiles(rows: int, groups: int, warps: int) -> int:
    """The counters a call of up to 16 rows takes: none."""
    return 0


def scratch_bytes(tokens: int, columns: int, acts: str = "fp8_rows") -> int:
    """Bytes of scratch the quantized activations of `tokens` rows of `columns` take (0 for acts bf16)."""
    return int(ops.scratch_bytes(tokens, columns, ACTS[acts]))


def fp4_mma(device=None) -> bool:
    """Whether acts nvfp4_mma (the activations in NVFP4 on the block-scaled FP4 MMA) runs on `device` with this build:
    the sm_120 family (sm_120a, sm_121a code)."""
    device = torch.device(device or "cuda")
    return device.type == "cuda" and bool(ops.fp4_mma(torch.empty(0, device=device)))


def fp8_mma(device=None) -> bool:
    """Whether acts fp8_mma (the rows in E4M3 on the FP8 MMA) runs on `device` with this build: compute capability 8.9
    on."""
    device = torch.device(device or "cuda")
    return device.type == "cuda" and bool(ops.fp8_mma(torch.empty(0, device=device)))


def pair_mma(weights: str, device=None) -> bool:
    """Whether the acts PAIRS[weights] run on `device` with this build (NVFP4 where fp4_mma(); FP8 on the sm_120
    family too)."""
    device = torch.device(device or "cuda")
    if weights not in PAIRS or device.type != "cuda":
        return False
    return fp4_mma(device) if weights == "nvfp4" else bool(ops.fp8_pair(torch.empty(0, device=device)))


def mm_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, weights: str, scales=None, row_scale=None,
            acts: str = "bf16", input_scale: float = 1.0, blocked: bool = False, groups: int = 0, warps: int = 0,
            splits: int = 1, scratch=None, partial=None, counters=None, zeros=None, group: int = 0, glu: bool = False,
            act_scale=None, epilogue=None):
    """out [M][N] (FP32, BF16 or FP16) = x [M][K] (M 1..64, BF16, rows on 16-byte boundaries) times the matrix w.
    acts: bf16 (x as it is), fp8_rows (FP8 weights: each row in E4M3 by its own scale amax * fp32(1 / 448), at least
    1e-12; out = sum * row_scale * the row's scale), nvfp4 (NVFP4 weights: each 16-value block in E2M1 under
    input_scale, the block scale e4m3(min(amax * fp32(1 / 6) * input_scale, 448)), multiplied as BF16 values; out =
    sum * row_scale * fp32(1 / input_scale)), fp8_mma (fp8_rows' activations multiplied as codes on the FP8 MMA, where
    fp8_mma()), nvfp4_mma (nvfp4's multiplied as codes with their block scales on the FP4 MMA, NVFP4 weights with
    blocked scales, K a multiple of FP4_STEP, where fp4_mma()), nvfp4_pair and fp8_pair (each row as the sum of two
    quantized rows under the row's own scale, the second the first's error quantized again, both multiplied as codes:
    BF16's precision, almost, at the FP4 and FP8 MMA's rates; where pair_mma(weights); no input_scale); each instruction
    has an order of its own. splits:
    order_splits() with the acts. int4_zp weights: scales FP16 and zeros uint8 [N][K / group]. glu: w holds an MLP's
    gate and up rows interleaved by eights (interleave_glu), N a multiple of 16, and out [M][N / 2] is silu(gate) * up
    of the two projections as they would be stored (each rounded to out's dtype), one rounding after the product.
    act_scale (FP32 [M], acts of QUANTIZED): x holds the rows as the quantizer gives them, each E4M3 value in BF16
    (what quantize_fp8_rows' codes decode to), for fp8_mma those codes, and act_scale their scales, written by the
    kernel that made the rows: the call launches no pre-pass and takes no scratch, and every output has the bits it has
    with x the unquantized rows. epilogue: a function of the products (EPILOGUES) applied in the call's own launch, with
    the bits fused-norms' kernel gives after the plain call with a BF16 out:
    ("silu_gates", rank, divisor, scale, gates) gives out [M][rank] and gates [M][N - rank] FP32 (None at rank N) as
    fused_norms.silu_gates(products, rank, divisor, scale); ("stream_sum", streams, act, scale), streams BF16
    [M][S][N / S] (S in STREAM_PARTS) and act a code of crit_kcore.epilogue, gives out [M][N / S] as
    fused_norms.stream_sum(streams, the products as its gates, scale=scale). partial and counters: mm_prompt's, for a call
    of more than 16 rows, which the tuning gives the prompt tile where that is faster (knob COLS): one without them stays
    on the row tile where the matrix has several splits. groups and warps: what an older caller plans (plan()); nothing
    reads them."""
    finish = {"epilogue": 1} if glu else _epilogue(epilogue) if epilogue is not None else {}
    ops_for(weights).mm_rows(x, w, scales, row_scale, WEIGHTS[weights], ACTS[acts], float(input_scale), blocked,
                             splits, scratch, out, zeros, int(group), act_scale, partial=partial, counters=counters,
                             **finish)
    return out


def _epilogue(epilogue):
    """mm_rows' epilogue as its op's arguments (mma_rows.h's enum Epilogue)."""
    name = epilogue[0]
    if name == "silu_gates":
        _, rank, divisor, scale, gates = epilogue
        inverse = 1.0 / float(torch.tensor(float(divisor), dtype=torch.float32))   # rounded to FP32 by the op
        return {"epilogue": 2, "rank": int(rank), "inverse": inverse, "factor": float(scale), "gates": gates}
    if name == "stream_sum":
        _, streams, act, scale = epilogue
        return {"epilogue": 3, "parts": int(streams.shape[1]), "factor": float(scale), "streams": streams,
                "gate_act": int(act)}
    raise ValueError(f"mm_rows takes the epilogues {', '.join(EPILOGUES)}, not {name!r}")


def owns_rows(tokens: int, rows: int, columns: int, weights: str, acts: str = "fp8_rows", splits: int = 1) -> bool:
    """Whether mm_rows quantizes `tokens` rows for a rows x columns matrix inside its tile's own launch instead of by
    a pre-pass (this build's tuning, knob READS; the environment's CRIT_OWN 0: never): the same bits either way."""
    return bool(ops_for(weights).owns_rows(tokens, rows, columns, WEIGHTS[weights], ACTS[acts], splits))


def mm_prompt(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, weights: str, scales=None, row_scale=None,
              acts: str = "bf16", input_scale: float = 1.0, blocked: bool = False, splits: int = 1, scratch=None,
              zeros=None, group: int = 0, glu: bool = False, partial=None, counters=None, act_scale=None):
    """out [M][N] = x [M][K] times the matrix w for any number of rows M >= 1 (the prompt tile), every element with
    the bits mm_rows gives it for the same matrix, acts and splits (order_splits()'s): a prompt row equals the same row
    decoded alone or batched, so a prompt's tokens score as they are served. Each decoded weight serves PROMPT_TOKENS
    rows a CTA (a GEMM's reuse); quantized activations take scratch_bytes(M, K, acts) of scratch. acts nvfp4_mma (NVFP4
    weights with blocked scales, K a multiple of FP4_STEP, where fp4_mma()): the FP4 prompt tile, every element with the
    bits mm_rows gives it on the FP4 MMA; nvfp4_pair and fp8_pair likewise. acts
    fp8_mma has no prompt tile (a GEMM on the FP8 MMA takes those prompts).
    glu: as mm_rows'. partial (FP32) and counters (int32 zeros, left zero), given together: with splits > 1, a tile's
    splits run in several CTAs (prompt_ctas) where the partial sums fit, each split's chain stored and added in split
    order, so the bits stay those of one CTA running them all; a short prompt or a narrow matrix then fills the GPU.
    act_scale: as mm_rows' (rows already quantized: no pre-pass, no scratch)."""
    ops_for(weights).mm_prompt(x, w, scales, row_scale, WEIGHTS[weights], ACTS[acts], float(input_scale), blocked,
                               splits, scratch, out, zeros, int(group), int(bool(glu)), partial, counters, act_scale)
    return out


def prompt_ctas(tokens: int, rows: int, columns: int, weights: str, acts: str = "bf16", splits: int = 1,
                partial_elements: int = 0, counters: int = 0) -> int:
    """The CTAs mm_prompt launches for `tokens` rows of a rows x columns matrix with this build's tuning, given a
    partial buffer of partial_elements FP32 elements and `counters` counters (its quantizing pre-pass not counted)."""
    return int(ops_for(weights).prompt_ctas(tokens, rows, columns, WEIGHTS[weights], ACTS[acts], splits,
                                            partial_elements, counters))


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


def quantize_nvfp4_rows(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, row_scale: torch.Tensor):
    """quantize_nvfp4 with an input scale a row, 6 x 448 over the row's largest |value|, and row_scale [M] FP32, one over
    it: a row's products times its row_scale are the products of its values. For matrices that carry no input scale."""
    ops.quantize_nvfp4_rows(x, codes.view(torch.uint8), scales.view(torch.uint8), row_scale)
    return codes, scales, row_scale
