"""A Triton FP8 W8A16 decode GEMV on tensor cores for 1 to 16 rows: a program multiplies a [16 rows x BK] block of the
activations by a [BN x BK] block of the E4M3 weights (exact in BF16) with tl.dot, FP32 sums, over its part of K; with
`split` parts the programs write FP32 partial sums and the last program of an output tile (given tile counters, else
a second kernel) adds them in part order and applies the row scale. The program's shape never depends on the call's row count (rows past it are masked to zero), so a row's bits
are the same alone and beside up to 15 others; tile() picks the shape from the build's tuning for the matrix's
[N, K], or untuned from that shape and the device's multiprocessor count (rule()), so a process keeps one order a
matrix. Adapted from a crit-labs engine's Triton decode GEMV (Apache-2.0), as general code. The kernel is the
format-generic Triton GEMV's dot path (triton_any, structure gemv-triton) on FP8, the same operations as before."""
import torch

from .triton_any import MUL_FMA, STREAM_PARTS, counter_count, dot, dot_rule, epilogue_width, \
    partial_elements as _partial_elements, tuned as _tuned   # noqa: F401 - STREAM_PARTS, counter_count: re-exported

MAX_ROWS = 16


def tile(n: int, k: int, multiprocessors: int):
    """(BN, BK, warps, split) for an [N, K] FP8 matrix: gemv-triton's dot knobs for this shape at one row (one plan a
    matrix for every row count), or, untuned or where the tuning picks the fma path, rule()'s. A tuned BK and split
    that do not divide K give the rule's plan."""
    if k % 128:
        raise ValueError(f"the FP8 dot GEMV takes K a multiple of 128, not {k}")
    knobs = _tuned(1, n, k, 1)   # weights 1: FP8 with row scales
    plan = (knobs["BN"], knobs["BK"], knobs["WARPS"], knobs["SPLIT"])
    if knobs["MUL"] == MUL_FMA or 0 in plan or k % (plan[1] * plan[3]):
        return rule(n, k, multiprocessors)
    return plan


def rule(n: int, k: int, multiprocessors: int):
    """(BN, BK, warps, split) from the matrix's shape and the multiprocessor count alone (triton_any.dot_rule)."""
    return dot_rule(n, k, multiprocessors)


def partial_elements(rows: int, n: int, split: int) -> int:
    """FP32 elements the partial sums of a call take (0 for one part)."""
    return _partial_elements(rows, n, split)


def gemv_fp8_dot(x: torch.Tensor, w: torch.Tensor, row_scale: torch.Tensor, out: torch.Tensor, plan, partial=None,
                 prologue=None, epilogue=None, counters=None):
    """out [M][N] (any float dtype, unit column stride) = x [M][K] (M 1..16, BF16 or FP16, unit column stride) times
    w [N][K] E4M3 (float8_e4m3fn or uint8) with row_scale [N] FP32 after the sum; plan: tile()'s; partial: FP32 with
    partial_elements(M, N, split) elements or more when split > 1 (a call allocates nothing then); counters: int32
    zeros, counter_count(N, plan) or more, with which the parts are added in the GEMV's own launch (left zero; None: a
    second kernel adds them, the same bits).

    Fused (triton_any's hooks, each output with the separate kernels' bits): prologue ("act_mul", ACT) takes x
    [M][2K], gates then values, and multiplies act(gates) * values rounded to x's dtype (fused-norms' silu_mul,
    gelu_mul: ACT crit_kcore.epilogue's code); epilogue ("silu_gates", R, divisor, scale, w) gives out [M][R] =
    silu(v / divisor) and w FP32 [M][N - R] = scale * sigmoid(v / divisor) of the outputs v rounded to out's dtype
    (fused-norms' silu_gates); ("act_mul", ACT) gives out [M][N / 2] = act(gates) * values of the outputs' halves
    rounded to out's dtype (fused-norms' silu_mul, gelu_mul on the product); ("stream_sum", streams, ACT, scale) gives
    out [M][N / S] = fused-norms' stream_sum(streams [M][S][N / S], gate=the outputs as [M][S][N / S], ACT's
    activation, scale), S in STREAM_PARTS; ("softplus_decay", bias, rate, beta) gives out and beta FP32 [M][N / 2] =
    fused-norms' softplus_decay(a, bias, rate, gate=b) of the outputs' halves b | a rounded to BF16 (x BF16). Each
    output column's values finish in one program (triton_any's EPI 2, 3, 4), with the plan's tile and split."""
    bn, bk, warps, split = plan
    M, K = x.shape[0], x.shape[1] // (2 if prologue is not None else 1)
    N = w.shape[0]
    width = epilogue_width(epilogue, N)
    if not 1 <= M <= MAX_ROWS or w.shape[1] != K or K % (split * bk) or x.stride(-1) != 1 or out.stride(-1) != 1 \
            or out.shape[1] != width:
        raise ValueError(f"gemv_fp8_dot: x [1..{MAX_ROWS}][K] for w [N][K] with K a multiple of split * BK "
                         f"({split} x {bk}), not x {tuple(x.shape)} and w {tuple(w.shape)}")
    if split > 1 and (partial is None or partial.numel() < partial_elements(M, N, split)
                      or partial.dtype != torch.float32):
        raise ValueError(f"gemv_fp8_dot: {split} parts of K take an FP32 partial buffer of "
                         f"{partial_elements(M, N, split)} elements or more")
    # BF16 operands for either activation type, as this GEMV had (gemv_any takes FP16 operands for FP16 activations)
    return dot(1, x, w.view(torch.uint8), None, None, row_scale, out, 0, plan, partial, dot_dtype=torch.bfloat16,
               prologue=prologue, epilogue=epilogue, counters=counters)
