"""decode-gemv's format-generic Triton GEMV (kernel.json's structure gemv-triton): 1 to 16 rows of 16-bit activations
times a matrix in any weight format gemv-cuda takes (the key's weights: 0 NVFP4, 1 FP8 row scales, 2 MXFP8, 3 BF16,
4 INT4 with a zero point a group), the format a decoder over the kernel core's (crit_kcore.formats), the multiply one
of two paths (MUL, an order knob):

- fma (1): a program takes BLOCK_N matrix rows and BLOCK_K values a step; the decoder gives each 16-value group's
  even and odd elements' exact FP32 values and the factor its sum takes (NVFP4's block scale, MXFP8's power of two,
  INT4's scale); one FP32 sum per row and group carried over K, the groups added once at the end, the row factor after.
  Eight rows a program; more run as further programs over the next rows, each row's sum its own.
- dot (2): a program multiplies a [16 rows x BK] block of the activations by a [BN x BK] block of the weights decoded
  exactly to the dot's 16-bit type (BF16, or FP16 for FP16 activations where the values are exact in it; INT4 with a
  zero point as two dots, the value's BF16 rounding and its rest) with tl.dot, FP32 sums over its part of K; SPLIT parts
  write FP32 partial sums a second kernel adds in part order, then the row factor.

The program's shape never depends on the call's row count, so a row's bits are the same alone and beside up to 15
others. Every knob but MUL, BN (the dot's), BK and SPLIT only picks which rows a program takes and how it runs (the fma
path's BLOCK_N included: tests check its tiles' bits); a tuning keeps one value of each order knob a matrix.

The older per-format Triton GEMVs are this kernel: gemv_triton is the fma path on NVFP4, gemv_fp8_dot the dot path on
FP8 (BF16 operands for either activation type, as it had), the same operations and so the same bits as before. Their
structures (gemv-nvfp4-triton, gemv-fp8-dot) are retired: a tuning that names them is migrated into gemv-triton's table
when the kernel is built (kernel.json "retired").

Untuned (every knob 0) the kernel picks from the format, the shape and the device: the dot path where K is a multiple
of 128 and the format's values are exact in the dot's type (MXFP8, whose power of two can leave BF16's range, and BF16
weights against FP16 activations take fma), its tile by the shape and the multiprocessor count (dot_rule, and
dot_rule_nibbles for two codes a byte); the fma path's tile by
Triton's autotuner on the device, BLOCK_K 512.
"""
import torch
import triton
import triton.language as tl

from crit_kcore import epilogue, formats
from crit_kcore.load import HAS_GDC, gdc_launch_dependents, gdc_wait, programmatic_enabled, switch_on

from . import _crit_tuning

MAX_ROWS = 16
FMA_ROWS = 8         # rows an fma program takes
MUL_RULE, MUL_FMA, MUL_DOT = 0, 1, 2
WEIGHTS = {"nvfp4": formats.NVFP4, "fp8": formats.FP8, "mxfp8": formats.MXFP8, "bf16": formats.BF16,
           "int4_zp": formats.INT4_ZP}
BLOCK_K = 512        # the fma path's values a step where nothing names another
# Tiles (rows a program, warps) the fma path's autotuner measures once per matrix shape: never per row count, and they
# choose which rows a program computes, never a row's order.
GEMV_TILES = [triton.Config({"BLOCK_N": n, "BLOCK_K": BLOCK_K}, num_warps=w)
              for n, w in ((2, 2), (4, 2), (4, 4), (8, 4), (8, 8), (16, 4), (16, 8), (32, 8))]

_HW = {}


def hardware(device):
    """Whether the fma path decodes E2M1 by the hardware conversion on `device` (compute capability 10 and later;
    Triton builds for its architecture-specific target there). Tests set _HW[device] to compare both decodes."""
    device = torch.device(device)
    if device not in _HW:
        _HW[device] = torch.cuda.get_device_capability(device)[0] >= 10
    return _HW[device]


_FP8 = {}


def hardware_fp8(device):
    """Whether `device` converts E4M3 in hardware (compute capability 8.9 on); elsewhere the integer decode."""
    device = torch.device(device)
    if device not in _FP8:
        _FP8[device] = torch.cuda.get_device_capability(device) >= (8, 9)
    return _FP8[device]


_SMS = {}


def multiprocessors(device):
    device = torch.device(device)
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[device]


# ---- the fma path ----

@triton.jit
def _part(lo, hi, x_ptr, k0, j2, kmask, GROUPS: tl.constexpr):
    xx = tl.load(x_ptr + k0 + j2, mask=kmask, other=0.0).to(tl.float32)
    xe, xo = tl.split(tl.reshape(xx, (GROUPS, 8, 2)))
    return tl.sum(lo * xe[None, :, :] + hi * xo[None, :, :], axis=2)


@triton.jit
def _pairs(WF: tl.constexpr, w_ptr, s_ptr, z_ptr, rows, rmask, k0, K, GROUP, BLOCK_N: tl.constexpr,
           BLOCK_K: tl.constexpr, HW: tl.constexpr, HW_FP8: tl.constexpr):
    """The decoder of the fma path: (even, odd, factor) for a step of BLOCK_K values of the rows: the exact FP32 values
    of elements 2i and 2i + 1 of each 16-value group [BLOCK_N, GROUPS, 8], and the factor each group's sum takes
    [BLOCK_N, GROUPS] (NVFP4: the E4M3 block scale; MXFP8: the E8M0 power of two; INT4: the FP16 scale; FP8 and BF16
    have none: zeros, never multiplied, _add)."""
    HALF: tl.constexpr = BLOCK_K // 2
    GROUPS: tl.constexpr = BLOCK_K // 16
    g = tl.arange(0, GROUPS)
    gmask = rmask[:, None] & (k0 + 16 * g < K)[None, :]
    if WF == 0 or WF == 4:   # 4-bit codes, element 2i in the low nibble of byte i
        j = tl.arange(0, HALF)
        packed = tl.load(w_ptr + rows[:, None] * (K // 2) + (k0 // 2 + j)[None, :],
                         mask=rmask[:, None] & (k0 + 2 * j < K)[None, :], other=0)
        if WF == 0:
            factor = formats.e4m3_to(tl.load(s_ptr + rows[:, None] * (K // 16) + (k0 // 16 + g)[None, :], mask=gmask,
                                             other=0), tl.float32, HW_FP8)
            if HW:
                lo16, hi16 = formats.e2m1_pair_cvt(packed)
                even = tl.reshape(lo16.to(tl.float32), (BLOCK_N, GROUPS, 8))
                odd = tl.reshape(hi16.to(tl.float32), (BLOCK_N, GROUPS, 8))
            else:
                even = tl.reshape(formats.e2m1(packed), (BLOCK_N, GROUPS, 8))
                odd = tl.reshape(formats.e2m1(packed >> 4), (BLOCK_N, GROUPS, 8))
        else:
            at = rows[:, None] * (K // GROUP) + ((k0 + 16 * g) // GROUP)[None, :]
            factor = formats.f16_values(tl.load(s_ptr + at, mask=gmask, other=0))
            zero = tl.load(z_ptr + at, mask=gmask, other=0)[:, :, None]
            even = formats.int4_zp_offsets(tl.reshape(packed, (BLOCK_N, GROUPS, 8)), zero)
            odd = formats.int4_zp_offsets(tl.reshape(packed >> 4, (BLOCK_N, GROUPS, 8)), zero)
    else:   # one value a byte or a 16-bit word
        j2 = tl.arange(0, BLOCK_K)
        raw = tl.load(w_ptr + rows[:, None] * K + (k0 + j2)[None, :], mask=rmask[:, None] & (k0 + j2 < K)[None, :],
                      other=0)
        if WF == 3:
            v = formats.bf16_values(raw)
        else:
            v = formats.e4m3_to(raw, tl.float32, HW_FP8)
        even, odd = tl.split(tl.reshape(v, (BLOCK_N, GROUPS, 8, 2)))
        if WF == 2:
            factor = formats.e8m0_values(tl.load(s_ptr + rows[:, None] * (K // 32) + ((k0 + 16 * g) // 32)[None, :],
                                                 mask=gmask, other=0))
        else:
            factor = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    return even, odd, factor


@triton.jit
def _add(acc, lo, hi, factor, x_ptr, k0, j2, kmask, GROUPS: tl.constexpr, WF: tl.constexpr):
    if WF == 0 or WF == 2 or WF == 4:
        acc += _part(lo, hi, x_ptr, k0, j2, kmask, GROUPS) * factor
    else:
        acc += _part(lo, hi, x_ptr, k0, j2, kmask, GROUPS)
    return acc


@triton.jit
def _store(out_ptr, rows, rmask, acc, f, HAS_F: tl.constexpr):
    if HAS_F:
        tl.store(out_ptr + rows, (tl.sum(acc, axis=1) * f).to(out_ptr.dtype.element_ty), mask=rmask)
    else:
        tl.store(out_ptr + rows, tl.sum(acc, axis=1).to(out_ptr.dtype.element_ty), mask=rmask)


@triton.jit
def _fma_body(x_ptr, w_ptr, s_ptr, z_ptr, f_ptr, out_ptr, N, K, GROUP, stride_xm, stride_om, M: tl.constexpr,
              BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, WF: tl.constexpr, HW: tl.constexpr,
              HW_FP8: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    GROUPS: tl.constexpr = BLOCK_K // 16
    j2 = tl.arange(0, BLOCK_K)
    # One FP32 sum per row and 16-value group of the step, carried over the K loop: the groups' order across lanes is
    # reduced once, after it.
    acc0 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    acc1 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    acc2 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    acc3 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    acc4 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    acc5 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    acc6 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    acc7 = tl.zeros([BLOCK_N, GROUPS], tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kmask2 = k0 + j2 < K
        lo, hi, factor = _pairs(WF, w_ptr, s_ptr, z_ptr, rows, rmask, k0, K, GROUP, BLOCK_N, BLOCK_K, HW, HW_FP8)
        acc0 = _add(acc0, lo, hi, factor, x_ptr, k0, j2, kmask2, GROUPS, WF)
        if M > 1:
            acc1 = _add(acc1, lo, hi, factor, x_ptr + stride_xm, k0, j2, kmask2, GROUPS, WF)
        if M > 2:
            acc2 = _add(acc2, lo, hi, factor, x_ptr + 2 * stride_xm, k0, j2, kmask2, GROUPS, WF)
        if M > 3:
            acc3 = _add(acc3, lo, hi, factor, x_ptr + 3 * stride_xm, k0, j2, kmask2, GROUPS, WF)
        if M > 4:
            acc4 = _add(acc4, lo, hi, factor, x_ptr + 4 * stride_xm, k0, j2, kmask2, GROUPS, WF)
        if M > 5:
            acc5 = _add(acc5, lo, hi, factor, x_ptr + 5 * stride_xm, k0, j2, kmask2, GROUPS, WF)
        if M > 6:
            acc6 = _add(acc6, lo, hi, factor, x_ptr + 6 * stride_xm, k0, j2, kmask2, GROUPS, WF)
        if M > 7:
            acc7 = _add(acc7, lo, hi, factor, x_ptr + 7 * stride_xm, k0, j2, kmask2, GROUPS, WF)
    # The row factor after the sum: NVFP4's inverse global scale (times 2^14 on the bit-pattern decode), FP8's scale.
    HAS_F: tl.constexpr = WF == 0 or WF == 1
    if WF == 0:
        f = tl.load(f_ptr + rows, mask=rmask, other=0.0) * (1.0 if HW else 16384.0)
    elif WF == 1:
        f = tl.load(f_ptr + rows, mask=rmask, other=0.0)
    else:
        f = 0.0
    _store(out_ptr, rows, rmask, acc0, f, HAS_F)
    if M > 1:
        _store(out_ptr + stride_om, rows, rmask, acc1, f, HAS_F)
    if M > 2:
        _store(out_ptr + 2 * stride_om, rows, rmask, acc2, f, HAS_F)
    if M > 3:
        _store(out_ptr + 3 * stride_om, rows, rmask, acc3, f, HAS_F)
    if M > 4:
        _store(out_ptr + 4 * stride_om, rows, rmask, acc4, f, HAS_F)
    if M > 5:
        _store(out_ptr + 5 * stride_om, rows, rmask, acc5, f, HAS_F)
    if M > 6:
        _store(out_ptr + 6 * stride_om, rows, rmask, acc6, f, HAS_F)
    if M > 7:
        _store(out_ptr + 7 * stride_om, rows, rmask, acc7, f, HAS_F)


@triton.autotune(configs=GEMV_TILES, key=["N", "K", "HW", "WF"])
@triton.jit(do_not_specialize=[])
def _fma_kernel(x_ptr, w_ptr, s_ptr, z_ptr, f_ptr, out_ptr, N, K, GROUP, stride_xm, stride_om, M: tl.constexpr,
                BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, WF: tl.constexpr, HW: tl.constexpr,
                HW_FP8: tl.constexpr):
    _fma_body(x_ptr, w_ptr, s_ptr, z_ptr, f_ptr, out_ptr, N, K, GROUP, stride_xm, stride_om, M, BLOCK_N, BLOCK_K, WF,
              HW, HW_FP8)


def fma(weights, x, w, scales, zeros, factor, out, group, block_n, block_k, warps, stages):
    """The fma path on x [M][K] (M <= 16; rows past 8 as further launches over the next rows): block_n 0 takes the
    autotuner's tile (block_k then 512)."""
    M, K = x.shape
    N = out.shape[1]
    dummy = w
    hw, hw8 = hardware(x.device), hardware_fp8(x.device)
    for r0 in range(0, M, FMA_ROWS):
        m = min(FMA_ROWS, M - r0)
        xs, os = x[r0:r0 + m], out[r0:r0 + m]
        args = (xs, w, dummy if scales is None else scales, dummy if zeros is None else zeros,
                dummy if factor is None else factor, os, N, K, max(int(group), 1), xs.stride(0), os.stride(0))
        if block_n == 0:
            _fma_kernel[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)](*args, M=m, WF=weights, HW=hw, HW_FP8=hw8)
        else:
            _fma_kernel.fn[(triton.cdiv(N, block_n),)](*args, M=m, BLOCK_N=block_n, BLOCK_K=block_k, WF=weights,
                                                       HW=hw, HW_FP8=hw8, num_warps=warps, num_stages=stages)
    return out


# ---- the dot path ----

@triton.jit
def _dot_tile(WF: tl.constexpr, w_ptr, s_ptr, nn, k0, K, BN: tl.constexpr, BK: tl.constexpr, DOT: tl.constexpr,
              HW_FP8: tl.constexpr):
    """The dot path's decoder for one value a byte or a word (FP8, MXFP8, BF16): the weights [BN][BK] of rows nn from
    column k0 in K order, exactly in DOT."""
    k = k0 + tl.arange(0, BK)
    base = nn[:, None].to(tl.int64)
    if WF == 1:
        raw = tl.load(w_ptr + base * K + k[None, :])
        if HW_FP8:
            w = raw.to(tl.float8e4nv, bitcast=True).to(DOT)
        else:
            w = formats.e4m3_values(raw).to(DOT)
    elif WF == 2:
        v = formats.e4m3_to(tl.load(w_ptr + base * K + k[None, :]), tl.float32, HW_FP8)
        e = formats.e8m0_values(tl.load(s_ptr + base * (K // 32) + (k0 // 32 + tl.arange(0, BK // 32))[None, :]))
        w = tl.reshape(tl.reshape(v, (BN, BK // 32, 32)) * e[:, :, None], (BN, BK)).to(DOT)
    else:
        w = tl.load(w_ptr + base * K + k[None, :]).to(DOT)
    return w


@triton.jit
def _dot_nibbles(WF: tl.constexpr, w_ptr, s_ptr, z_ptr, nn, k0, K, GROUP, BN: tl.constexpr, BK: tl.constexpr,
                 DOT: tl.constexpr, HW: tl.constexpr, HW_FP8: tl.constexpr):
    """The dot path's decoder for two codes a byte (NVFP4, INT4 with a zero point): the even and the odd elements of
    rows nn from column k0, [BN][BK / 2] each, exactly in DOT: (even, even rest, odd, odd rest), the rests INT4's
    (its value's DOT rounding and the remainder: hi + lo exact), NVFP4's the same tensors again (unused)."""
    j = tl.arange(0, BK // 2)
    base = nn[:, None].to(tl.int64)
    packed = tl.load(w_ptr + base * (K // 2) + (k0 // 2 + j)[None, :])
    if WF == 0:
        scale = formats.e4m3_to(tl.load(s_ptr + base * (K // 16) + (k0 // 16 + tl.arange(0, BK // 16))[None, :]),
                                tl.float32, HW_FP8)
        if HW:
            lo16, hi16 = formats.e2m1_pair_cvt(packed)
            lo = lo16.to(tl.float32)
            hi = hi16.to(tl.float32)
        else:
            lo = formats.e2m1(packed)
            hi = formats.e2m1(packed >> 4)
            scale = scale * 16384.0   # the bit-pattern decode's unit folded in, exactly
        even = tl.reshape(tl.reshape(lo, (BN, BK // 16, 8)) * scale[:, :, None], (BN, BK // 2)).to(DOT)
        odd = tl.reshape(tl.reshape(hi, (BN, BK // 16, 8)) * scale[:, :, None], (BN, BK // 2)).to(DOT)
        return even, even, odd, odd
    else:
        # A group is a multiple of 32 inputs: one scale and zero a 32-value block of the step (16 bytes).
        at = base * (K // GROUP) + ((k0 + 32 * tl.arange(0, BK // 32)) // GROUP)[None, :]
        scale = formats.f16_values(tl.load(s_ptr + at))[:, :, None]
        zero = tl.load(z_ptr + at)[:, :, None]
        ve = tl.reshape(formats.int4_zp_values(tl.reshape(packed, (BN, BK // 32, 16)), zero, scale), (BN, BK // 2))
        vo = tl.reshape(formats.int4_zp_values(tl.reshape(packed >> 4, (BN, BK // 32, 16)), zero, scale),
                        (BN, BK // 2))
        eh = ve.to(DOT)
        oh = vo.to(DOT)
        return eh, (ve - eh.to(tl.float32)).to(DOT), oh, (vo - oh.to(tl.float32)).to(DOT)


# The dot path is a fusable kernel (kernels/TEMPLATES.md, "Kernels that fuse"): its core loop (a [16 x BK] block of
# the activations times a [BN x BK] block of the weights, FP32 sums) between a prologue, which makes the activations
# as it loads them, and an epilogue, which finishes the outputs where they are complete (the dot kernel with one part
# of K, the reduce kernel with several). Each hook is the kernel core's one definition of what the separate kernel
# computes, applied to the same rounded values, so a fused call has the separate calls' bits:
#
#   PRO 0 the activations as given; PRO 1 (act_mul) x[t][k] = act(g) * u rounded to x's dtype, g = x[t][k] and
#   u = x[t][K + k] of the [M][2K] rows given (the halves layout fused-norms' act_mul_kernel reads, ACT its code).
#   EPI 0 the outputs stored; EPI 1 (silu_gates) the outputs v (rounded to out's dtype) as fused-norms'
#   silu_gates_kernel reads its input: d = v * inverse, the first R columns' silu(d) into out (its dtype), the rest's
#   scale * sigmoid(d) in FP32 into w (column n - R).
#   EPI 2 and 3 read the matrix's rows as G equal parts (the halves of a gate|up stack, a mix's streams): a program
#   multiplies BN / G rows of each part, tile column j part j % G's row of output column pid * BN / G + j // G
#   (_grouped_rows), so each output column's G values finish in one program. EPI 2 (act_mul, G 2) out[t][i] =
#   act(g) * u of the outputs rounded to out's dtype, g = row i, u = row N / 2 + i (fused-norms' act_mul_kernel on
#   the halves: silu_mul, gelu_mul); EPI 3 (stream_sum, G the streams) out[t][i] = scale * the sum over s in order of
#   act(v_s) * x[t][s][i], v_s the output of row s * N / G + i rounded to out's dtype (fused-norms' stream_sum_kernel
#   with the product as its gate); EPI 4 (softplus_decay, G 2) of the outputs rounded to BF16 (the product's dtype),
#   b = row i and a = row N / 2 + i: out[t][i] = -rate[i] * softplus(a + bias[i]) and w[t][i] = sigmoid(b), both FP32
#   (fused-norms' softplus_decay with b as its gate: a gated-delta layer's decay and beta from its b|a product).
#
# FOLD 1 (split > 1 with counters): the programs of an output tile add their parts in the dot kernel itself, no reduce
# kernel: each stores its partial sums, counts itself in the tile's counter, and the tile's last program adds the
# parts in part order (the reduce kernel's order and arithmetic, so the same bits), finishes them and sets the counter
# back to zero for the next call (calls sharing the counters run in stream order).
#
# PDL 1 (programmatic dependent launch): the kernel is launched as the dependent of the one before it in the stream;
# it starts as that kernel lets it (its launch_dependents), reads the first block of its weights, which nothing in
# the stream writes, then waits (griddepcontrol.wait) before it reads the activations or writes anything, and lets the
# kernel after it start. Speed only: every value is the same.

PRO_NONE, PRO_ACT_MUL = 0, 1
EPI_STORE, EPI_SILU_GATES, EPI_ACT_MUL, EPI_STREAM_SUM, EPI_SOFTPLUS_DECAY = 0, 1, 2, 3, 4
STREAM_PARTS = (2, 4, 8)   # the streams EPI 3 takes (a tile's columns split by halves)
PDL = True   # the dot path launches as a programmatic dependent where the device has it (tests and A/Bs set False)


@triton.jit
def _x_tile(x_ptr, rows, k, xmask, x_stride, K, PRO: tl.constexpr, ACT: tl.constexpr):
    """The prologue: the activations' [16 x BK] block at columns k, in x's dtype."""
    if PRO == 1:
        g = tl.load(x_ptr + rows[:, None] * x_stride + k[None, :], mask=xmask, other=0.).to(tl.float32)
        u = tl.load(x_ptr + rows[:, None] * x_stride + (K + k)[None, :], mask=xmask, other=0.).to(tl.float32)
        x = epilogue.act_mul(g, u, ACT).to(x_ptr.dtype.element_ty)
    else:
        x = tl.load(x_ptr + rows[:, None] * x_stride + k[None, :], mask=xmask, other=0.)
    return x


@triton.jit
def _grouped_rows(pid, N, BN: tl.constexpr, G: tl.constexpr):
    """A program's rows of a matrix read as G parts of N / G rows (EPI 2, 3): tile column j is part j % G's row of
    output column pid * BN / G + j // G. (n the rows, the mask of columns within a part, nn the rows clamped)."""
    P = N // G
    j = tl.arange(0, BN)
    i = pid * (BN // G) + j // G
    part = (j % G) * P
    return part + i, i < P, part + tl.minimum(i, P - 1)


@triton.jit
def _stream_term(acc, g, x_ptr, s, stride, m, ACT: tl.constexpr):
    """acc + act(g) * x of stream s: one step of fused-norms' stream_sum_kernel, the same operations."""
    x = tl.load(x_ptr + s * stride, mask=m, other=0.0).to(tl.float32)
    x = epilogue.act(g, ACT) * x
    acc += x
    return acc


@triton.jit
def _finish(y, out_ptr, out_stride, w_ptr, w_stride, rows, n, omask, R, inverse, scale, b_ptr, r_ptr,
            EPI: tl.constexpr, T, first, P, ROWS: tl.constexpr, BN: tl.constexpr, G: tl.constexpr,
            EACT: tl.constexpr):
    """The epilogue: the finished FP32 outputs y [ROWS x BN] (the row factor applied) stored, or the fused form's
    outputs (EPI 2, 3, 4: output columns first .. first + BN / G of P, rows below T; EPI 4's bias and rate [P])."""
    v = y.to(out_ptr.dtype.element_ty)
    if EPI == 4:
        o = first + tl.arange(0, BN // 2)
        m = (rows[:, None] < T) & (o < P)[None, :]
        b, a = tl.split(tl.reshape(y.to(tl.bfloat16).to(tl.float32), (ROWS, BN // 2, 2)))
        bias = tl.load(b_ptr + o, mask=o < P, other=0.0)
        rate = tl.load(r_ptr + o, mask=o < P, other=0.0)
        tl.store(out_ptr + rows[:, None] * out_stride + o[None, :],
                 epilogue.softplus_decay(a, bias[None, :], rate[None, :]), mask=m)
        tl.store(w_ptr + rows[:, None] * w_stride + o[None, :], epilogue.sigmoid_torch(b), mask=m)
    elif EPI == 1:
        gate, d = epilogue.silu_gates(v.to(tl.float32), inverse)
        tl.store(out_ptr + rows[:, None] * out_stride + n[None, :], (gate * d).to(out_ptr.dtype.element_ty),
                 mask=omask & (n < R)[None, :])
        tl.store(w_ptr + rows[:, None] * w_stride + (n - R)[None, :], gate * scale, mask=omask & (n >= R)[None, :])
    elif EPI == 2 or EPI == 3:
        o = first + tl.arange(0, BN // G)
        m = (rows[:, None] < T) & (o < P)[None, :]
        at = out_ptr + rows[:, None] * out_stride + o[None, :]
        if EPI == 2:
            g, u = tl.split(tl.reshape(v.to(tl.float32), (ROWS, BN // 2, 2)))
            tl.store(at, epilogue.act_mul(g, u, EACT).to(out_ptr.dtype.element_ty), mask=m)
        else:
            x = w_ptr + rows[:, None] * w_stride + o[None, :]   # stream s at + s * R
            acc = tl.zeros((ROWS, BN // G), dtype=tl.float32)
            if G == 2:
                g0, g1 = tl.split(tl.reshape(v.to(tl.float32), (ROWS, BN // 2, 2)))
                acc = _stream_term(acc, g0, x, 0, R, m, EACT)
                acc = _stream_term(acc, g1, x, 1, R, m, EACT)
            elif G == 4:   # column j's stream s = 2 * hi + lo
                lo0, lo1 = tl.split(tl.reshape(v.to(tl.float32), (ROWS, BN // 4, 2, 2)))
                g0, g2 = tl.split(lo0)
                g1, g3 = tl.split(lo1)
                acc = _stream_term(acc, g0, x, 0, R, m, EACT)
                acc = _stream_term(acc, g1, x, 1, R, m, EACT)
                acc = _stream_term(acc, g2, x, 2, R, m, EACT)
                acc = _stream_term(acc, g3, x, 3, R, m, EACT)
            else:   # G 8: s = 4 * a + 2 * b + c
                c0, c1 = tl.split(tl.reshape(v.to(tl.float32), (ROWS, BN // 8, 2, 2, 2)))
                b00, b01 = tl.split(c0)
                b10, b11 = tl.split(c1)
                g0, g4 = tl.split(b00)
                g2, g6 = tl.split(b01)
                g1, g5 = tl.split(b10)
                g3, g7 = tl.split(b11)
                acc = _stream_term(acc, g0, x, 0, R, m, EACT)
                acc = _stream_term(acc, g1, x, 1, R, m, EACT)
                acc = _stream_term(acc, g2, x, 2, R, m, EACT)
                acc = _stream_term(acc, g3, x, 3, R, m, EACT)
                acc = _stream_term(acc, g4, x, 4, R, m, EACT)
                acc = _stream_term(acc, g5, x, 5, R, m, EACT)
                acc = _stream_term(acc, g6, x, 6, R, m, EACT)
                acc = _stream_term(acc, g7, x, 7, R, m, EACT)
            out = acc * scale
            tl.store(at, out.to(out_ptr.dtype.element_ty), mask=m)
    else:
        tl.store(out_ptr + rows[:, None] * out_stride + n[None, :], v, mask=omask)


@triton.jit
def _dot_step(acc, x, WF: tl.constexpr, w_ptr, s_ptr, z_ptr, nn, k0, K, GROUP, BN: tl.constexpr, BK: tl.constexpr,
              DOT: tl.constexpr, HW: tl.constexpr, HW_FP8: tl.constexpr):
    """acc += x [16 x BK] times the weights of rows nn from column k0 (decoded here)."""
    if WF == 0 or WF == 4:
        # Two codes a byte: the even and the odd inputs as two dots of BK / 2 (no interleave of the weights)
        xe, xo = tl.split(tl.reshape(x, (16, BK // 2, 2)))
        eh, el, oh, ol = _dot_nibbles(WF, w_ptr, s_ptr, z_ptr, nn, k0, K, GROUP, BN, BK, DOT, HW, HW_FP8)
        acc = tl.dot(xe.to(DOT), tl.trans(eh), acc)
        acc = tl.dot(xo.to(DOT), tl.trans(oh), acc)
        if WF == 4:
            acc = tl.dot(xe.to(DOT), tl.trans(el), acc)
            acc = tl.dot(xo.to(DOT), tl.trans(ol), acc)
    else:
        acc = tl.dot(x.to(DOT), tl.trans(_dot_tile(WF, w_ptr, s_ptr, nn, k0, K, BN, BK, DOT, HW_FP8)), acc)
    return acc


@triton.jit(do_not_specialize=["T"])
def _dot_kernel(x_ptr, w_ptr, s_ptr, z_ptr, f_ptr, out_ptr, T, N, K, KS, GROUP, x_stride, out_stride,
                w2_ptr, w2_stride, R, inverse, scale, b_ptr, r_ptr, fin_ptr, c_ptr,
                BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, WF: tl.constexpr, DOT: tl.constexpr,
                HW: tl.constexpr, HW_FP8: tl.constexpr, PRO: tl.constexpr = 0, ACT: tl.constexpr = 0,
                EPI: tl.constexpr = 0, PDL: tl.constexpr = 0, FOLD: tl.constexpr = 0, G: tl.constexpr = 1,
                EACT: tl.constexpr = 0):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    rows = tl.arange(0, 16)
    if G == 1:
        n = pid_n * BN + tl.arange(0, BN)
        nmask = n < N
        nn = tl.minimum(n, N - 1)   # a row past N reads row N - 1 and writes nothing
    else:
        n, nmask, nn = _grouped_rows(pid_n, N, BN, G)
    acc = tl.zeros([16, BN], dtype=tl.float32)
    xmask = rows[:, None] < T
    first = pid_s * KS
    if PDL:
        if WF != 0 and WF != 4:
            # the first block of the weights before the wait: the stream writes no weights
            k = first + tl.arange(0, BK)
            w = _dot_tile(WF, w_ptr, s_ptr, nn, first, K, BN, BK, DOT, HW_FP8)
            gdc_wait()
            gdc_launch_dependents()
            x = _x_tile(x_ptr, rows, k, xmask, x_stride, K, PRO, ACT)
            acc = tl.dot(x.to(DOT), tl.trans(w), acc)
            first += BK
        else:
            gdc_wait()
            gdc_launch_dependents()
    for k0 in range(first, pid_s * KS + KS, BK):
        k = k0 + tl.arange(0, BK)
        x = _x_tile(x_ptr, rows, k, xmask, x_stride, K, PRO, ACT)
        acc = _dot_step(acc, x, WF, w_ptr, s_ptr, z_ptr, nn, k0, K, GROUP, BN, BK, DOT, HW, HW_FP8)
    omask = xmask & nmask[None, :]
    if SPLIT == 1:
        if WF == 0 or WF == 1:
            y = acc * tl.load(f_ptr + nn)[None, :]
        else:
            y = acc
        _finish(y, out_ptr, out_stride, w2_ptr, w2_stride, rows, n, omask, R, inverse, scale, b_ptr, r_ptr, EPI,
                T, pid_n * (BN // G), N // G, 16, BN, G, EACT)
    else:
        part = out_ptr + rows[:, None] * N + n[None, :]   # part 0's sums of the tile; part s's s * T * N past them
        if FOLD:
            tl.store(part + pid_s * T * N, acc, mask=omask, cache_modifier=".cg")
            tl.debug_barrier()   # every thread's sums stored before the count
            if tl.atomic_add(c_ptr + pid_n, 1, sem="acq_rel", scope="gpu") == SPLIT - 1:   # the tile's last part
                y = tl.load(part, mask=omask, other=0., cache_modifier=".cg")
                for s in tl.static_range(1, SPLIT):
                    y += tl.load(part + s * T * N, mask=omask, other=0., cache_modifier=".cg")
                if WF == 0 or WF == 1:
                    y = y * tl.load(f_ptr + nn)[None, :]
                _finish(y, fin_ptr, out_stride, w2_ptr, w2_stride, rows, n, omask, R, inverse, scale, b_ptr, r_ptr,
                        EPI, T, pid_n * (BN // G), N // G, 16, BN, G, EACT)
                tl.atomic_xchg(c_ptr + pid_n, 0, sem="relaxed", scope="gpu")   # zero again for the next call
        else:
            tl.store(part + pid_s * T * N, acc, mask=omask)


@triton.jit(do_not_specialize=["T"])
def _reduce_kernel(part_ptr, f_ptr, out_ptr, T, N, out_stride, w2_ptr, w2_stride, R, inverse, scale, b_ptr, r_ptr,
                   SPLIT: tl.constexpr, BN: tl.constexpr, HAS_F: tl.constexpr, EPI: tl.constexpr = 0,
                   PDL: tl.constexpr = 0, G: tl.constexpr = 1, EACT: tl.constexpr = 0):
    t = tl.program_id(1)
    if G == 1:
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        nmask = n < N
    else:
        n, nmask, _ = _grouped_rows(tl.program_id(0), N, BN, G)
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    acc = tl.load(part_ptr + t * N + n, mask=nmask, other=0.)
    for s in tl.static_range(1, SPLIT):
        acc += tl.load(part_ptr + s * T * N + t * N + n, mask=nmask, other=0.)
    if HAS_F:
        y = acc * tl.load(f_ptr + n, mask=nmask, other=0.)
    else:
        y = acc
    # one output row a program: _finish's [rows x n] form with one row
    one = tl.arange(0, 1)
    _finish(y[None, :], out_ptr + t * out_stride, 0, w2_ptr + t * w2_stride, 0, one, n, nmask[None, :], R, inverse,
            scale, b_ptr, r_ptr, EPI, 1, tl.program_id(0) * (BN // G), N // G, 1, BN, G, EACT)


def partial_elements(rows: int, n: int, split: int) -> int:
    """FP32 elements the dot path's partial sums of a call take (0 for one part)."""
    return split * rows * n if split > 1 else 0


_PDL = {}


def programmatic(device):
    """Whether the dot path launches as a programmatic dependent on `device`: PDL on, the kernel core's switch on
    (CRIT_PDL), compute capability 9.0 or newer and a Triton that has griddepcontrol."""
    if not PDL or not HAS_GDC or not programmatic_enabled():
        return False
    device = torch.device(device)
    if device not in _PDL:
        _PDL[device] = torch.cuda.get_device_capability(device)[0] >= 9
    return _PDL[device]


def epilogue_width(finish, N):
    """The output columns of a call with epilogue `finish` over N rows of the matrix: silu_gates' R, act_mul's and
    softplus_decay's N / 2, stream_sum's N / streams; N without one."""
    if finish is None:
        return N
    if finish[0] == "silu_gates":
        return finish[1]
    if finish[0] in ("act_mul", "softplus_decay"):
        return N // 2
    if finish[0] == "stream_sum":
        return N // finish[1].shape[1]
    raise ValueError(f"the dot path's epilogues are silu_gates, act_mul, stream_sum and softplus_decay, not "
                     f"{finish[0]}")


def _grouped(finish, x, N, out):
    """(EPI, G, EACT, w2, w2_stride, R, scale, bias, rate) of a grouped epilogue: ("act_mul", ACT), out [M][N / 2];
    ("stream_sum", streams, ACT, scale), streams [M][S][N / S] (unit column stride, S in STREAM_PARTS), out
    [M][N / S]; ("softplus_decay", bias, rate, beta), x BF16, bias and rate FP32 [N / 2], out and beta FP32
    [M][N / 2] (unit column stride)."""
    M = x.shape[0]
    if finish[0] == "act_mul":
        if N % 2 or tuple(out.shape) != (M, N // 2):
            raise ValueError(f"act_mul: an even N and out [{M}][N / 2], not N {N} and out {tuple(out.shape)}")
        return EPI_ACT_MUL, 2, int(finish[1]), out, 0, N, 1.0, out, out
    if finish[0] == "softplus_decay":
        _, bias, rate, beta = finish
        half = N // 2
        if N % 2 or x.dtype != torch.bfloat16 or any(
                t.dtype != torch.float32 or tuple(t.shape) != (half,) or t.stride(-1) != 1 for t in (bias, rate)) \
                or any(t.dtype != torch.float32 or tuple(t.shape) != (M, half) or t.stride(-1) != 1
                       for t in (out, beta)) or len({t.device for t in (bias, rate, out, beta)}) != 1:
            raise ValueError(f"softplus_decay: an even N, BF16 rows, bias and rate FP32 [N / 2] and out and beta FP32 "
                             f"[{M}][N / 2] on one device, not N {N} and out {tuple(out.shape)}")
        return EPI_SOFTPLUS_DECAY, 2, 0, beta, beta.stride(0), N, 1.0, bias, rate
    _, streams, act, scale = finish
    S = streams.shape[1] if streams.dim() == 3 else 0
    if S not in STREAM_PARTS or N % S or tuple(streams.shape) != (M, S, N // S) or streams.stride(-1) != 1 \
            or tuple(out.shape) != (M, N // S) or streams.device != out.device:
        raise ValueError(f"stream_sum: streams [{M}][S][N / S] (S {' or '.join(map(str, STREAM_PARTS))}, unit "
                         f"column stride) and out [{M}][N / S], not {tuple(streams.shape)} and {tuple(out.shape)}")
    return EPI_STREAM_SUM, S, int(act), streams, streams.stride(0), streams.stride(1), float(scale), out, out


def _hooks(prologue, finish, x, N, out):
    """(PRO, ACT, EPI, w2, w2_stride, R, inverse, scale, G, EACT, bias, rate) of a call's hooks: prologue None or
    ("act_mul", ACT code); epilogue None, ("silu_gates", R, divisor, scale, w) with w FP32 [M][N - R] (or None at
    N == R), or a grouped one (_grouped)."""
    pro, act = PRO_NONE, 0
    if prologue is not None:
        if prologue[0] != "act_mul":
            raise ValueError(f"the dot path's prologues are act_mul, not {prologue[0]}")
        pro, act = PRO_ACT_MUL, int(prologue[1])
    epi, w2, w2s, r, inverse, scale = EPI_STORE, out, 0, N, 1.0, 1.0
    if finish is not None and finish[0] in ("act_mul", "stream_sum", "softplus_decay"):
        epi, g, eact, w2, w2s, r, scale, bias, rate = _grouped(finish, x, N, out)
        return pro, act, epi, w2, w2s, r, inverse, scale, g, eact, bias, rate
    if finish is not None:
        if finish[0] != "silu_gates":
            raise ValueError(f"the dot path's epilogues are silu_gates, act_mul, stream_sum and softplus_decay, not "
                             f"{finish[0]}")
        _, r, divisor, scale, w2 = finish
        if not 0 < r <= N or (w2 is None) != (r == N) or (w2 is not None and (
                w2.dtype != torch.float32 or tuple(w2.shape) != (x.shape[0], N - r) or w2.stride(-1) != 1)):
            raise ValueError(f"silu_gates: R in 1..{N} and w FP32 [{x.shape[0]}][N - R] (None at N == R)")
        # torch's divide of a CUDA tensor by a number: times the FP32 reciprocal of fp32(divisor), as silu_gates
        epi = EPI_SILU_GATES
        inverse = float(torch.tensor(1.0 / float(torch.tensor(float(divisor), dtype=torch.float32)),
                                     dtype=torch.float32))
        w2s = 0 if w2 is None else w2.stride(0)
        w2 = out if w2 is None else w2
    return pro, act, epi, w2, w2s, int(r), inverse, float(scale), 1, 0, out, out


def counter_count(n: int, plan) -> int:
    """The tile counters a call of the dot path with this plan folds its parts with: one an output tile (0 for one
    part, which needs none)."""
    bn, _, _, split = plan
    return triton.cdiv(n, bn) if split > 1 else 0


def dot(weights, x, w, scales, zeros, factor, out, group, plan, partial=None, dot_dtype=None, prologue=None,
        epilogue=None, counters=None):
    """The dot path on x [M][K] (M <= 16), plan (BN, BK, warps, split) with K a multiple of split * BK (BF16 weights:
    BK at most 16384 / BN, a stage's block within shared memory; a larger one runs that); dot_dtype the operands'
    type (None: x's). partial: FP32 with partial_elements(M, N, split) elements or more when split > 1 (None
    allocates them). counters: int32 zeros, counter_count(N, plan) or more, with which the parts are added in the dot
    kernel's own launch (FOLD; left zero); None or fewer: a reduce kernel adds them (the same bits either way).
    prologue, epilogue: the fused hooks above (None: none), each output with the bits the separate kernels give:
    prologue ("act_mul", ACT) takes x [M][2K] (gates | values; out is computed as act(gates) * values times the
    matrix); epilogue ("silu_gates", R, divisor, scale, w) writes out [M][R] and w [M][N - R]; ("act_mul", ACT) out
    [M][N / 2], the gated product of the outputs' halves; ("stream_sum", streams, ACT, scale) out [M][N / S], the
    streams [M][S][N / S] summed under the outputs as their gates; ("softplus_decay", bias, rate, beta) out and beta
    FP32 [M][N / 2], the decay of the second half and the sigmoid of the first (EPI 2, 3, 4 above)."""
    bn, bk, warps, split = plan
    if weights == formats.BF16 and bn * bk > 16384:
        bk = max(128, 16384 // bn)   # a [BN x BK] BF16 block a stage within shared memory: the order of that BK
    M = x.shape[0]
    K = x.shape[1] // 2 if prologue is not None else x.shape[1]
    N = w.shape[0] if epilogue is not None else out.shape[1]
    pro, act, epi, w2, w2s, r, inverse, scale, g, eact, bias, rate = _hooks(prologue, epilogue, x, N, out)
    if bn % g:
        raise ValueError(f"a grouped epilogue of {g} parts takes BN a multiple of {g}, not {bn}")
    hw, hw8 = hardware(x.device), hardware_fp8(x.device)
    pdl = programmatic(x.device)
    dtype = tl.float16 if (dot_dtype or x.dtype) == torch.float16 else tl.bfloat16
    s = w if scales is None else scales
    z = w if zeros is None else zeros
    f = w if factor is None else factor
    grid = (triton.cdiv(N, bn), split)
    hooks = dict(PRO=pro, ACT=act, PDL=int(pdl), G=g, EACT=eact)
    if split == 1:
        _dot_kernel[grid](x, w, s, z, f, out, M, N, K, K, max(int(group), 1), x.stride(0), out.stride(0),
                          w2, w2s, r, inverse, scale, bias, rate, out, out, BN=bn, BK=bk, SPLIT=1, WF=weights, DOT=dtype, HW=hw,
                          HW_FP8=hw8, EPI=epi, num_warps=warps, launch_pdl=pdl, **hooks)
        return out
    need = partial_elements(M, N, split)
    if partial is None:
        partial = torch.empty(need, dtype=torch.float32, device=x.device)
    elif partial.numel() < need or partial.dtype != torch.float32:
        raise ValueError(f"{split} parts of K take an FP32 partial buffer of {need} elements or more")
    fold = counters is not None and counters.numel() >= grid[0] and switch_on("CRIT_FOLD")
    if fold and (counters.dtype != torch.int32 or counters.device != x.device):
        raise ValueError("the dot path's counters are int32 zeros on the call's device")
    _dot_kernel[grid](x, w, s, z, f, partial, M, N, K, K // split, max(int(group), 1), x.stride(0), out.stride(0),
                      w2, w2s, r, inverse, scale, bias, rate, out, counters if fold else out, BN=bn, BK=bk,
                      SPLIT=split,
                      WF=weights, DOT=dtype, HW=hw, HW_FP8=hw8, EPI=epi if fold else EPI_STORE, FOLD=int(fold),
                      num_warps=warps, launch_pdl=pdl, **hooks)
    if fold:
        return out
    _reduce_kernel[(triton.cdiv(N, 1024), M)](partial, f, out, M, N, out.stride(0), w2, w2s, r, inverse, scale,
                                              bias, rate, SPLIT=split, BN=1024, HAS_F=weights in (0, 1), EPI=epi,
                                              PDL=int(pdl), G=g, EACT=eact, num_warps=4, launch_pdl=pdl)
    return out


def dot_rule(n: int, k: int, multiprocessors: int):
    """(BN, BK, warps, split) from the matrix's shape and the multiprocessor count alone: 64 rows and 8 warps a program
    from 16384 rows on, else 32 and 4; BK 256 (512 from 65536 rows on, 128 where 256 does not divide K); K split in two,
    four, ... while the programs are fewer than the multiprocessors and each part keeps at least 4 BK. (Measured on an
    RTX 5090 over ten FP8 matrices of three models, 640 to 248320 rows, at 1 to 16 rows: within 1-6% of the best tile
    of a sweep.)"""
    if k % 128:
        raise ValueError(f"the dot path takes K a multiple of 128, not {k}")
    bn, warps = (64, 8) if n >= 16384 else (32, 4)
    bk = 512 if n >= 65536 and k % 512 == 0 else 256 if k % 256 == 0 else 128
    split = 1
    while triton.cdiv(n, bn) * split < multiprocessors and k % (2 * split * bk) == 0 and k // (2 * split) >= 4 * bk:
        split *= 2
    return bn, bk, warps, split


def dot_rule_nibbles(n: int, k: int, multiprocessors: int, int4: bool = False):
    """(BN, BK, warps, split) for a matrix of two codes a byte (NVFP4, INT4 with a zero point), from its shape and the
    multiprocessor count: their decode, not the loads, bounds a program, so 64 rows and 4 warps a program, BK 256 (INT4,
    which decodes twice the operands: 128; 128 where 256 does not divide K), K split in two, four, ... while the
    programs are fewer than four a multiprocessor and each part keeps at least 4 BK. (Measured on an RTX 5090 over
    34816 x 5120, 5120 x 17408 and 12288 x 5120 at 1 and 16 rows: the rule's plan is the best or within 10% of it.)"""
    if k % 128:
        raise ValueError(f"the dot path takes K a multiple of 128, not {k}")
    bn, warps = 64, 4
    bk = 128 if int4 or k % 256 else 256
    split = 1
    while triton.cdiv(n, bn) * split < 4 * multiprocessors and k % (2 * split * bk) == 0 and k // (2 * split) >= 4 * bk:
        split *= 2
    return bn, bk, warps, split


# ---- the structure gemv-triton: knobs from the tuning ----

def _lookup(structure, key, rows):
    """(configuration index, knobs) the build's tuning gives `structure` for the key and row count (_crit_tuning's
    knobs(), with the index)."""
    t = _crit_tuning.TUNING[structure]
    if structure in _crit_tuning.SELECTED:
        i = _crit_tuning.SELECTED[structure]
        return i, dict(t["configs"][i])
    fields = _crit_tuning.KEYS[structure]
    for e in t["table"]:
        k = e["key"]
        if (k is None or all(int(k[f]) == int(key[f]) for f in fields)) and e["rows"][0] <= rows <= e["rows"][1]:
            return e["config"], dict(t["configs"][e["config"]])
    return 0, dict(t["configs"][0])


def tuned(weights, n, k, rows):
    """gemv-triton's knobs for (weights, N, K) at a row count: the tuning's table, or its defaults (every knob 0, the
    rule's)."""
    return _lookup("gemv-triton", {"weights": weights, "N": n, "K": k}, rows)[1]


def rule_mul(weights, k, x_dtype):
    """The multiply path an untuned build takes: dot where K is a multiple of 128 and the format's values are exact in
    the dot's type (x's: BF16 for NVFP4, FP8, BF16 and INT4's two parts; FP16 for NVFP4 and FP8), fma elsewhere
    (MXFP8 always: its power of two per 32 can leave BF16's range; a tuning may still pick the dot path for it)."""
    if k % 128:
        return MUL_FMA
    if x_dtype == torch.bfloat16:
        return MUL_DOT if weights in (formats.NVFP4, formats.FP8, formats.BF16, formats.INT4_ZP) else MUL_FMA
    return MUL_DOT if weights in (formats.NVFP4, formats.FP8) else MUL_FMA


def plan(weights, n, k, rows, x_dtype=torch.bfloat16, device=None):
    """("fma", BLOCK_N, BLOCK_K, warps, stages) or ("dot", (BN, BK, warps, split)) for a call: gemv-triton's tuning
    for (weights, N, K) and the row count, the rule for knobs left 0. A plan the matrix cannot take (the dot path's K
    not a multiple of split * BK) falls back to the rule; K not a multiple of 128 always takes fma."""
    config = _lookup("gemv-triton", {"weights": weights, "N": n, "K": k}, rows)[1]
    mul = config["MUL"] or rule_mul(weights, k, x_dtype)
    if mul == MUL_DOT and k % 128 == 0 and not (weights == formats.BF16 and x_dtype != torch.bfloat16):
        p = (config["BN"], config["BK"], config["WARPS"], config["SPLIT"])
        if 0 in p or p[0] < 16 or k % (p[1] * p[3]):
            sms = multiprocessors(device or "cuda")
            p = (dot_rule_nibbles(n, k, sms, weights == formats.INT4_ZP)
                 if weights in (formats.NVFP4, formats.INT4_ZP) else dot_rule(n, k, sms))
        return "dot", p
    bn = config["BN"] if config["BN"] <= 32 else 0
    bk = config["BK"] if bn and config["BK"] else BLOCK_K
    return "fma", bn, bk, config["WARPS"] or 4, config["STAGES"] or 3


def _check(weights, x, codes, out, scales, factor, zeros, group):
    if weights not in WEIGHTS.values():
        raise ValueError(f"gemv_any: weights is one of {sorted(WEIGHTS.values())}, not {weights}")
    if x.dim() != 2 or not 1 <= x.shape[0] <= MAX_ROWS or x.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError(f"gemv_any: x [1..{MAX_ROWS}][K] with unit column strides, not {tuple(x.shape)}")
    M, K = x.shape
    N = codes.shape[0]
    per = 2 if weights in (formats.NVFP4, formats.INT4_ZP) else 1
    if codes.shape[1] * per != K or tuple(out.shape) != (M, N):
        raise ValueError(f"gemv_any: codes [N][K{' / 2' if per == 2 else ''}] and out [M][N] for x {tuple(x.shape)}, "
                         f"not {tuple(codes.shape)} and {tuple(out.shape)}")
    if weights == formats.NVFP4 and (K % 16 or scales is None or factor is None):
        raise ValueError("gemv_any: NVFP4 takes K a multiple of 16, E4M3 scales [N][K / 16] and a row factor [N]")
    if weights == formats.FP8 and (K % 16 or factor is None):
        raise ValueError("gemv_any: FP8 takes K a multiple of 16 and FP32 row scales [N]")
    if weights == formats.MXFP8 and (K % 32 or scales is None):
        raise ValueError("gemv_any: MXFP8 takes K a multiple of 32 and E8M0 scales [N][K / 32]")
    if weights == formats.BF16 and (K % 8 or codes.dtype != torch.bfloat16):
        raise ValueError("gemv_any: BF16 weights are a BF16 tensor, K a multiple of 8")
    if weights == formats.INT4_ZP and (group < 32 or group % 32 or K % group or scales is None or zeros is None):
        raise ValueError("gemv_any: INT4 takes a group a multiple of 32 dividing K, FP16 scales and zero points")


def gemv_any(x, weights, codes, out, scales=None, factor=None, zeros=None, group=0, partial=None, counters=None):
    """out [M][N] (any float dtype, unit column stride) = x [M][K] (M 1..16, BF16 or FP16, unit column stride) times
    the matrix in format `weights` (WEIGHTS; gemv-cuda's codes) on the Triton GEMV (structure gemv-triton):
    0 NVFP4: codes [N][K / 2] uint8, scales [N][K / 16] E4M3, factor [N] FP32 (the inverse global scale);
    1 FP8: codes [N][K] E4M3 (float8_e4m3fn or uint8), factor [N] FP32 row scales;
    2 MXFP8: codes [N][K] E4M3, scales [N][K / 32] E8M0 bytes;
    3 BF16: codes [N][K] BF16 (BF16 activations on the dot path);
    4 INT4 with a zero point: codes [N][K / 2] uint8 (repack_awq / repack_gptq), scales FP16 and zeros uint8
    [N][K / group], group a multiple of 32 dividing K.
    partial: the dot path's FP32 partial sums where it splits K (dot_partial_elements; None allocates them);
    counters: int32 zeros (dot_counter_count or more) with which it adds them in its own launch (None: a second
    kernel, the same bits)."""
    _check(weights, x, codes, out, scales, factor, zeros, group)
    M, K = x.shape
    N = codes.shape[0]
    w = codes if weights == formats.BF16 else codes.view(torch.uint8)
    s = None if scales is None else scales.view(torch.int16) if weights == formats.INT4_ZP else scales.view(torch.uint8)
    chosen = plan(weights, N, K, M, x.dtype, x.device)
    if chosen[0] == "dot":
        return dot(weights, x, w, s, zeros, factor, out, group, chosen[1], partial, counters=counters)
    return fma(weights, x, w, s, zeros, factor, out, group, *chosen[1:])
