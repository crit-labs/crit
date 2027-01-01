"""Normalization, rotary positions and gated products around a transformer's matmuls, one Triton kernel per call:
RMSNorm with a residual added in place (an FP32 residual stream beside 16-bit rows), an offset weight (a zero-centred
weight stored as weight - 1), one weight per group of rows (several residual streams normalized at once) and a chosen
output dtype; query/key head norms, alone or with rotary positions; the gated RMSNorm of linear-attention outputs;
rotary positions (half or interleaved pairs, partial, inverse frequencies or a cos|sin table); SiLU, GELU and sigmoid
products; L2 norms; the mixes of several residual streams: a gated or weighted sum over the streams, and one row
added into every stream with a weight per stream. Fused forms save launches where a layer runs these back to back:
the query and key norms with rotary positions in one launch, a row added into the streams with the streams' norms, and
the softplus log-decay and sigmoid gate of a state-space or gated linear-attention layer.

Inputs BF16, FP16 or FP32 on a CUDA device, each read in its own dtype; FP32 inside; one rounding, to out_dtype (by
default the dtype of the tensor normalized or gated). The last dimension is contiguous and the others may have any
strides (views of a fused projection's output). Each row's bits are independent of the rows beside it and of the row
count, so decode rows, verify windows and prompt rows agree: a launch's specialization never depends on the row count
(dimensions of size 1 keep their strides), and a layout the kernels cannot read aligned (a base address or a row stride
that is not a multiple of 16) is copied into aligned buffers first, so every row is read by one layout. Nothing
synchronizes with the host and every allocation (the result unless `out` is given, and those copies) comes from
torch's caching allocator, so CUDA graphs capture every call, a shape's first one too (it compiles inside the capture).
Every tensor of a call is on one device, the one the call runs on.

Knobs: each kernel's launch constants (values a program holds, values a warp covers, block sizes, warp counts) come
from the build's tuning (_crit_tuning, written by crit_kernels.build from a sweep's table or kernel.json's defaults)
per call shape. A row's reduction order follows from its width and the knobs of structures rows, rope and long-rows,
which are looked up by the width alone, never by the row count: no tuning can make a row's bits depend on the rows
beside it. The elementwise kernels' knobs (act-mul, stream-sum, stream-add, softplus-decay) change speed only and may
differ by row count.
"""
import contextlib
import functools
from typing import Optional

import torch
from crit_kcore.load import programmatic_enabled

from . import _crit_tuning, _triton

__all__ = ["FUSABLE", "GATED_ADD_EXACT", "QUANTIZE", "gated_add", "gated_rms_norm", "gelu_mul", "l2_norm", "rms_norm",
           "relu_square", "rms_norm_fp8_rows", "rms_norm_heads", "rms_norm_nvfp4",
           "rms_norm_rope", "rms_norm_rope_pair", "nvfp4_scale_bytes",
           "rope", "rope_pair", "sigmoid_mul", "silu_gates", "silu_mul", "softplus_decay", "stream_add",
           "stream_add_norm", "stream_sum", "routed_add", "routed_stream_add_norm", "ROUTED_DTYPES"]

FLOATS = (torch.bfloat16, torch.float16, torch.float32)
QUANT_WARPS = 8          # a quantizing act-mul or stream-sum program holds a whole row: its warps (no bits)
WIDEST_BLOCK = 16384     # rows wider than this run in the long-rows kernel (structure long-rows)
ONE_PASS_BLOCK = 32768   # the long-rows kernel's widest block held in registers in one pass (CHUNK 0)
STYLES = {"half": 1, "interleaved": 2}
GATES = {"silu": 1, "sigmoid": 2}
SILU_FIRST, BIAS = 3, 4   # the rows kernel's other uses of its second operand (_triton.py's GATE codes)
LAYOUTS = ("halves", "interleaved")
APPROXIMATIONS = {"none": 1, "tanh": 2}
STREAM_GATES = {"none": 4, "silu": 0, "gelu": 1, "gelu_tanh": 2, "sigmoid": 3}
GATED_ADD_EXACT = ("none", "sigmoid")   # gated_add's activations whose result has the bits of torch's operations
QUANTIZE = ("fp8_rows", "fp8_codes")   # the projections' activation forms a row function also gives its rows in (quantize=)
# The calls whose arithmetic is the kernel core's definition (crit_kcore.epilogue: act_mul, silu_gates, gated_add,
# act, softplus_decay, sigmoid_torch), so a fused hook of that name in another kernel (crit_plugins.fused: decode-gemv's
# dot GEMV, grouped-experts' combine; row-ops' root_gate) gives their bits: act_mul is silu_mul's, gelu_mul's and
# sigmoid_mul's kernel (act_mul_kernel), stream_sum its gated sum, softplus_decay its decay and beta
FUSABLE = ("silu_mul", "gelu_mul", "gelu_tanh_mul", "sigmoid_mul", "silu_gates", "gated_add", "act_mul", "stream_sum",
           "softplus_decay", "routes")
# "routes" the other way round: an experts plugin hands its block's routes over uncombined (crit_plugins.fused's
# EXPERT_HOOKS routes) and routed_stream_add_norm combines them in its own launch with the combine's bits
ROUTED_DTYPES = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}   # the dtypes a combine stores its rows in

_KNOBS = {}


def _knobs(structure, rows, **key):
    """A structure's knobs for a shape key and row count: the build's tuning, else kernel.json's defaults. Kept per
    call shape, except while a sweep has selected a configuration (crit_kernels.build.select), which is read afresh."""
    if getattr(_crit_tuning, "SELECTED", None):
        return _crit_tuning.knobs(structure, key, rows)
    at = (structure, rows, *key.values())
    found = _KNOBS.get(at)
    if found is None:
        if len(_KNOBS) > 4096:
            _KNOBS.clear()
        found = _KNOBS[at] = _crit_tuning.knobs(structure, key, rows)
    return found


def _launch(kernel, structure, rows, call, **key):
    """Launch a kernel of a structure whose knobs follow the row count: call(knobs) gives the launch's (grid,
    arguments, options). A compiled kernel's first launch compiles the shape key's other knob sets too
    (_crit_tuning.launch), so a later row count compiles nothing: a request after load launches what load compiled."""
    return _crit_tuning.launch(kernel, structure, key, _knobs(structure, rows, **key), call)


_PDL = {}
# Every kernel launches as a programmatic dependent where the device has it: it lets the next one start, then waits for the
# one before it (crit_kcore.load's gdc_relay; tests and A/Bs set False).
PDL = True


def _pdl(device):
    """Programmatic dependent launch on this device: compute capability 9.0 or newer, a Triton that has it, and the
    kernel core's switch on (CRIT_PDL, crit_kcore.load.programmatic_enabled)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _PDL:
        _PDL[index] = _triton.HAS_GDC and torch.cuda.get_device_capability(index)[0] >= 9
    return _PDL[index] and programmatic_enabled()


def _dependent(device):
    """A kernel's launch options: a programmatic dependent where PDL and the device allow."""
    pdl = int(PDL and _pdl(device))
    return dict(PDL=pdl, launch_pdl=bool(pdl))


def _cdiv(a, b):
    return -(-a // b)


def _block(width):
    return max(16, 1 << (width - 1).bit_length())


def _warps(block, rows, span):
    return max(1, min(16, block * rows // span))


# The tokens from which a token's rows that take several programs of the rows kernel are quantized in their launch too.
# The programs of such a launch run one after another in the token's own, which a call of few tokens waits for; a prompt
# chunk of many has more tokens than the GPU runs at once, and saves the pre-pass's read of every row.
MANY_TOKENS = 1024


def _one_launch(width, group, tokens):
    """Whether the launch that makes `tokens` tokens' `group` rows of `width` values also quantizes them
    (token_rows_kernel): where one program of the rows kernel holds a token's rows, as many programs' work at once as
    before, or from MANY_TOKENS tokens on. Else they carry nothing and the projection quantizes them (4 streams of
    2,048 at 9 tokens: 0.9 us more a call in one launch on an RTX 5090)."""
    if _block(width) > WIDEST_BLOCK:
        return False
    rows = _config(width)[1]
    return rows % group == 0 or (tokens >= MANY_TOKENS and group % rows == 0)


def _config(width, structure="rows"):
    """(BD, HB, span): a program's block of HB rows of BD values and the values a warp covers (the warp count is
    _warps(BD, HB, span)), from the row width and the structure's knobs, looked up by the width alone."""
    block = _block(width)
    k = _knobs(structure, 1, D=width)
    return block, max(1, k["ELEMENTS"] // block), k["SPAN"]


def _long_config(width):
    """(CHUNK, warps, one pass) of the long-rows kernel for rows of `width` values, by the width alone: CHUNK 0
    is the row's block (its width rounded up to a power of two) in one pass where that is at most ONE_PASS_BLOCK
    values, else 4,096 values a step in two passes; WARPS 0 is 16 in one pass, 8 in two. A CHUNK at least the row's
    block reads the row once."""
    k = _knobs("long-rows", 1, D=width)
    chunk, block = k["CHUNK"], _block(width)
    if chunk == 0:
        chunk = block if block <= ONE_PASS_BLOCK else 4096
    one = chunk >= block
    warps = k["WARPS"] or (16 if one else 8)
    return (block if one else chunk), warps, one


def _check(x, what="x", device=None):
    if not x.is_cuda or x.dtype not in FLOATS:
        raise ValueError(f"{what} is a BF16, FP16 or FP32 CUDA tensor, not {x.dtype} on {x.device}")
    if device is not None and x.device != device:
        raise ValueError(f"{what} is on {x.device}, the call's tensors on {device}")
    if x.dim() < 1 or x.shape[-1] < 1 or (x.stride(-1) != 1 and x.shape[-1] > 1):
        raise ValueError(f"{what}'s last dimension is contiguous")


def _on(x):
    """The launch context: x's device when it is not the current one."""
    if x.device.index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(x.device)


def _aligned(tensors, strides):
    """Whether the kernels read every tensor aligned: 16-byte base addresses and row strides that are multiples of 16
    (a launch's specialization then never depends on the rows given)."""
    return (all(t.data_ptr() % 16 == 0 for t in tensors)
            and all(a % 16 == 0 and b % 16 == 0 for a, b in strides))


def _padded(t, copy=True):
    """t's values in an aligned buffer whose rows are padded to a multiple of 16 values (a view of t's shape)."""
    width = t.shape[-1]
    buffer = torch.empty((*t.shape[:-1], _cdiv(width, 16) * 16), dtype=t.dtype, device=t.device)[..., :width]
    if copy:
        buffer.copy_(t)
    return buffer


def _collapse(shape, tensors):
    """(A, B, [(sa, sb)]) such that row a * B + b of every tensor sits at a * sa + b * sb, from shape[:-1] and each
    tensor's strides, or None when the leading dimensions do not merge into two levels for every tensor. Dimensions of
    size 1 count with their strides like any other, so a call of one row merges the way a call of many does."""
    dims = []
    for i, size in enumerate(shape[:-1]):
        strides = [t.stride(i) for t in tensors]
        if dims and all(outer == size * inner for outer, inner in zip(dims[-1][1], strides)):
            dims[-1] = (dims[-1][0] * size, strides)
        else:
            dims.append((size, strides))
    if len(dims) > 2:
        return None
    if not dims:
        return 1, 1, [(0, 0)] * len(tensors)
    if len(dims) == 1:
        return dims[0][0], 1, [(s, 0) for s in dims[0][1]]
    (a, outer), (b, inner) = dims
    return a, b, list(zip(outer, inner))


def _result(x, shape, out_dtype, out):
    out_dtype = out_dtype or x.dtype
    if out_dtype not in FLOATS:
        raise ValueError(f"out_dtype is bf16, fp16 or fp32, not {out_dtype}")
    if out is None:
        return torch.empty(shape, dtype=out_dtype, device=x.device)
    if tuple(out.shape) != tuple(shape) or out.dtype != out_dtype or out.device != x.device:
        raise ValueError(f"out is {tuple(out.shape)} {out.dtype} on {out.device}; the result is {tuple(shape)} "
                         f"{out_dtype} on {x.device}")
    if shape[-1] > 1 and out.stride(-1) != 1:
        raise ValueError("out's last dimension is contiguous")
    return out


def _quantized(y, tokens, width, quantize):
    """The buffers of y's token rows ([tokens][width]: a token's heads or streams one row) in the projections'
    activation form `quantize`, or None where the launch does not quantize them: fp8_rows, each row as mma-rows'
    quantize_fp8_rows gives it, (values BF16 [tokens][width]: each E4M3 value, scale FP32 [tokens]); fp8_codes, the
    same with the values as E4M3 codes (bytes). For BF16 rows
    of a multiple of 16 values that fit one block and lie one after another."""
    if quantize is None:
        return None
    if quantize not in QUANTIZE:
        raise ValueError(f"quantize is one of {', '.join(QUANTIZE)}, not {quantize!r}")
    if y.dtype != torch.bfloat16 or width % 16 or _block(width) > WIDEST_BLOCK or tokens == 0 or not y.is_contiguous():
        return None
    return (torch.empty(tokens, width, dtype=torch.uint8 if quantize == "fp8_codes" else torch.bfloat16, device=y.device),
            torch.empty(tokens, dtype=torch.float32, device=y.device))


def _carry(y, quantize, found):
    """y with its rows in the form `quantize` attached (y.quantized: {form: tensors, "version": y's version, which
    torch's in-place writes move}), which a projection reads in place of quantizing the rows again."""
    y.quantized = {quantize: found, "version": y._version}
    return y


def _weight(weight, x):
    """(groups, row stride, grouped) of a weight [dim], or [groups][dim] whose row g weighs the rows of x at index g of
    its second-to-last dimension."""
    width = x.shape[-1]
    if weight is None:
        return 1, 0, False
    if weight.device != x.device or weight.shape[-1] != width or weight.stride(-1) != 1:
        raise ValueError(f"a weight of shape {tuple(weight.shape)} for rows of {width} (its last dimension contiguous, "
                         f"on {x.device})")
    if weight.dim() == 1:
        return 1, 0, False
    if weight.dim() != 2 or x.dim() < 2 or x.shape[-2] != weight.shape[0]:
        raise ValueError(f"a weight of shape {tuple(weight.shape)}: [dim], or [groups][dim] with groups x's "
                         f"second-to-last dimension (x is {tuple(x.shape)})")
    return weight.shape[0], weight.stride(0), True


def _bias(bias, x):
    """A bias [dim] as the rows of x read it."""
    _check(bias, "bias", x.device)
    if tuple(bias.shape) != (x.shape[-1],):
        raise ValueError(f"a bias of shape {tuple(bias.shape)} for rows of {x.shape[-1]}")
    return bias.expand(x.shape)


def _rows(x, weight, eps, offset, norm, residual=None, z=None, gate=0, out_dtype=None, out=None, quantize=None):
    """The rows kernel without rope (or the two-pass kernel past WIDEST_BLOCK) over every last-dimension row; with
    quantize, the token kernel where it quantizes x's leading-dimension rows (_quantized)."""
    _check(x)
    width = x.shape[-1]
    groups, swg, grouped = _weight(weight, x)
    for other, what in ((residual, "residual"), (z, "z")):
        if other is not None:
            _check(other, what, x.device)
            if other.shape != x.shape:
                raise ValueError(f"{what} of shape {tuple(other.shape)} for x of shape {tuple(x.shape)}")
    y = _result(residual if residual is not None else x, x.shape, out_dtype, out)
    present = [t for t in (x, residual, z, y) if t is not None]
    layout = _collapse(x.shape, present)
    if layout is None or not _aligned(present + ([weight] if weight is not None else []), layout[2]):
        # a layout the kernels cannot read aligned in two levels: aligned padded copies, the results copied back
        kept = None if residual is None else _padded(residual)
        found = _padded(y, copy=False)
        if weight is not None and weight.data_ptr() % 16:
            weight = weight.clone()
        _rows(_padded(x), weight, eps, offset, norm, kept, None if z is None else _padded(z), gate, y.dtype, found,
              quantize)
        if kept is not None:
            residual.copy_(kept)
        y.copy_(found)
        if hasattr(found, "quantized"):
            y.quantized = found.quantized
        return y
    A, B, strides = layout
    found = iter(strides)
    sx = next(found)
    sr = next(found) if residual is not None else (0, 0)
    sz = next(found) if z is not None else (0, 0)
    sy = next(found)
    n_rows = A * B
    if n_rows == 0:
        return y
    w = weight if weight is not None else x
    r = residual if residual is not None else x
    g = z if z is not None else x
    tokens = x.shape[0] if x.dim() > 1 else 1
    quant = _quantized(y, tokens, n_rows // tokens * width, quantize) \
        if _one_launch(width, n_rows // tokens, tokens) else None
    with _on(x):
        if quant is not None:
            block, rows, span = _config(width)
            _triton.token_rows_kernel[(tokens,)](
                x, *sx, r, *sr, g, *sz, w, groups, swg, y, *sy, B, n_rows // tokens, width, float(eps), float(offset),
                x, 0, 0, quant[0], quant[0].stride(0), quant[1], NORM=norm, HAS_RES=residual is not None,
                HAS_W=weight is not None, GROUPED=grouped, GATE=gate, HAS_XW=False, HB=rows, BD=block,
                QB=_block(quant[0].shape[1]), num_warps=_warps(block, rows, span), **_dependent(x.device))
            _carry(y, quantize, quant)
        elif _block(width) <= WIDEST_BLOCK:
            block, rows, span = _config(width)
            _triton.rows_kernel[(_cdiv(n_rows, rows),)](
                x, *sx, r, *sr, g, *sz, w, groups, swg, y, *sy, x, x, 0, 1, n_rows, B, 1, width, 0, float(eps),
                float(offset), 1.0, x, 0, 0, NORM=norm, HAS_RES=residual is not None, HAS_W=weight is not None,
                GROUPED=grouped, GATE=gate, ROPE=0, TABLE=False, IN_PLACE=False, HAS_XW=False, HB=rows, BD=block,
                num_warps=_warps(block, rows, span), **_dependent(x.device))
        else:
            chunk, warps, one = _long_config(width)
            _triton.long_rows_kernel[(n_rows,)](
                x, *sx, r, *sr, g, *sz, w, groups, swg, y, *sy, B, width, float(eps), float(offset),
                NORM=norm, HAS_RES=residual is not None, HAS_W=weight is not None, GATE=gate, CHUNK=chunk,
                ONE_PASS=one, num_warps=warps, **_dependent(x.device))
    return y


def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, offset: float = 0.0,
             residual: Optional[torch.Tensor] = None, out_dtype: Optional[torch.dtype] = None,
             out: Optional[torch.Tensor] = None, quantize: Optional[str] = None,
             bias: Optional[torch.Tensor] = None):
    """y = x / sqrt(mean(x^2) + eps) * (offset + weight) per last-dimension row: weight [dim], [groups][dim] (row g
    for the rows at index g of x's second-to-last dimension: several streams or heads, each its own weight) or None.
    With residual (x's shape, its own dtype), the residual becomes residual + x in place, rounded to its dtype, those
    rows are normalized, and (y, residual) is returned; y's dtype defaults to the residual's then. quantize (a form
    of QUANTIZE): the same launch also writes each of x's leading-dimension rows (a token's heads or streams together,
    [tokens][the rest]) as the projections' quantizer of that form gives y's, where it can (BF16 rows of a multiple of
    16 values within one block), and y carries them as y.quantized[form]: (values, scale FP32 [tokens]), the values
    fp8_rows' in BF16 (each E4M3 value) or fp8_codes' as E4M3 bytes, what mma-rows' mm_rows and mm_prompt take with
    act_scale. y is the same with and without. bias [dim]: added to every row in FP32 after the weight (an adaptive
    norm's shift)."""
    y = _rows(x, weight, eps, offset, 1, residual=residual, z=None if bias is None else _bias(bias, x),
              gate=0 if bias is None else BIAS, out_dtype=out_dtype, out=out, quantize=quantize)
    return y if residual is None else (y, residual)


def _rows_quant(x, weight, eps, offset, residual, quant, q, scales, input_scale=1.0):
    """rms_norm's rows quantized as the projections' quantizers do (quant 1: FP8 rows, 2: NVFP4) into q and scales."""
    _check(x)
    if x.dim() != 2:
        raise ValueError(f"the quantizing norms take rows [M][K], not {tuple(x.shape)}")
    M, K = x.shape
    if _block(K) > WIDEST_BLOCK:
        raise ValueError(f"the quantizing norms take rows of at most {WIDEST_BLOCK} values, not {K}")
    if quant == 2 and K % 16:
        raise ValueError(f"NVFP4 rows hold 16-value blocks: K a multiple of 16, not {K}")
    groups, _, grouped = _weight(weight, x)
    if grouped:
        raise ValueError("the quantizing norms take one weight [K]")
    if residual is not None:
        _check(residual, "residual", x.device)
        if residual.shape != x.shape:
            raise ValueError(f"residual of shape {tuple(residual.shape)} for x of shape {tuple(x.shape)}")
    width = K if quant == 1 else K // 2
    if q.shape != (M, width) or q.dtype not in (torch.uint8, torch.float8_e4m3fn) + _FP4 or q.stride(-1) != 1 \
            or q.device != x.device:
        raise ValueError(f"codes are [{M}][{width}] bytes with contiguous rows on {x.device}")
    if quant == 1:
        if scales.shape != (M,) or scales.dtype != torch.float32 or not scales.is_contiguous():
            raise ValueError(f"FP8 row scales are FP32 [{M}]")
    else:
        need = _cdiv(M, 128) * 128 * _cdiv(K // 16, 4) * 4
        if scales.numel() != need or scales.element_size() != 1 or not scales.is_contiguous():
            raise ValueError(f"NVFP4 block scales are {need} bytes: cuBLASLt's 128 x 4 tiled layout of [{M}][{K // 16}]")
    present = [t for t in (x, residual) if t is not None]
    tensors = present + ([weight] if weight is not None else [])
    if not _aligned(tensors, [(t.stride(0), 0) for t in present]) or q.stride(0) % 16:
        kept = None if residual is None else _padded(residual)
        if weight is not None and weight.data_ptr() % 16:
            weight = weight.clone()
        aligned_q = _padded(q, copy=False) if q.stride(0) % 16 else q
        _rows_quant(_padded(x), weight, eps, offset, kept, quant, aligned_q, scales, input_scale)
        if kept is not None:
            residual.copy_(kept)
        if aligned_q is not q:
            q.copy_(aligned_q)
        return
    if M == 0:
        return
    w = weight if weight is not None else x
    r = residual if residual is not None else x
    block, rows, span = _config(K)
    with _on(x):
        _triton.rows_quant_kernel[(_cdiv(M, rows),)](
            x, x.stride(0), 0, r, r.stride(0), 0, w, q.view(torch.uint8), q.stride(0), scales.view(torch.uint8)
            if quant == 2 else scales, M, 1, K, float(eps), float(offset), float(input_scale), 1.0 / float(input_scale),
            _cdiv(K // 16, 4), HAS_RES=residual is not None, HAS_W=weight is not None, QUANT=quant, HB=rows, BD=block,
            num_warps=_warps(block, rows, span), **_dependent(x.device))


_FP4 = tuple(t for t in (getattr(torch, "float4_e2m1fn_x2", None),) if t is not None)


def rms_norm_fp8_rows(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, offset: float = 0.0,
                      residual: Optional[torch.Tensor] = None, q: Optional[torch.Tensor] = None,
                      scale: Optional[torch.Tensor] = None):
    """rms_norm of rows x [M][K] quantized for a W8A8 projection in the same launch: the E4M3 codes q [M][K] (uint8
    or float8_e4m3fn) and one FP32 scale a row (scale [M]: the row's absolute maximum / 448, at least 1e-12), the
    codes and scales of rms_norm's BF16 rows followed by the projections' FP8 row quantizer, without writing the rows.
    With residual, the residual becomes residual + x first, as in rms_norm. Returns (q, scale), or (q, scale,
    residual)."""
    q = torch.empty(x.shape, dtype=torch.uint8, device=x.device) if q is None else q
    scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device) if scale is None else scale
    _rows_quant(x, weight, eps, offset, residual, 1, q, scale)
    return (q, scale) if residual is None else (q, scale, residual)


def nvfp4_scale_bytes(rows: int, width: int) -> int:
    """Bytes of NVFP4 block scales for rows [rows][width] in cuBLASLt's 128 x 4 tiled layout."""
    return _cdiv(rows, 128) * 128 * _cdiv(width // 16, 4) * 4


def rms_norm_nvfp4(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, input_scale: float,
                   offset: float = 0.0, residual: Optional[torch.Tensor] = None, codes: Optional[torch.Tensor] = None,
                   scales: Optional[torch.Tensor] = None):
    """rms_norm of rows x [M][K] (K a multiple of 16) quantized for a W4A4 projection in the same launch: E2M1 codes
    [M][K / 2] (two a byte, the first in the low nibble) and one E4M3 scale a 16-value block under input_scale, in
    cuBLASLt's 128 x 4 tiled layout (nvfp4_scale_bytes(M, K) bytes), the codes and scales of rms_norm's BF16 rows
    followed by the projections' NVFP4 quantizer. Only real blocks' scales are written: give scales from torch.zeros
    (the layout's padding stays zero). With residual, as rms_norm. Returns (codes, scales), or (codes, scales,
    residual)."""
    codes = torch.empty(x.shape[0], x.shape[1] // 2, dtype=torch.uint8, device=x.device) if codes is None else codes
    if scales is None:
        scales = torch.zeros(nvfp4_scale_bytes(x.shape[0], x.shape[1]), dtype=torch.uint8, device=x.device)
    _rows_quant(x, weight, eps, offset, residual, 2, codes, scales, input_scale)
    return (codes, scales) if residual is None else (codes, scales, residual)


def rms_norm_heads(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, offset: float = 0.0,
                   out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """rms_norm of each head of x [tokens][heads][dim] (query and key norms), weight [dim] or [heads][dim]."""
    return _rows(x, weight, eps, offset, 1, out_dtype=out_dtype, out=out)


def gated_rms_norm(x: torch.Tensor, z: torch.Tensor, weight: Optional[torch.Tensor], eps: float, offset: float = 0.0,
                   activation: str = "silu", out_dtype: Optional[torch.dtype] = None,
                   out: Optional[torch.Tensor] = None, quantize: Optional[str] = None,
                   first: bool = False) -> torch.Tensor:
    """rms_norm of each last-dimension row of x times activation(z) element by element (silu or sigmoid); first:
    the gate (silu) is on the row its norm reads, rms_norm(x * silu(z)) with the product in FP32. quantize: as
    rms_norm's (each token's heads one quantized row)."""
    if activation not in GATES:
        raise ValueError(f"a gated norm's activation is one of {', '.join(GATES)}, not {activation!r}")
    if first and activation != "silu":
        raise ValueError(f"a gate ahead of the norm is silu, not {activation!r}")
    return _rows(x, weight, eps, offset, 1, z=z, gate=SILU_FIRST if first else GATES[activation], out_dtype=out_dtype, out=out,
                 quantize=quantize)


def l2_norm(x: torch.Tensor, eps: float = 1e-6, out_dtype: Optional[torch.dtype] = None,
            out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """x / sqrt(sum(x^2) + eps) per last-dimension row."""
    return _rows(x, None, eps, 0.0, 2, out_dtype=out_dtype, out=out)


def _rotary(freqs, rotary_dim, width, device):
    if freqs.device != device or freqs.dtype != torch.float32 or freqs.stride(-1) != 1:
        raise ValueError(f"freqs is a contiguous FP32 tensor on {device}")
    if freqs.dim() == 1:
        found = 2 * freqs.shape[0]
    elif freqs.dim() == 2:
        found = freqs.shape[1]
    else:
        raise ValueError("freqs is [rotary_dim / 2] inverse frequencies or a [positions][rotary_dim] cos|sin table")
    rotary_dim = found if rotary_dim is None else int(rotary_dim)
    if rotary_dim != found or rotary_dim < 2 or rotary_dim % 2 or rotary_dim > width:
        raise ValueError(f"rotary_dim {rotary_dim}: even, at most the heads' {width} values, and what freqs give "
                         f"({found})")
    return rotary_dim


def _rope(x, positions, freqs, rotary_dim, style, scale, weight, eps, offset, norm, out_dtype, out):
    _check(x)
    if x.dim() not in (2, 3):
        raise ValueError(f"rope rotates [tokens][heads][dim] or [tokens][dim], not {tuple(x.shape)}")
    if style not in STYLES:
        raise ValueError(f"style is one of {', '.join(STYLES)}, not {style!r}")
    tokens, width = x.shape[0], x.shape[-1]
    heads = x.shape[1] if x.dim() == 3 else 1
    if (positions.shape != (tokens,) or positions.device != x.device
            or positions.dtype not in (torch.int64, torch.int32)):
        raise ValueError(f"positions [tokens] int64 or int32 on {x.device}, not {tuple(positions.shape)} "
                         f"{positions.dtype} on {positions.device}")
    groups, swg, grouped = _weight(weight, x if x.dim() == 3 else x[:, None, :])
    rotary_dim = _rotary(freqs, rotary_dim, width, x.device)
    if _block(width) > WIDEST_BLOCK:
        raise ValueError(f"heads of {width} values are wider than rope's {WIDEST_BLOCK}")
    block, rows, span = _config(width, "rope")
    # HB (and so the warps) by the head width alone, never the head count: a block's sums of squares then run in the
    # same order here and in rms_norm_rope_pair, whose queries and keys share one HB (a tensor of fewer heads than HB
    # masks the rest).
    warps = _warps(block, rows, span)
    y = _result(x, x.shape, out_dtype, out)
    if tokens == 0 or heads == 0:
        return y
    positions = positions.contiguous()
    sx = (x.stride(0), x.stride(1) if x.dim() == 3 else 0)
    sy = (y.stride(0), y.stride(1) if y.dim() == 3 else 0)
    if not _aligned([x, y] + ([weight] if weight is not None else []), [sx, sy]):
        # a layout the kernel cannot read aligned: an aligned padded copy, the result copied back (in place too)
        found = _padded(y, copy=False)
        if weight is not None and weight.data_ptr() % 16:
            weight = weight.clone()
        _rope(_padded(x), positions, freqs, rotary_dim, style, scale, weight, eps, offset, norm, y.dtype, found)
        y.copy_(found)
        return y
    n_blocks = _cdiv(heads, rows)
    table = freqs.dim() == 2
    with _on(x):
        _triton.rows_kernel[(tokens * n_blocks,)](
            x, *sx, x, 0, 0, x, 0, 0, weight if weight is not None else x, groups, swg, y, *sy,
            positions, freqs, freqs.stride(0) if table else 0, freqs.shape[0] if table else 1, tokens * heads, heads,
            n_blocks, width, rotary_dim, float(eps), float(offset), float(scale), x, 0, 0,
            NORM=norm, HAS_RES=False, HAS_W=weight is not None, GROUPED=grouped, GATE=0, ROPE=STYLES[style],
            TABLE=table, IN_PLACE=y.data_ptr() == x.data_ptr(), HAS_XW=False, HB=rows, BD=block, num_warps=warps,
            **_dependent(x.device))
    return y


def rope(x: torch.Tensor, positions: torch.Tensor, freqs: torch.Tensor, rotary_dim: Optional[int] = None,
         style: str = "half", scale: float = 1.0, out_dtype: Optional[torch.dtype] = None,
         out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Each token's heads (x [tokens][heads][dim] or [tokens][dim]) rotated at its position (positions [tokens]) on
    their first rotary_dim values, the rest passed through. freqs: [rotary_dim / 2] FP32 inverse frequencies (angle
    fp32(position) * freq in FP32) or a [positions][rotary_dim] FP32 table (cos of every pair, then sin; positions
    outside it clamped to it). style half (pairs j, j + rotary_dim / 2) or interleaved (2j, 2j + 1); scale multiplies
    cos and sin; out may be x (in place)."""
    return _rope(x, positions, freqs, rotary_dim, style, scale, None, 0.0, 0.0, 0, out_dtype, out)


def rms_norm_rope(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, positions: torch.Tensor,
                  freqs: torch.Tensor, offset: float = 0.0, rotary_dim: Optional[int] = None, style: str = "half",
                  scale: float = 1.0, out_dtype: Optional[torch.dtype] = None,
                  out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """rms_norm_heads then rope, in FP32 between them (one rounding, to out_dtype)."""
    return _rope(x, positions, freqs, rotary_dim, style, scale, weight, eps, offset, 1, out_dtype, out)


def _product(gate, up, activation, out_dtype, out, interleaved=False, source=None, quantize=None,
             cap=0.0):
    """y = activation(gate) * up over every last-dimension row; interleaved: both alternate in `source`. quantize:
    rows [tokens][width] also in that form (_quantized), a row one program. cap: gate and up softly capped first."""
    _check(gate if source is None else source)
    if up is not None:
        _check(up, "up", (gate if source is None else source).device)
    width = gate.shape[-1]
    y = _result(source if source is not None else gate, gate.shape, out_dtype, out)
    present = [source] if interleaved else [gate, up]
    layout = _collapse(gate.shape if not interleaved else source.shape, present + [y])
    if layout is None:
        if interleaved:
            source = source.contiguous()
            gate = source[..., 0::2]
        else:
            gate, up = gate.contiguous(), up.contiguous()
        target = y if _collapse(y.shape, [y]) is not None else torch.empty_like(y)
        _product(gate, up, activation, y.dtype, target, interleaved, source, quantize, cap)
        if target is not y:
            y.copy_(target)
            if hasattr(target, "quantized"):
                y.quantized = target.quantized
        return y
    A, B, strides = layout
    n_rows = A * B
    if n_rows == 0 or width == 0:
        return y
    sg = strides[0]
    su = strides[1] if not interleaved else (0, 0)
    sy = strides[-1]
    first = source if interleaved else gate
    quant = _quantized(y, n_rows, width, quantize) if gate.dim() == 2 else None

    def call(k):
        block = _block(width) if quant is not None else k["BLOCK"]   # a quantized row is one program's
        n_blocks = _cdiv(width, block)
        q, scale = quant if quant is not None else (y, y)
        return ((n_rows * n_blocks,),
                (first, *sg, first if interleaved else up, *su, y, *sy, n_rows, B, width, n_blocks, q, q.stride(0),
                 scale, float(cap), _reciprocal(cap) if cap else 0.0),
                dict(ACT=activation, INTERLEAVED=interleaved, BLOCK=block, QUANT=quant is not None, CAP=bool(cap),
                     num_warps=QUANT_WARPS if quant is not None else k["WARPS"], **_dependent(first.device)))
    with _on(first):
        _launch(_triton.act_mul_kernel, "act-mul", n_rows, call, N=width)
    return y if quant is None else _carry(y, quantize, quant)


def _split(x, up, layout, activation, out_dtype, out, quantize=None):
    if up is not None:
        if up.shape != x.shape:
            raise ValueError(f"up of shape {tuple(up.shape)} for gates of shape {tuple(x.shape)}")
        return _product(x, up, activation, out_dtype, out, quantize=quantize)
    if x.shape[-1] % 2:
        raise ValueError(f"gate and up halves of an even width, not {x.shape[-1]}")
    half = x.shape[-1] // 2
    if layout == "halves":
        return _product(x[..., :half], x[..., half:], activation, out_dtype or x.dtype, out, quantize=quantize)
    if layout == "interleaved":
        _check(x)
        return _product(x[..., 0::2], None, activation, out_dtype or x.dtype, out, interleaved=True, source=x,
                        quantize=quantize)
    raise ValueError(f"layout is one of {', '.join(LAYOUTS)}, not {layout!r}")


def silu_mul(x: torch.Tensor, up: Optional[torch.Tensor] = None, layout: str = "halves",
             out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
             quantize: Optional[str] = None) -> torch.Tensor:
    """silu(gate) * up element by element: x the gates and up the values, or x [..., 2n] holding both (layout halves:
    [gate | up]; interleaved: gate at even, up at odd columns), y [..., n]. quantize: as rms_norm's, for rows
    [tokens][n] (y.quantized[form])."""
    return _split(x, up, layout, 0, out_dtype, out, quantize)


def gelu_mul(x: torch.Tensor, up: Optional[torch.Tensor] = None, layout: str = "halves", approximate: str = "none",
             out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
             quantize: Optional[str] = None) -> torch.Tensor:
    """gelu(gate) * up as silu_mul; approximate none (erf) or tanh."""
    if approximate not in APPROXIMATIONS:
        raise ValueError(f"approximate is one of {', '.join(APPROXIMATIONS)}, not {approximate!r}")
    return _split(x, up, layout, APPROXIMATIONS[approximate], out_dtype, out, quantize)


def relu_square(x: torch.Tensor, out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
                quantize: Optional[str] = None, cap: float = 0.0) -> torch.Tensor:
    """relu(x) ** 2 element by element in FP32 (an ungated MLP's activation); with a cap above 0 x is softly capped
    first, cap * tanh(x / cap), with the bits of torch's ops. quantize: as silu_mul's."""
    _check(x)
    return _product(x, x, 5, out_dtype or x.dtype, out, quantize=quantize, cap=cap)


def sigmoid_mul(x: torch.Tensor, gate: torch.Tensor, out_dtype: Optional[torch.dtype] = None,
                out: Optional[torch.Tensor] = None, quantize: Optional[str] = None) -> torch.Tensor:
    """x * sigmoid(gate) element by element (an attention output's gate). quantize: as silu_mul's."""
    if gate.shape != x.shape:
        raise ValueError(f"a gate of shape {tuple(gate.shape)} for x of shape {tuple(x.shape)}")
    _check(x)
    return _product(gate, x, 3, out_dtype or x.dtype, out, quantize=quantize)


@functools.lru_cache(maxsize=64)
def _reciprocal(divisor):
    """The FP32 number torch multiplies a CUDA tensor by to divide it by `divisor`: 1 / fp32(divisor), rounded."""
    return float(torch.tensor(1.0 / float(torch.tensor(float(divisor), dtype=torch.float32)), dtype=torch.float32))


def silu_gates(x: torch.Tensor, rank: int, divisor: float = 1.0, scale: float = 1.0,
               out_dtype: Optional[torch.dtype] = None, quantize: Optional[str] = None):
    """A low-rank mix's activation and gates from its down product's rows, in one launch: x [tokens][n], d = x /
    divisor in FP32 (as torch divides a CUDA tensor by a number: times the FP32 reciprocal); y [tokens][rank] = silu(d[:, :rank]) (out_dtype, x's by default: the up product's activation)
    and w [tokens][n - rank] = scale * sigmoid(d[:, rank:]) in FP32 (None at n = rank: the weights a mix writes its
    output back by). (y, w), each with the bits of torch's x.float() / divisor and then sigmoid_mul (of d's first
    values with themselves; of the rest as the gates of a tensor of `scale`), which take five launches. quantize: as
    silu_mul's (y.quantized[form])."""
    _check(x)
    if x.dim() != 2 or not 0 < rank <= x.shape[1]:
        raise ValueError(f"x is [tokens][n] with n at least rank {rank}, not {tuple(x.shape)}")
    tokens, n = x.shape
    y = _result(x, (tokens, rank), out_dtype, None)
    w = torch.empty(tokens, n - rank, dtype=torch.float32, device=x.device) if n > rank else None
    if tokens == 0:
        return y, w
    if _block(n) > WIDEST_BLOCK:   # a row wider than one program: the separate calls
        d = x.float() / divisor
        y = _product(d[:, :rank], d[:, :rank], 3, y.dtype, y, quantize=quantize)
        if w is not None:
            _product(d[:, rank:], torch.full_like(w, scale), 3, torch.float32, w)
        return y, w
    quant = _quantized(y, tokens, rank, quantize)
    spare = w if w is not None else y

    def call(k):
        q, row_scale = quant if quant is not None else (y, y)
        return ((tokens,),
                (x, x.stride(0), y, y.stride(0), spare, spare.stride(0), n, rank, _reciprocal(divisor), float(scale), q,
                 q.stride(0), row_scale),
                dict(BLOCK=_block(n), HAS_W=w is not None, QUANT=quant is not None, num_warps=QUANT_WARPS,
                     **_dependent(x.device)))
    with _on(x):
        _launch(_triton.silu_gates_kernel, "act-mul", tokens, call, N=n)
    return (y if quant is None else _carry(y, quantize, quant)), w


def _streams(x, what):
    _check(x, what)
    if x.dim() != 3:
        raise ValueError(f"{what} is [tokens][streams][dim], not {tuple(x.shape)}")


def stream_sum(x: torch.Tensor, gate: Optional[torch.Tensor] = None, activation: str = "none", scale: float = 1.0,
               out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
               quantize: Optional[str] = None) -> torch.Tensor:
    """y[t] = scale * the sum over streams s, in stream order, of activation(gate[t][s]) * x[t][s]: x [tokens][streams]
    [dim]; gate x's shape (one gate per value) or [tokens][streams] (one per stream), or None for the plain sum
    (scale 1 / streams: their mean); activation none (the gate itself), silu, gelu, gelu_tanh or sigmoid. y
    [tokens][dim]. A per-token mix of S streams into S streams is S calls, each into its output stream's out= view.
    quantize: as rms_norm's (y.quantized[form], a token one program). x may be stream_add_norm's unwritten rows (rows
    False), made here from the streams it normed."""
    normed = getattr(x, "normed", None)
    x, factors, weight, swg, offset = normed if normed is not None else (x, x, None, 0, 0.0)
    _streams(x, "x")
    tokens, streams, width = x.shape
    if activation not in STREAM_GATES:
        raise ValueError(f"activation is one of {', '.join(STREAM_GATES)}, not {activation!r}")
    if gate is not None:
        if gate.device != x.device or gate.dtype not in FLOATS or tuple(gate.shape) not in ((tokens, streams, width),
                                                                                          (tokens, streams)):
            raise ValueError(f"a gate of shape {tuple(gate.shape)} for streams of shape {tuple(x.shape)}: one per "
                             "value or one per stream")
        per_value = gate.dim() == 3
        if per_value and gate.stride(-1) != 1 and width > 1:
            gate = gate.contiguous()
        sg = (gate.stride(0), gate.stride(1), 1 if per_value else 0)
    else:
        sg = (0, 0, 0)
    y = _result(x, (tokens, width), out_dtype, out)
    if tokens == 0 or streams == 0:
        return y.zero_()
    quant = _quantized(y, tokens, width, quantize)

    def call(k):
        block = _block(width) if quant is not None else k["BLOCK"]   # a quantized row is one program's
        n_blocks = _cdiv(width, block)
        q, row_scale = quant if quant is not None else (y, y)
        return ((tokens * n_blocks,),
                (x, x.stride(0), x.stride(1), gate if gate is not None else x, *sg, y, y.stride(0), streams, width,
                 n_blocks, float(scale), q, q.stride(0), row_scale, factors, weight if weight is not None else x, swg,
                 offset),
                dict(HAS_GATE=gate is not None, ACT=STREAM_GATES[activation], BLOCK=block, QUANT=quant is not None,
                     NORMED=0 if normed is None else 1 if weight is None else 2,
                     num_warps=QUANT_WARPS if quant is not None else k["WARPS"], **_dependent(x.device)))
    with _on(x):
        _launch(_triton.stream_sum_kernel, "stream-sum", tokens, call, S=streams, D=width)
    return y if quant is None else _carry(y, quantize, quant)


def gated_add(x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor] = None, activation: str = "none",
              out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """x + activation(gate) * y in FP32, rounded once to out_dtype (x's by default): x and y [tokens][dim], each in
    its own dtype (a routed block's FP32 rows and a shared expert's BF16 rows), gate [tokens] or [tokens][1] (one a
    row) or None (x + y); activation none (the gate itself), sigmoid (torch's own on CUDA: the CUDA math library's
    exp and an IEEE division) or stream_sum's silu, gelu and gelu_tanh. The product is rounded before the sum, so
    with activation none or sigmoid (GATED_ADD_EXACT) the result has the bits of torch's
    (x.float() + activation(gate.float()) * y.float()).to(out_dtype), four or five launches: a gate's logits are
    given as they are, and their sigmoid costs no launch of its own."""
    _check(x)
    _check(y, "y", x.device)
    if x.dim() != 2 or y.shape != x.shape:
        raise ValueError(f"x and y are [tokens][dim] alike, not {tuple(x.shape)} and {tuple(y.shape)}")
    if activation not in STREAM_GATES:
        raise ValueError(f"activation is one of {', '.join(STREAM_GATES)}, not {activation!r}")
    tokens, width = x.shape
    if gate is not None:
        if gate.device != x.device or gate.dtype not in FLOATS or tuple(gate.shape) not in ((tokens,), (tokens, 1)):
            raise ValueError(f"a gate of shape {tuple(gate.shape)} for rows of shape {tuple(x.shape)}: one a row")
    o = _result(x, x.shape, out_dtype, out)
    if tokens == 0:
        return o
    g = gate if gate is not None else x

    def call(k):
        n_blocks = _cdiv(width, k["BLOCK"])
        return ((tokens * n_blocks,),
                (x, x.stride(0), y, y.stride(0), g, g.stride(0) if gate is not None else 0, o, o.stride(0), width,
                 n_blocks),
                dict(HAS_GATE=gate is not None, ACT=STREAM_GATES[activation], BLOCK=k["BLOCK"], num_warps=k["WARPS"],
                     **_dependent(x.device)))
    with _on(x):
        _launch(_triton.gated_add_kernel, "stream-sum", tokens, call, S=2, D=width)
    return o


def stream_add(streams: torch.Tensor, x: torch.Tensor, weights: Optional[torch.Tensor] = None,
               keep: Optional[torch.Tensor] = None) -> torch.Tensor:
    """streams[t][s] += weights[t][s] * x[t] for every stream s, in place (weights [tokens][streams], or None for 1):
    one row added into every residual stream; streams [tokens][streams][dim] in their own dtype, x [tokens][dim].
    keep [tokens][streams]: streams[t][s] = keep[t][s] * streams[t][s] + weights[t][s] * x[t], in FP32 and rounded
    once (a stream that forgets as it takes the row in). weights and keep may be views expanded over tokens."""
    _streams(streams, "streams")
    _check(x, "x", streams.device)
    tokens, count, width = streams.shape
    if tuple(x.shape) != (tokens, width):
        raise ValueError(f"x of shape {tuple(x.shape)} for streams of shape {tuple(streams.shape)}")
    for name, factors in (("weights", weights), ("keep", keep)):
        if factors is not None and (factors.device != streams.device or tuple(factors.shape) != (tokens, count)):
            raise ValueError(f"{name} of shape {tuple(factors.shape)} on {factors.device}: one per token and stream, on "
                             f"{streams.device}")
    if tokens == 0:
        return streams
    sw = (weights.stride(0), weights.stride(1)) if weights is not None else (0, 0)
    sk = (keep.stride(0), keep.stride(1)) if keep is not None else (0, 0)

    def call(k):
        n_blocks = _cdiv(width, k["BLOCK"])
        return ((tokens * n_blocks,),
                (streams, streams.stride(0), streams.stride(1), x, x.stride(0),
                 weights if weights is not None else x, *sw, keep if keep is not None else x, *sk, count, width,
                 n_blocks),
                dict(HAS_W=weights is not None, HAS_K=keep is not None, BLOCK=k["BLOCK"], num_warps=k["WARPS"], **_dependent(streams.device)))
    with _on(streams):
        _launch(_triton.stream_add_kernel, "stream-add", tokens, call, S=count, D=width)
    return streams


def _heads3(x, what):
    _check(x, what)
    if x.dim() != 3:
        raise ValueError(f"{what} is [tokens][heads][dim], not {tuple(x.shape)}")


def rms_norm_rope_pair(q: torch.Tensor, k: torch.Tensor, q_weight: Optional[torch.Tensor],
                       k_weight: Optional[torch.Tensor], eps: float, positions: torch.Tensor, freqs: torch.Tensor,
                       offset: float = 0.0, rotary_dim: Optional[int] = None, style: str = "half", scale: float = 1.0,
                       out_dtype: Optional[torch.dtype] = None, q_out: Optional[torch.Tensor] = None,
                       k_out: Optional[torch.Tensor] = None):
    """rms_norm_rope of the queries and of the keys of the same tokens in one launch: q [tokens][q heads][dim] with
    q_weight, k [tokens][k heads][dim] with k_weight (each [dim] or one row per head, or None), the same positions,
    frequencies, offset, style and output dtype; (q_out, k_out). Each tensor gets the bits its own rms_norm_rope call
    gives it (the kernel tests check this at the head counts and sizes of the families measured)."""
    return _pair(q, k, q_weight, k_weight, eps, positions, freqs, offset, rotary_dim, style, scale, out_dtype, q_out,
                 k_out, 1)


def rope_pair(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, freqs: torch.Tensor,
              rotary_dim: Optional[int] = None, style: str = "half", scale: float = 1.0,
              out_dtype: Optional[torch.dtype] = None, q_out: Optional[torch.Tensor] = None,
              k_out: Optional[torch.Tensor] = None):
    """rope of the queries and of the keys of the same tokens in one launch (families without query/key norms):
    q [tokens][q heads][dim], k [tokens][k heads][dim]; (q_out, k_out), each the bits its own rope call gives."""
    return _pair(q, k, None, None, 0.0, positions, freqs, 0.0, rotary_dim, style, scale, out_dtype, q_out, k_out, 0)


def _pair(q, k, q_weight, k_weight, eps, positions, freqs, offset, rotary_dim, style, scale, out_dtype, q_out, k_out,
          norm):
    _heads3(q, "q")
    _heads3(k, "k")
    if k.device != q.device or k.dtype != q.dtype or k.shape[0] != q.shape[0] or k.shape[-1] != q.shape[-1]:
        raise ValueError(f"q {tuple(q.shape)} {q.dtype} and k {tuple(k.shape)} {k.dtype}: the same tokens, head size, "
                         "dtype and device")
    if style not in STYLES:
        raise ValueError(f"style is one of {', '.join(STYLES)}, not {style!r}")
    tokens, width = q.shape[0], q.shape[-1]
    if (positions.shape != (tokens,) or positions.device != q.device
            or positions.dtype not in (torch.int64, torch.int32)):
        raise ValueError(f"positions [tokens] int64 or int32 on {q.device}, not {tuple(positions.shape)} "
                         f"{positions.dtype} on {positions.device}")
    if (q_weight is None) != (k_weight is None):
        raise ValueError("q and k both have a weight or neither")
    groups, swg, grouped = _weight(q_weight, q)
    groups2, swg2, grouped2 = _weight(k_weight, k)
    rotary_dim = _rotary(freqs, rotary_dim, width, q.device)
    if _block(width) > WIDEST_BLOCK:
        raise ValueError(f"heads of {width} values are wider than rope's {WIDEST_BLOCK}")
    block, rows, span = _config(width, "rope")
    heads, heads2 = q.shape[1], k.shape[1]
    # HB by the head width alone, as _rope's: each tensor's bits are its separate call's.
    warps = _warps(block, rows, span)
    yq = _result(q, q.shape, out_dtype, q_out)
    yk = _result(k, k.shape, out_dtype, k_out)
    if tokens == 0 or heads == 0 or heads2 == 0:
        return (_rope(q, positions, freqs, rotary_dim, style, scale, q_weight, eps, offset, norm, yq.dtype, yq),
                _rope(k, positions, freqs, rotary_dim, style, scale, k_weight, eps, offset, norm, yk.dtype, yk))
    weights = [w for w in (q_weight, k_weight) if w is not None]
    sq, sk = (q.stride(0), q.stride(1)), (k.stride(0), k.stride(1))
    syq, syk = (yq.stride(0), yq.stride(1)), (yk.stride(0), yk.stride(1))
    if not _aligned([q, k, yq, yk] + weights, [sq, sk, syq, syk]):
        # a layout the kernel cannot read aligned: aligned padded copies, the results copied back (in place too)
        fq, fk = _padded(yq, copy=False), _padded(yk, copy=False)
        if q_weight is not None and q_weight.data_ptr() % 16:
            q_weight = q_weight.clone()
        if k_weight is not None and k_weight.data_ptr() % 16:
            k_weight = k_weight.clone()
        _pair(_padded(q), _padded(k), q_weight, k_weight, eps, positions, freqs, offset, rotary_dim, style, scale,
              yq.dtype, fq, fk, norm)
        yq.copy_(fq)
        yk.copy_(fk)
        return yq, yk
    positions = positions.contiguous()
    n_blocks, n_blocks2 = _cdiv(heads, rows), _cdiv(heads2, rows)
    table = freqs.dim() == 2
    with _on(q):
        _triton.pair_kernel[(tokens * (n_blocks + n_blocks2),)](
            q, *sq, q_weight if q_weight is not None else q, groups, swg, yq, *syq, heads, n_blocks,
            k, *sk, k_weight if k_weight is not None else k, groups2, swg2, yk, *syk, heads2, n_blocks2, tokens,
            positions, freqs, freqs.stride(0) if table else 0, freqs.shape[0] if table else 1, width, rotary_dim,
            float(eps), float(offset), float(scale),
            NORM=norm, HAS_W=q_weight is not None, GROUPED=grouped, GROUPED2=grouped2, ROPE=STYLES[style], TABLE=table,
            IN_PLACE=yq.data_ptr() == q.data_ptr(), IN_PLACE2=yk.data_ptr() == k.data_ptr(), HB=rows, BD=block,
            num_warps=warps, **_dependent(q.device))
    return yq, yk


def softplus_decay(x: torch.Tensor, bias: torch.Tensor, rate: torch.Tensor, gate: Optional[torch.Tensor] = None,
                   out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
                   gate_out: Optional[torch.Tensor] = None):
    """decay = -rate * softplus(x + bias) per row of x [tokens][n] (bias and rate [n]; softplus(v) is v past 20,
    log1p(exp(v)) below, as torch's), the discretized log-decay of a state-space or gated linear-attention layer (rate
    exp(A_log)); with gate (x's shape), also sigmoid(gate): (decay, sigmoid(gate)). One launch, FP32 inside, out_dtype
    out (FP32 by default; gate_out takes the gate's). Results below FP32's normal range flush to zero."""
    _check(x)
    if x.dim() != 2:
        raise ValueError(f"x is [tokens][n], not {tuple(x.shape)}")
    tokens, n = x.shape
    for t, what in ((bias, "bias"), (rate, "rate")):
        _check(t, what, x.device)
        if tuple(t.shape) != (n,):
            raise ValueError(f"{what} is [n] for x of shape {tuple(x.shape)}, not {tuple(t.shape)}")
    if gate is not None:
        _check(gate, "gate", x.device)
        if gate.shape != x.shape:
            raise ValueError(f"a gate of shape {tuple(gate.shape)} for x of shape {tuple(x.shape)}")
    out_dtype = out_dtype or torch.float32
    y = _result(x, x.shape, out_dtype, out)
    beta = _result(x, x.shape, out_dtype, gate_out) if gate is not None else None
    if tokens and n:
        g = gate if gate is not None else x
        b = beta if beta is not None else y

        def call(k):
            n_blocks = _cdiv(n, k["BLOCK"])
            return ((tokens * n_blocks,),
                    (x, x.stride(0), bias, rate, g, g.stride(0), y, y.stride(0), b, b.stride(0), n, n_blocks),
                    dict(HAS_GATE=gate is not None, BLOCK=k["BLOCK"], num_warps=k["WARPS"], **_dependent(x.device)))
        with _on(x):
            _launch(_triton.softplus_decay_kernel, "softplus-decay", tokens, call, N=n)
    return y if gate is None else (y, beta)


def _routes(routes, device):
    """The checked parts of an experts plugin's routes (y, ids, route weights, slots, experts, rows, gate, activation,
    dtype): (tokens, width, the launch's route arguments, its route constexprs)."""
    y, ids, rw, slots, experts, rows, gate, activation, dtype = routes
    if ids.dim() != 2 or not y.is_cuda or y.device != device or y.dtype != torch.float32 or not y.is_contiguous():
        raise ValueError("routes: y is the routes' FP32 rows [tokens * top][dim], contiguous, on the call's device, "
                         "ids [tokens][top]")
    tokens, top = ids.shape
    width = y.shape[-1]
    if y.dim() != 2 or y.shape[0] != tokens * top:
        raise ValueError(f"routes: y of shape {tuple(y.shape)} for ids of shape {tuple(ids.shape)}")
    if ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous() or ids.device != device:
        raise ValueError("routes: ids are int32 or int64, contiguous, on the call's device")
    if rw.dtype != torch.float32 or tuple(rw.shape) != (tokens, top) or not rw.is_contiguous() or rw.device != device:
        raise ValueError("routes: the route weights are FP32 [tokens][top], contiguous")
    if slots is not None and (slots.dtype != torch.int32 or slots.dim() != 1 or not slots.is_contiguous()
                              or slots.device != device):
        raise ValueError("routes: slots are int32 [experts], contiguous")
    if dtype not in ROUTED_DTYPES:
        raise ValueError(f"routes: the combine stores its rows in BF16, FP16 or FP32, not {dtype}")
    if rows is not None:
        _check(rows, "routes' rows", device)
        if tuple(rows.shape) != (tokens, width):
            raise ValueError(f"routes' rows of shape {tuple(rows.shape)} for {tokens} tokens of {width}")
        if activation not in GATED_ADD_EXACT:
            raise ValueError(f"routes: a gated add of activation {', '.join(GATED_ADD_EXACT)}, not {activation!r}")
        if gate is not None and (gate.device != device or gate.dtype not in FLOATS
                                 or tuple(gate.shape) not in ((tokens,), (tokens, 1))):
            raise ValueError(f"routes: a gate of shape {tuple(gate.shape)}: one a token")
    elif gate is not None:
        raise ValueError("routes: a gate without rows")
    args = (y, ids, rw, slots if slots is not None else ids, int(min(experts, 2 ** 31 - 1)),
            rows if rows is not None else y, rows.stride(0) if rows is not None else 0,
            gate if gate is not None else y, gate.stride(0) if gate is not None else 0)
    flags = dict(TOP=top, HAS_SLOTS=slots is not None, HAS_ROWS=rows is not None, HAS_GATE=gate is not None,
                 ACT=STREAM_GATES[activation] if rows is not None else 4, XD=ROUTED_DTYPES[dtype])
    return tokens, width, args, flags


def routed_add(routes, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """An experts plugin's routes (y, ids, route weights, slots, experts, rows, gate, activation, dtype) combined: each
    token's routes in order, sum = fmaf(weight, y[t * top + j], sum) over the routes whose id lies in 0 .. experts - 1
    (and slots[id] >= 0 with slots), then with rows the kernel core's gated add (sum + activation(gate[t]) * rows[t],
    the product rounded first; activation none or sigmoid), [tokens][dim] in dtype: the bits of grouped-experts'
    combine (combine_add with rows). One launch."""
    device = routes[0].device
    tokens, width, args, flags = _routes(routes, device)
    o = _result(routes[0], (tokens, width), routes[8], out)
    if tokens == 0:
        return o
    block, rows, span = _config(width)
    with _on(routes[0]):
        _triton.routed_rows_kernel[(_cdiv(tokens, rows),)](
            *args, o, 0, 0, o, 1, 0, o, o.stride(0), 0, tokens, 1, width, 0.0, 0.0, o, 0, 0, **flags,
            NORM=0, HAS_RES=False, HAS_W=False, GROUPED=False, HAS_XW=False, HB=rows, BD=block,
            num_warps=_warps(block, rows, span), **_dependent(device))
    return o


def routed_stream_add_norm(streams: torch.Tensor, routes, weights: Optional[torch.Tensor],
                           weight: Optional[torch.Tensor], eps: float, offset: float = 0.0,
                           out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
                           quantize: Optional[str] = None):
    """stream_add_norm(streams, routed_add(routes), weights, weight, eps, offset, ...) in one launch where it runs in
    one (rows of at most WIDEST_BLOCK values, aligned, nothing quantized): each token's row made from its routes in the
    program that adds it into the token's streams and norms them, every value with the bits of the two calls; else
    the two calls. (y, streams) as stream_add_norm's."""
    _streams(streams, "streams")
    tokens, width, args, flags = _routes(routes, streams.device)
    count = streams.shape[1]
    if tuple(streams.shape) != (tokens, count, width):
        raise ValueError(f"routes of {tokens} tokens of {width} for streams of shape {tuple(streams.shape)}")
    if weights is not None and (weights.device != streams.device or tuple(weights.shape) != (tokens, count)):
        raise ValueError(f"weights of shape {tuple(weights.shape)}: one per token and stream, on {streams.device}")
    groups, swg, grouped = _weight(weight, streams)
    sh, sw = (streams.stride(0), streams.stride(1)), (weights.stride(0), weights.stride(1)) if weights is not None \
        else (0, 0)
    fits = quantize is None and tokens and count and _block(width) <= WIDEST_BLOCK
    if fits:
        y = _result(streams, streams.shape, out_dtype, out)
        fits = _aligned([streams, y, routes[0]] + [t for t in (weight, routes[5]) if t is not None],
                        [sh, (y.stride(0), y.stride(1))] + ([(routes[5].stride(0), 0)] if routes[5] is not None else []))
    if not fits:
        return stream_add_norm(streams, routed_add(routes), weights, weight, eps, offset, out_dtype, out, quantize)
    block, rows, span = _config(width)
    with _on(streams):
        _triton.routed_rows_kernel[(_cdiv(tokens * count, rows),)](
            *args, streams, *sh, weight if weight is not None else streams, groups, swg, y, y.stride(0), y.stride(1),
            tokens * count, count, width, float(eps), float(offset), weights if weights is not None else streams, *sw,
            **flags, NORM=1, HAS_RES=True, HAS_W=weight is not None, GROUPED=grouped, HAS_XW=weights is not None,
            HB=rows, BD=block, num_warps=_warps(block, rows, span), **_dependent(streams.device))
    return y, streams


def _codes_alone(streams, x, weights, weight, swg, eps, offset, quantize):
    """stream_add_norm's rows left unwritten (rows False): NaN rows without memory that carry their form (_carry) and
    what stream_sum makes them from (y.normed: the streams, their factors, the weight, its row stride and offset), or
    None where the launch would not quantize the rows or its programs hold other rows than one token's."""
    tokens, count, width = streams.shape
    if quantize not in QUANTIZE or streams.dtype != torch.bfloat16 or tokens * count == 0 or count * width % 16 \
            or _block(count * width) > WIDEST_BLOCK or not _one_launch(width, count, tokens):
        return None
    block, rows, span = _config(width)
    if count % rows or not _aligned([streams, x] + ([weight] if weight is not None else []),
                                    [(streams.stride(0), streams.stride(1)), (x.stride(0), 0)]):
        return None
    codes = torch.empty(tokens, count * width, dtype=torch.uint8 if quantize == "fp8_codes" else torch.bfloat16,
                        device=x.device)
    scale, factors = (torch.empty(n, dtype=torch.float32, device=x.device) for n in (tokens, tokens * count))
    with _on(streams):
        _triton.token_codes_kernel[(tokens,)](
            x, x.stride(0), streams, streams.stride(0), streams.stride(1), weight if weight is not None else x, swg,
            width, float(eps), float(offset), weights if weights is not None else x,
            *((weights.stride(0), weights.stride(1)) if weights is not None else (0, 0)), codes, codes.stride(0), scale,
            factors, HAS_W=weight is not None, HAS_XW=weights is not None, G=count, HB=rows, BD=block,
            num_warps=_warps(block, rows, span), **_dependent(x.device))
    y = torch.full((1, 1, 1), float("nan"), dtype=streams.dtype, device=x.device).expand(tokens, count, width)
    y.normed = (streams, factors, weight, swg, float(offset))
    return _carry(y, quantize, (codes, scale))


def stream_add_norm(streams: torch.Tensor, x: torch.Tensor, weights: Optional[torch.Tensor],
                    weight: Optional[torch.Tensor], eps: float, offset: float = 0.0,
                    out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
                    quantize: Optional[str] = None, rows: bool = True):
    """stream_add, then rms_norm of every stream, in one launch: streams[t][s] += weights[t][s] * x[t] in place (in
    the streams' dtype; weights [tokens][streams] or None for 1), then y = the rows of the streams as stored, over
    their root mean square, times offset + weight ([dim], or [streams][dim]: a weight per stream); (y, streams), y in
    out_dtype (the streams' by default). quantize: as rms_norm's (each token's streams one quantized row). rows False:
    the caller reads y only as the form it carries and through stream_sum, while the streams keep their values; where
    the launch quantizes the rows it then leaves y unwritten (every value of y reads NaN, no memory held) and stream_sum
    makes the values again from the streams, with the same bits: a prompt chunk moves a third less memory."""
    _streams(streams, "streams")
    _check(x, "x", streams.device)
    tokens, count, width = streams.shape
    lean = not rows and out is None and out_dtype in (None, streams.dtype)
    if tuple(x.shape) != (tokens, width):
        raise ValueError(f"x of shape {tuple(x.shape)} for streams of shape {tuple(streams.shape)}")
    if weights is not None and (weights.device != streams.device or tuple(weights.shape) != (tokens, count)):
        raise ValueError(f"weights of shape {tuple(weights.shape)}: one per token and stream, on {streams.device}")
    groups, swg, grouped = _weight(weight, streams)
    if lean:
        y = _codes_alone(streams, x, weights, weight, swg, eps, offset, quantize)
        if y is not None:
            return y, streams
    y = _result(streams, streams.shape, out_dtype, out)
    if tokens == 0 or count == 0:
        return y, streams
    if _block(width) > WIDEST_BLOCK:
        stream_add(streams, x, weights)
        return rms_norm(streams, weight, eps, offset, out_dtype=y.dtype, out=y, quantize=quantize), streams
    block, rows, span = _config(width)
    sh, sx, sy = (streams.stride(0), streams.stride(1)), (x.stride(0), 0), (y.stride(0), y.stride(1))
    present = [streams, x, y] + ([weight] if weight is not None else [])
    if not _aligned(present, [sh, sx, sy]):
        kept, found = _padded(streams), _padded(y, copy=False)
        if weight is not None and weight.data_ptr() % 16:
            weight = weight.clone()
        stream_add_norm(kept, _padded(x), weights, weight, eps, offset, y.dtype, found, quantize)
        streams.copy_(kept)
        y.copy_(found)
        if hasattr(found, "quantized"):
            y.quantized = found.quantized
        return y, streams
    xw = weights if weights is not None else x
    sw = (weights.stride(0), weights.stride(1)) if weights is not None else (0, 0)
    quant = _quantized(y, tokens, count * width, quantize) if _one_launch(width, count, tokens) else None
    with _on(streams):
        if quant is not None:
            _triton.token_rows_kernel[(tokens,)](
                x, *sx, streams, *sh, x, 0, 0, weight if weight is not None else x, groups, swg, y, *sy, count, count,
                width, float(eps), float(offset), xw, *sw, quant[0], quant[0].stride(0), quant[1],
                NORM=1, HAS_RES=True, HAS_W=weight is not None, GROUPED=grouped, GATE=0,
                HAS_XW=weights is not None, HB=rows, BD=block, QB=_block(count * width),
                num_warps=_warps(block, rows, span), **_dependent(streams.device))
            return _carry(y, quantize, quant), streams
        _triton.rows_kernel[(_cdiv(tokens * count, rows),)](
            x, *sx, streams, *sh, x, 0, 0, weight if weight is not None else x, groups, swg, y, *sy, x, x, 0, 1,
            tokens * count, count, 1, width, 0, float(eps), float(offset), 1.0, xw, *sw,
            NORM=1, HAS_RES=True, HAS_W=weight is not None, GROUPED=grouped, GATE=0, ROPE=0, TABLE=False,
            IN_PLACE=False, HAS_XW=weights is not None, HB=rows, BD=block, num_warps=_warps(block, rows, span),
            **_dependent(streams.device))
    return y, streams
