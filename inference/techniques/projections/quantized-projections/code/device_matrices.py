"""Stored matrices on a device and their projection through cuBLASLt (torch's scaled matmul): the projections slot's
device form (crit_plugins.device).

Formats, by the tensors a checkpoint stores (roles, not names):

    bf16         weight [out][in] in BF16/FP16/FP32; y = x W^T in BF16
    fp8:channel  weight [out][in] E4M3, scale [out] (W = weight * scale per output row)
    fp8:tensor   weight [out][in] E4M3, scale [] (one for the matrix)
    mxfp8        weight [out][in] E4M3, scale [out][in / 32] E8M0 bytes (W = weight * 2^(scale - 127), MXFP8 as
                 modelopt stores it)
    fp8:block    weight [out][in] E4M3, scale FP32 [ceil(out / b0)][in / b1], block (b0, b1) (W = weight * the scale of
                 its b0 x b1 block: an FP8 block checkpoint's 128 x 128), stored as is on fp8-block-rows (_fp8_block)
    nvfp4        weight [out][in / 2] packed E2M1 (code 2i in the low nibble of byte i), scale [out][in / 16] E4M3
                 block scales, global_scale [] or [out] (W = e2m1 * scale / global_scale, nvfp4.py's divisor
                 convention; one per output row for matrices stacked by rows) and input_scale [] (the activations'
                 global scale, the same convention; W4A4 only)

Decode rows (calls of up to GEMV_ROWS rows: decode steps, verify windows) keep each row's bits whatever rows share
the call. With `decode` prompt (the default) they take the prompt rows' activations, so a token decoded and the same
token in a prompt (a replay, a prompt cache) differ only in the order of their FP32 sums: FP8 matrices quantize each
activation row to E4M3 (fp8_rows) and W4A4 NVFP4 ones to NVFP4 (nvfp4_rows), and crit's kernels multiply those
quantized values (exact in BF16) by the stored weights, the activation scales applied after; without the kernel,
cuBLASLt multiplies one row a call (it picks its kernel, and so a row's sums, by the row count). With `decode` bf16
they multiply the 16-bit activations themselves (weight only: W8A16, W4A16), closer to the unquantized model and further
from the prompt rows. MXFP8 and weight-only NVFP4 prompt rows take 16-bit activations, so their decode rows do too.

Prompt rows of FP8 matrices take each activation row in E4M3 with its own scale (its absolute maximum over 448), so a
row's codes never depend on the other rows, multiply with FP32 accumulation and scale each output by its row's and its
column's scales. MXFP8 prompt rows multiply 16-bit activations by the matrix's exact values decoded to BF16 (an E4M3
value times a power of two). NVFP4 matrices multiply prompt rows in one of two ways, as `activations` asks when they
load:

- nvfp4 (W4A4, as such checkpoints declare their activations): each block of 16 values of a row scaled to E2M1 by an
  E4M3 block scale under the input_scale, multiplied with the weight's codes by the block-scaled cuBLASLt kernel
  (scales in its 128 x 4 tiled layout, to_blocked) with FP32 accumulation, then divided by both global scales.
- bf16 (W4A16, weight only: the activations stay 16-bit, for preserve-mode quality): the matrix decoded to BF16 in a
  shared workspace and torch's GEMM, FP32 accumulation; with `gemm` fixed_tiles, a GEMM with fixed tiles instead of
  torch's, whose rows do not depend on the rows beside them (prompts of several sequences in one GEMM match GEMMs of
  their own).

With `gemm` pinned, every format's prompt GEMMs (W4A4, W8A8, BF16, and the decoded chunks of weight-only matrices) run
cuBLASLt with one split-K-free algorithm per GEMM shape and format, pinned at load and run for every row count
(pinned-gemm, _pin): a prompt row's bits are the same at every prompt length, in any chunk and in a padded
bucket, which torch's choice of algorithm by the row count does not keep.

The FP8 and NVFP4 x NVFP4 products are torch's scaled matmul (cuBLASLt) or pinned-gemm's pinned cuBLASLt calls, the
activation quantizers torch operations or mma-rows', and the W4A16 GEMV, decoders and fixed-tile GEMM crit's kernels
(built on this machine's GPU, with the engine's tuning or their default knobs) with torch fallbacks (device_nvfp4.py).

Draft-only re-encoding (encode): a matrix only a drafter reads (an MTP layer, a draft head) may be re-encoded at load
from its stored bf16 or fp8 values to nvfp4 (E4M3 scale per 16 values, one FP32 global scale, nvfp4.py's rule) or fp8
(E4M3 codes, one FP32 scale per row), which cuts the bytes a draft step reads; the encoders are torch operations in
FP64 and give nvfp4.py's codes and scales exactly (reencode). The stored target weights still verify every draft.

The constant tables the activation quantizer reads live on the device once (no host copy per call), so a step that
multiplies through this module can be captured in a CUDA graph.
"""
import json
import math


# The folder of the plugin whose plugin.json declares the crit kernels device_nvfp4 loads (decode-gemv, fixed-tile-gemm,
# mma-rows, pinned-gemm): quantized-projections' plugin.py sets it.
KERNEL_FOLDER = None

FORMATS = ("bf16", "fp8:channel", "fp8:tensor", "mxfp8", "nvfp4", "fp8:block", "awq", "gptq")
# fp8:block matrices' activations: E4M3 per this many inputs at amax / 448 (fp8-block-rows' declared quantizer), the
# FP8 block checkpoints' own activation granularity (their 128-wide weight blocks)
FP8_BLOCK_GROUP = 128
FP8_BLOCK_LAYOUTS = ("plain", "visit")   # an fp8:block matrix's codes as stored, or in the visit order (_fp8_block)
# INT4 with a zero point a group, as AWQ and GPTQ checkpoints store it (loaded into crit's rows, format int4_zp):
#     awq   qweight int32 [in][out / 8] (AWQ's nibble order 0, 2, 4, 6, 1, 3, 5, 7), qzeros int32 [in / group][out / 8]
#           (the same order), scales FP16 [in / group][out]
#     gptq  qweight int32 [in / 8][out] (eight inputs a word in sequence), qzeros int32 [in / group][out / 8] (zero =
#           stored + zero_offset: 1 for checkpoints that store zero - 1, GPTQ's original format, the default; a
#           tensor or int zero_offset 0 for those that store the zero), scales FP16 [in / group][out], g_idx [in]
#           optional (act order: the inputs sorted by group, x permuted to match on every call)
# A value is (code - zero) * scale; decode rows and prompt rows multiply 16-bit activations (W4A16).
INT4_FORMATS = ("awq", "gptq")
DECODES = ("prompt", "bf16")   # decode rows' activations: the prompt rows' (quantized like them), or 16-bit
GEMV_ROWS = 16    # the most rows a decode call takes; each row's bits are those of the row alone
TRITON_ROWS = 8   # the Triton NVFP4 GEMV's most rows
E4M3_MAX, E2M1_MAX = 448.0, 6.0
# E2M1 magnitudes of codes 0..7, the boundaries between them and those whose tie rounds up (to the even code).
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
TIES_UP = (0.75, 1.75, 3.5)


ACTIVATIONS = ("nvfp4", "bf16")
FP8_ACTIVATIONS = ("fp8", "bf16")   # FP8 matrices' prompt rows: W8A8, or W8A16 (the E4M3 weights exact in BF16)


class Matrix:
    out_rows = None   # a matrix padded with zero rows at load (row_padding): its own rows, which matmul returns

    def __init__(self, format, rows, columns, tensors, activations=None):
        self.format, self.rows, self.columns, self.tensors = format, rows, columns, tensors
        self.activations = activations


_CONSTANTS = {}


def device_key(device):
    """One name per device (cuda and cuda:0 alike), so a table made at load is the one a captured call finds."""
    import torch
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return str(device)


def process_kept(device, name, tensor):
    """`tensor`, kept by the process on `device` for every engine's matrices (a table, the shared buffers): named on
    the device's memory (crit_plugins.memory's process), so a closed engine's close is measured without it
    (crit_plugins.lifetime). `tensor` may be a callable that makes it. Returns the one the process keeps (another
    copy of this code, an earlier engine's package's, may have kept it already: crit_plugins.memory's process)."""
    from crit_plugins.memory import of
    return of(device).process("quantized-projections", name, tensor)


def constants(device):
    """The quantizer's tables on `device`, made once (at load): E2M1 bounds, the ties that round up, the decode table.
    The process keeps them for every engine (process_kept)."""
    import torch
    key = device_key(device)
    if key not in _CONSTANTS:
        _CONSTANTS[key] = {"bounds": torch.tensor(BOUNDS, dtype=torch.float32, device=device),
                           "ties": torch.tensor(TIES_UP, dtype=torch.float32, device=device),
                           "table": torch.tensor([*E2M1, *(-v for v in E2M1)], dtype=torch.float32, device=device)}
        _CONSTANTS[key] = {name: process_kept(device, f"constants.{name}", table)
                           for name, table in _CONSTANTS[key].items()}
    return _CONSTANTS[key]


def _scalar(tensor, what):
    values = tensor.float().reshape(-1)
    if values.numel() != 1:
        raise ValueError(f"an nvfp4 matrix has one {what}, not {values.numel()}")
    return float(values[0])


PROMPTS = ("bf16", "fp16_acc", "fp8")
GEMMS = ("provider", "fixed_tiles", "pinned", "pinned_cublaslt", "tile", "native", "auto")
# prompt_gemm auto: crit's prompt GEMMs for every prompt arithmetic (crit runs its own kernels; the providers are
# yardsticks, prompt_gemm provider or pinned_cublaslt), by the matrix's prompt arithmetic (_auto_kind). Measured on an
# RTX 5090 against the provider each replaces, crit / provider speed: MXFP8 W8A8 3.9-33x the W8A16 path; W8A8 FP8 rows
# on fp8-block-rows' per-channel GEMM (BF16 epilogue) 1.04-1.50x cuBLASLt's rowwise FP8 GEMM tuned, 0.96-1.34x untuned
# (a dense 27B model's stacked shapes, 128-8,192 tokens); W4A4 on int-block-experts' gemm-native (round 2, tiled scales,
# column scales, BF16 out; its sweep on that model, tuned / untuned) 34816 x 5120 0.93-0.96 / 0.90-0.96 and 5120 x 17408
# 1.14 / 1.04 at 128 tokens, 0.89-0.93 / 0.87-0.92 at 512-8,192 against cuBLASLt's block-scaled NVFP4 GEMM; 16-bit
# operands (BF16 matrices, decoded weight-only chunks) on fixed-tile-gemm's split-K GEMM 1.0-1.14x cuBLAS at 16-128
# rows but one shape, 0.84-1.00x past 256 (untuned). auto is native for every kind; a kind set False here would take
# the provider.
NATIVE_AUTO = {"mx": True, "fp8_rows": True, "nvfp4": True, "bf16": True, "fp8_decoded": True}
# prompt_gemm pinned: crit's prompt GEMMs in one configuration per matrix shape, so a prompt row's bits are the same
# at every prompt length: the native GEMMs built with their default knobs (one configuration for every token count,
# a 128 x 128 tile, whatever the engine's tuning picks by count) and launched as for PIN_ROWS tokens whatever the
# call's count (the count on the device; longer calls in pieces of PIN_ROWS), so any choice by the token bound (a
# split) is that of PIN_ROWS for every call; 16-bit operands on fixed-tile-gemm (fixed tiles by design).
PIN_ROWS = 8192
MX_ACTIVATIONS = ("bf16", "mxfp8")   # MXFP8 matrices' activations: 16-bit (W8A16) or MXFP8's own (W8A8, group 32)
MX_GROUP = 32
GEMVS = ("auto", "mma", "fp4", "native", "triton", "crossover")
TILE_ROWS = 64       # mma-rows' rows a call: longer tile calls go 64 rows at a time
PROMPT_TILES = ("auto", 0, 64, 128, 192, 256)   # tile_rows: the most prompt rows a call sends through the tile
# tile_rows "auto": by a matrix's prompt arithmetic, the prompt rows the tile takes before its prompt path is the
# faster (measured on an RTX 5090 at 16 to 256 rows over 23 matrices of three models, 640 to 248320 rows: the tile
# reads the weights once, but its MMAs and decodes grow with the rows): weight-only prompts, whose prompt path decodes
# the matrix for a GEMM, up to 64 (the tile won there on every matrix, and at 96 on all but one); W4A4, W8A8 and BF16,
# whose prompt paths are cuBLASLt GEMMs on the stored or quantized values, none past the decode rows.
AUTO_TILES = {"weight_only": 64, "w4a4": 0, "w8a8": 0, "bf16": 0}

# Buffers every matrix on a device shares, declared by the plugin's memory(): the decoded rows of a prompt GEMM (a
# chunk of matrix rows at a time), mma-rows' quantized activations, its partial sums and its row tiles' counters.
# Calls run in stream order (a projection at a time), as a model's forward makes them. Each buffer is made at its
# first use, which is a matrix's load (it runs every path it takes once): a device whose matrices never decode a
# chunk of rows or pin a GEMM holds neither's workspace.
WORKSPACE_BYTES = 64 << 20
SCRATCH_BYTES = (TILE_ROWS * 32768 * 2 + 15) // 16 * 16 + TILE_ROWS * 4   # tile activations of up to 32768 columns
PARTIAL_BYTES = 64 << 20   # a 64-row tile call's partial sums for the splits plan() gives up to N of ~65536
COUNTERS = 1 << 14
GEMM_BYTES = 32 << 20      # the pinned prompt GEMMs' cuBLASLt workspace
BUFFER_BYTES = WORKSPACE_BYTES + SCRATCH_BYTES + PARTIAL_BYTES + 4 * COUNTERS + GEMM_BYTES
LANE_BYTES = 4 * COUNTERS  # a branch lane's own buffers (crit_plugins.branches): its decode calls' tile counters


def load(tensors, format, device=None, activations="nvfp4", prompt="bf16", gemm="provider", gemv="auto",
         decode="prompt", decode_rows=GEMV_ROWS, tile_rows="auto", fp8_activations="fp8", mx_activations="bf16",
         fp8_block_layout="plain"):
    """A Matrix on `device` (the weight's own unless given) from a checkpoint's tensors by role. Its decode rows (calls
    of up to its decode_rows: `decode_rows`, 8 to GEMV_ROWS, or fewer where its GEMV takes fewer) take `decode` (DECODES: prompt, the prompt rows' activations; bf16, 16-bit ones) through `gemv`
    (GEMVS: auto, by the matrix's arithmetic: FP8 16-bit decode rows on decode-gemv's dot GEMV, W4A4 ones on
    mma-rows' block-scaled FP4 MMA, where those are here, every other matrix as mma; mma, mma-rows'
    tensor-core tile where that kernel is here and takes the matrix (K a multiple of 32), else as native; native,
    decode-gemv's CUDA GEMVs where that kernel is here, its Triton GEMV for
    weight-only NVFP4 widths that are no multiple of 32; triton, the Triton NVFP4 GEMV; where no kernel is here,
    cuBLASLt one row a call for quantized activations and the torch fallbacks for 16-bit ones); matrix.path names it.
    On the tile, prompt calls of up to `tile_rows` rows (PROMPT_TILES) go through it too, 64 rows a call, where the
    prompt arithmetic is the tile's (all but weight-only NVFP4 prompts in fp16_acc or fp8, and fixed-tile or pinned
    prompt GEMMs, which keep every prompt row's bits their own way); a row then gets the same bits in any call of up
    to matrix.invariant_rows rows. An nvfp4 matrix's prompt rows multiply `activations`
    (ACTIVATIONS: nvfp4 for W4A4, bf16 for weight only), a weight-only one's in the `prompt` arithmetic (PROMPTS: the
    matrix decoded to BF16 with FP32 accumulation, to FP16 with FP16 accumulation, or to FP8 rows against FP8
    activation rows); bf16, mxfp8 and weight-only bf16-prompt nvfp4 ones through `gemm` (GEMMS: torch's, or the
    fixed-tile GEMM); with `gemm` pinned, every format's prompt GEMMs through pinned cuBLASLt algorithms (_pin;
    weight-only NVFP4 prompts in bf16 only); with `gemm` tile (gemv mma; weight-only NVFP4 prompts in bf16 only),
    every prompt row through mma-rows' prompt tile with the decode rows' activations and plan, so each output has the
    bits that row has as a decode row (matrix.gemm stays tile where the tile takes the matrix and the kernel has the
    prompt tile, else provider: _finish); with `gemm` native, the quantized prompt GEMMs on crit's GEMMs accumulated
    in the tensor cores (_native_plan: W8A8 FP8 and MXFP8 on fp8-block-rows' gemm-native, W4A4 NVFP4 on
    int-block-experts'; not the declared order and not row invariant: a prompt row's bits may change with the prompt's
    length), the others as provider. An mxfp8 matrix multiplies `mx_activations` (MX_ACTIVATIONS: bf16, or MXFP8's
    own activations, each 32 inputs in E4M3 under a power of two: its prompt rows, and its decode rows with decode
    prompt). awq and gptq matrices (INT4_FORMATS) load into crit's INT4 rows (format int4_zp, _int4) and multiply
    16-bit activations: decode rows on the tile or decode-gemv's INT4 GEMV as `gemv` says, prompt rows on mma-rows'
    prompt tile (each prompt row the bits it has on the decode tile)."""
    import torch
    from . import device_nvfp4
    if format not in FORMATS:
        raise ValueError(f"a matrix is {', '.join(FORMATS)}, not {format!r}")
    if activations not in ACTIVATIONS:
        raise ValueError(f"nvfp4 activations are {', '.join(ACTIVATIONS)}, not {activations!r}")
    if prompt not in PROMPTS:
        raise ValueError(f"weight-only prompt GEMMs run {', '.join(PROMPTS)}, not {prompt!r}")
    if gemm not in GEMMS or (gemm == "fixed_tiles" and prompt != "bf16" and format not in ("bf16", "mxfp8") and
                             not (format.startswith("fp8") and fp8_activations == "bf16")):
        raise ValueError(f"weight-only prompt GEMMs go through {', '.join(GEMMS)} (fixed_tiles with bf16 prompts), "
                         f"not {gemm!r} with {prompt!r}")
    if gemm in ("pinned", "pinned_cublaslt", "tile") and format == "nvfp4" and activations == "bf16" and \
            prompt != "bf16":
        raise ValueError(f"{gemm} prompt GEMMs multiply weight-only NVFP4 prompts in bf16, not {prompt!r}")
    if gemm == "tile" and gemv not in ("mma", "fp4"):
        raise ValueError(f"tile prompt GEMMs give prompt rows the decode tile's bits: decode rows on gemv mma or fp4, "
                         f"not {gemv!r}")
    if decode not in DECODES:
        raise ValueError(f"decode rows take {', '.join(DECODES)} activations, not {decode!r}")
    if gemm == "auto":   # crit's prompt GEMM or the provider's, by what the sweep measured (_auto_gemm)
        stored = tensors["qweight" if format in INT4_FORMATS else "weight"]
        gemm = _auto_gemm(_auto_kind(format, activations, prompt, fp8_activations, mx_activations),
                          *_stored_shape(tensors, format), torch.device(device) if device is not None else stored.device)
    if not 8 <= decode_rows <= GEMV_ROWS:
        raise ValueError(f"a decode call takes 8 to {GEMV_ROWS} rows, not {decode_rows}")
    if gemv not in GEMVS:
        raise ValueError(f"decode rows go through {', '.join(GEMVS)}, not {gemv!r}")
    if tile_rows not in PROMPT_TILES:
        raise ValueError(f"tile_rows is one of {PROMPT_TILES}, not {tile_rows}")
    if fp8_activations not in FP8_ACTIVATIONS:
        raise ValueError(f"fp8 activations are {', '.join(FP8_ACTIVATIONS)}, not {fp8_activations!r}")
    if mx_activations not in MX_ACTIVATIONS:
        raise ValueError(f"mxfp8 activations are {', '.join(MX_ACTIVATIONS)}, not {mx_activations!r}")
    # mma-rows (auto: the dot GEMV and the FP4 MMA where they are; fp4: the FP4 MMA where it is, every other matrix on
    # the tile; crossover: decode-gemv's GEMVs up to the measured crossover, the tile past it)
    tile = gemv if gemv in ("auto", "mma", "fp4", "crossover") else None
    gemv = "native" if tile else gemv
    weight = tensors["qweight" if format in INT4_FORMATS else "weight"]
    device = torch.device(device) if device is not None else weight.device
    device_nvfp4.prepare(device)   # the fallbacks' tables, before any call a graph may capture
    # The kernel modules this matrix's calls use, held from load (a lookup a call, or a module imported on first use
    # inside a capture, is what this avoids).
    cuda = device.type == "cuda"
    modules = {"rows": device_nvfp4.rows_kernel() if cuda else None,
               "tiles": device_nvfp4.tiles_kernel() if cuda and gemm in ("fixed_tiles", "pinned", "native") else None,
               "quantize": device_nvfp4.mma(device) if cuda else None,
               "pinned": device_nvfp4.pinned(device) if cuda and gemm == "pinned_cublaslt" else None,
               "fp8_native": (device_nvfp4.untuned(device_nvfp4.FP8_BLOCK, device) if gemm == "pinned" else
                              device_nvfp4.fp8_block(device)) if cuda and (gemm in ("native", "pinned") or (
                   format == "mxfp8" and mx_activations == "mxfp8")) else None,
               "fp4_native": (device_nvfp4.untuned(device_nvfp4.INT_BLOCK, device) if gemm == "pinned" else
                              device_nvfp4.int_block(device)) if cuda and gemm in ("native", "pinned") and
               format == "nvfp4" else None}
    if cuda:
        buffers(device)
    if format in INT4_FORMATS:
        matrix = _int4(tensors, format, device)
        matrix.native = device_nvfp4.native(device) if gemv == "native" and matrix.group % 32 == 0 else None
        matrix.path = "gemv" if matrix.native is not None else "torch"
        return _finish(matrix, decode_rows, device, tile, tile_rows, modules)
    if format == "bf16":
        w = weight.to(device=device, dtype=torch.bfloat16).contiguous()
        matrix = Matrix(format, w.shape[0], w.shape[1], {"weight": w})
        matrix.gemm, matrix.decode, matrix.decode_rows = gemm, "bf16", GEMV_ROWS
        matrix.native = device_nvfp4.native(device) if gemv == "native" and w.shape[1] % 8 == 0 else None
        matrix.path = "gemv" if matrix.native is not None else "torch"
        return _finish(matrix, decode_rows, device, tile, tile_rows, modules)
    if format == "fp8:block":
        return _fp8_block(tensors, device, gemm, decode_rows, modules, fp8_block_layout)
    if format == "mxfp8":
        w = weight.to(device).view(torch.float8_e4m3fn).contiguous()
        exponents = tensors["scale"].to(device).view(torch.uint8).contiguous()
        if w.shape[1] % 32 or tuple(exponents.shape) != (w.shape[0], w.shape[1] // 32):
            raise ValueError(f"an mxfp8 matrix of {w.shape[0]} x {w.shape[1]} has {w.shape[0]} x {w.shape[1] // 32} "
                             f"E8M0 scales (and a multiple of 32 columns), not {tuple(exponents.shape)}")
        matrix = Matrix(format, w.shape[0], w.shape[1], {"weight": w, "scale": exponents}, mx_activations)
        matrix.gemm, matrix.decode_rows = gemm, GEMV_ROWS
        matrix.decode = decode if mx_activations == "mxfp8" else "bf16"   # MXFP8 values: exact in BF16
        matrix.native = device_nvfp4.native(device)
        matrix.path = "gemv" if matrix.native is not None else "torch"
        return _finish(matrix, decode_rows, device, tile, tile_rows, modules)
    if format.startswith("fp8"):
        w = weight.to(device).view(torch.float8_e4m3fn).contiguous()
        scale = tensors["scale"].to(device=device, dtype=torch.float32).reshape(-1)
        if format == "fp8:channel" and scale.numel() != w.shape[0]:
            raise ValueError(f"an fp8:channel matrix has one scale per output row ({w.shape[0]}), not {scale.numel()}")
        if format == "fp8:tensor" and scale.numel() != 1:
            raise ValueError("an fp8:tensor matrix has one scale")
        if w.shape[0] % 16 or w.shape[1] % 16:
            raise ValueError(f"an fp8 matrix multiplies through cuBLASLt, which takes rows and columns in multiples of "
                             f"16, not {w.shape[0]} x {w.shape[1]}")
        matrix = Matrix(format, w.shape[0], w.shape[1], {"weight": w, "scale": scale.expand(w.shape[0]).contiguous()},
                        fp8_activations)
        matrix.decode, matrix.decode_rows = decode, GEMV_ROWS
        matrix.gemm = gemm if fp8_activations == "bf16" or gemm in ("pinned", "pinned_cublaslt", "tile", "native") \
            else "provider"
        matrix.native = device_nvfp4.native(device)
        quantized = decode == "prompt" and fp8_activations == "fp8"
        matrix.path = "gemv" if matrix.native is not None else "cublaslt" if quantized else "torch"
        if tile == "auto" and not quantized and cuda and _dot_plan(matrix, device):
            tile = None   # one kernel for every decode row; prompt rows take the prompt path
        return _finish(matrix, decode_rows, device, tile, tile_rows, modules)
    codes = weight.to(device).view(torch.uint8).contiguous()
    rows, columns = codes.shape[0], codes.shape[1] * 2
    scales = tensors["scale"].to(device).view(torch.float8_e4m3fn)
    if columns % 16 or tuple(scales.shape) != (rows, columns // 16):
        raise ValueError(f"an nvfp4 matrix of {rows} x {columns} has {rows} x {columns // 16} block scales")
    g = tensors["global_scale"].to(device=device, dtype=torch.float32).reshape(-1)
    if g.numel() not in (1, rows):
        raise ValueError(f"an nvfp4 matrix of {rows} rows has one global scale or one per row, not {g.numel()}")
    constants(device)
    inverse = (1.0 / g).expand(rows).contiguous()
    if activations == "bf16":
        found = {"codes": codes, "scale": scales.contiguous(), "inverse": inverse,
                 "ones": torch.ones(rows, dtype=torch.float32, device=device)}
        if prompt == "fp8":
            found["row_scale"] = device_nvfp4.row_scales(found["scale"], inverse)
            found["fp8_factor"] = (inverse / found["row_scale"]).contiguous()
        matrix = Matrix(format, rows, columns, found, activations)
        matrix.prompt, matrix.gemm, matrix.decode, matrix.decode_rows = prompt, gemm, "bf16", GEMV_ROWS
        matrix.native = device_nvfp4.native(device) if gemv == "native" and columns % 32 == 0 else None
        matrix.triton = device_nvfp4.triton(device) if matrix.native is None else None
        matrix.path = "gemv" if matrix.native is not None else "triton" if matrix.triton is not None else "torch"
        if matrix.triton is not None:
            matrix.decode_rows = TRITON_ROWS
        return _finish(matrix, decode_rows, device, tile, tile_rows, modules)
    if "input_scale" not in tensors:
        raise ValueError("an nvfp4 matrix with nvfp4 activations needs the activations' input_scale")
    # W4A4: the codes as cuBLASLt reads them, the block scales once in its tiled layout (the decode GEMV reads that
    # layout too), the inverse global scales [1][rows] for the prompt rows' epilogue and [rows] for the GEMV.
    found = {"weight": codes.view(torch.float4_e2m1fn_x2), "codes": codes, "scale": to_blocked(scales),
             "inverse": inverse[None, :], "inverse_rows": inverse,
             "input_scale": _scalar(tensors["input_scale"], "input scale")}
    found["input_rcp"] = torch.tensor(1.0 / found["input_scale"], dtype=torch.float32, device=device)
    found["inverse_input"] = (inverse / found["input_scale"]).contiguous()   # the native GEMV's epilogue factor
    matrix = Matrix(format, rows, columns, found, activations)
    matrix.runs = _runs(found, rows, columns, device)
    matrix.gemm = gemm if gemm in ("pinned", "pinned_cublaslt", "tile", "native") else "provider"
    matrix.decode, matrix.decode_rows, matrix.triton = decode, GEMV_ROWS, None
    matrix.native = device_nvfp4.native(device) if gemv == "native" and columns % 32 == 0 else None
    matrix.path = "gemv" if matrix.native is not None else "cublaslt" if decode == "prompt" else "torch"
    return _finish(matrix, decode_rows, device, tile, tile_rows, modules)


def _fp8_block(tensors, device, gemm, decode_rows, modules, layout="plain"):
    """An fp8:block matrix (FP8 in b0 x b1 blocks of FP32 scales) stored as is, on crit's fp8-block-rows: W8A8
    against activations quantized per FP8_BLOCK_GROUP inputs by its declared quantizer (amax / 448). Decode rows (up
    to decode_rows, 8 a job) on its declared rows; prompt rows on its declared staged GEMM (gemm-staged: every output
    the bits of its row decoded, whatever rows share the call: prompt_exact), or, with prompt_gemm native (and auto),
    its tensor-core GEMM (gemm-native-blocks: faster, not the declared order nor row invariant). The job tables are
    made here, so a captured call copies nothing from the host. layout (FP8_BLOCK_LAYOUTS): plain, the codes as
    stored; visit, each row's blocks of 32 stored once at load in the kernel core's visit order, which the rows and
    the staged GEMM read with the same bits (a visit's two blocks of a row one 64-byte piece: on an RTX 5090 the
    staged GEMM 1.08-1.53x faster at 32 to 128 tokens and 0.97-1.01x past 512, the decode rows 0.66-0.90x), for the
    staged prompt GEMM only (the native GEMM reads the plain codes: a native matrix stays plain)."""
    import torch
    from . import device_nvfp4
    w = tensors["weight"].to(device).view(torch.uint8).contiguous()
    rows, columns = w.shape
    b0, b1 = (int(b) for b in tensors["block"])
    scale = tensors["scale"].to(device=device, dtype=torch.float32).contiguous()
    if b0 < 1 or b1 % 32 or columns % b1 or columns % FP8_BLOCK_GROUP or \
            tuple(scale.shape) != (-(-rows // b0), columns // b1):
        raise ValueError(f"an fp8:block matrix of {rows} x {columns} in {b0} x {b1} blocks has "
                         f"{-(-rows // b0)} x {columns // max(b1, 1)} FP32 scales, its blocks a multiple of 32 "
                         f"columns and its columns a multiple of {FP8_BLOCK_GROUP}, not {tuple(scale.shape)}")
    module = device_nvfp4.fp8_block(device)
    if module is None:
        raise ValueError("an fp8:block matrix multiplies on crit's fp8-block-rows, which is not here (a CUDA device "
                         "where the kernel builds)")
    if layout not in FP8_BLOCK_LAYOUTS:
        raise ValueError(f"an fp8:block matrix's layout is {', '.join(FP8_BLOCK_LAYOUTS)}, not {layout!r}")
    visit = layout == "visit" and gemm not in ("native", "pinned")
    if visit:
        w = module.to_visit_weights(w)
    table = module.matrix_table([(w, scale, b0, b1, 1.0, module.VISIT if visit else module.PLAIN)])
    m = Matrix("fp8:block", rows, columns, {"weight": w, "scale": scale, "table": table, "block": (b0, b1)}, "fp8")
    m.layout = "visit" if visit else "plain"
    m.fb, m.decode, m.decode_rows = module, "prompt", min(decode_rows, GEMV_ROWS)
    m.row_jobs = {n: module.row_jobs([(0, list(range(a, min(a + 8, n))), list(range(a, min(a + 8, n))))
                                      for a in range(0, n, 8)], device) for n in range(1, m.decode_rows + 1)}
    m.gemm_job = module.gemm_jobs([(0, 0, 1)], device)   # its count filled on the device before each prompt call
    native = gemm in ("native", "pinned")
    m.gemm = "native" if native else "staged"
    m.path, m.mma, m.mma_acts, m.tile_rows, m.gemv_rows, m.modules = "fp8-block-rows rows", None, None, 0, 0, modules
    m.pinned = m.native_gemm = m.pin_rows = None
    m.prompt_kernel = "fp8-block-rows gemm-native-blocks" if native else "fp8-block-rows gemm-staged"
    m.prompt_invariant = m.prompt_exact = not native
    m.invariant_rows = m.decode_rows
    if device.type == "cuda":   # every launch once, at load: nothing compiles or allocates first inside a capture
        x = torch.zeros(m.decode_rows + 1, columns, dtype=torch.bfloat16, device=device)
        for n in (1, m.decode_rows, m.decode_rows + 1):
            _fp8_block_matmul(x[:n], m, None)
    return m


def _fp8_block_matmul(x, m, out_dtype):
    """y = x W^T of an fp8:block matrix: the rows quantized per FP8_BLOCK_GROUP, then its decode rows or prompt GEMM
    (the staged GEMM's activations in its visit order: the same codes and scales, each token's blocks of a visit one
    contiguous piece; on an RTX 5090 at 2,048 tokens 1.20x and 1.41x the plain order's speed on 5120 x 2560 and
    12288 x 5120, the GEMM's default tiles)."""
    import torch
    fb, table = m.fb, m.tensors["table"]
    n = x.shape[0]
    staged = n > m.decode_rows and m.gemm == "staged"
    codes, scales = fb.quantize(x if x.dtype in (torch.float32, torch.bfloat16) else x.float(), FP8_BLOCK_GROUP,
                                fb.AMAX, order=fb.VISIT if staged else fb.PLAIN)
    if n <= m.decode_rows:
        out = torch.empty(n, m.rows, dtype=torch.float32, device=x.device)
        fb.rows(table, m.row_jobs[n], m.rows, codes, scales, FP8_BLOCK_GROUP, out)
    else:
        m.gemm_job.view(torch.int32)[2:3].fill_(n)
        if m.gemm == "native":
            dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16
            out = torch.empty(n, m.rows, dtype=dtype, device=x.device)
            fb.gemm_native(table, m.gemm_job, m.rows, n, codes, scales, FP8_BLOCK_GROUP, out, mx=False)
        else:
            out = torch.empty(n, m.rows, dtype=torch.float32, device=x.device)
            fb.gemm_staged(table, m.gemm_job, m.rows, n, codes, scales, FP8_BLOCK_GROUP, out, order=fb.VISIT)
    return out.to(out_dtype or torch.bfloat16)


def _runs(found, rows, columns, device):
    """A W4A4 matrix's runs of rows sharing one global scale (a stack of matrices: q/k/v, gate/up), each
    (first, end, its inverse global scale as a device scalar), for block-scaled GEMMs with tensor-wide factors; their
    block scales re-tiled per run (found["run_scales"][first]) where a run does not start on a 128-row tile. None
    for more than 8 runs or rows past a run that are no multiple of 16 (one GEMM, the scales after it)."""
    import torch
    inverse = found["inverse_rows"]
    edges = [0] + (torch.nonzero(inverse[1:] != inverse[:-1]).flatten() + 1).tolist() + [rows]
    if len(edges) > 9 or any((b - a) % 16 for a, b in zip(edges, edges[1:])):
        return None
    runs, found["run_scales"] = [], {}
    tile = math.ceil(columns / 64) * 512   # a 128-row tile's bytes of the tiled scales
    for a, b in zip(edges, edges[1:]):
        if a % 128 == 0:   # the run's tiles are a range of the matrix's (the last one's padding rows unread)
            found["run_scales"][a] = found["scale"][a // 128 * tile:math.ceil(b / 128) * tile]
        else:
            found["run_scales"][a] = to_blocked(from_blocked(found["scale"], rows, columns // 16)[a:b].contiguous())
        runs.append((a, b, inverse[a:a + 1].reshape(()).clone()))
        found.setdefault("run_weights", {})[a] = found["weight"][a:b]
        found.setdefault("run_alpha", {})[a] = (inverse[a:a + 1] * found["input_rcp"]).reshape(1).contiguous()
    return runs


def _finish(matrix, rows, device, tile, tile_rows, modules):
    """The matrix with its decode rows capped at `rows` (the decode_rows option: calls of more rows are prompt rows),
    on mma-rows' tile where `tile` (auto, mma) and the kernel take it (_tile_plan), and its invariant_rows:
    the most rows a call takes with each row's bits those of the row alone; its Triton kernels compiled
    (_warm_triton)."""
    matrix.decode_rows = min(matrix.decode_rows, rows)
    matrix.mma, matrix.tile_rows, matrix.modules = None, 0, modules
    if getattr(matrix, "path", None) == "dot":
        matrix.decode_rows = min(matrix.decode_rows, matrix.dot.DOT_ROWS)
    if tile:
        _tile_plan(matrix, device, tile_rows, tile in ("auto", "fp4", "crossover"))
    matrix.gemv_rows = _crossover(matrix, device) if tile == "crossover" else 0
    if matrix.gemv_rows:
        matrix.path = "gemv_" + matrix.path
    if getattr(matrix, "gemm", "provider") == "tile" and (
            matrix.mma is None or getattr(matrix.mma, "mm_prompt", None) is None):
        matrix.gemm = "provider"   # no decode tile for this matrix, or a kernel without the prompt tile: not exact
    gemm = getattr(matrix, "gemm", "provider")
    matrix.pinned = _pin(matrix, device) if gemm == "pinned_cublaslt" else None
    matrix.native_gemm = _native_plan(matrix, device) if gemm in ("native", "pinned") else None
    matrix.pin_rows = PIN_ROWS if gemm == "pinned" else None
    if matrix.format == "int4_zp":
        _int4_prompt_plan(matrix, device)
    matrix.prompt_kernel = _prompt_kernel(matrix)
    gemm = getattr(matrix, "gemm", "provider")
    # A prompt row's bits the same at every prompt length (row_invariance prompt_rows), and those of the row decoded
    # (prompt_exact): the fixed-tile, pinned (crit's in one configuration a shape, or cuBLASLt's pinned algorithms)
    # and prompt-tile GEMMs keep them, cuBLAS(Lt)'s choice by the row count and the native GEMMs (the tuning's
    # configuration by the token count) do not.
    prompt_tile = matrix.prompt_kernel in ("mma-rows prompt-tile", "mma-rows fp4-prompt-tile")
    matrix.prompt_invariant = gemm in ("fixed_tiles", "pinned", "pinned_cublaslt", "tile") or prompt_tile
    matrix.prompt_exact = gemm == "tile" or (prompt_tile and matrix.mma is not None and not matrix.gemv_rows)
    same = matrix.mma is not None and matrix.mma_acts["decode"] == matrix.mma_acts["prompt"]
    matrix.invariant_rows = max(matrix.decode_rows, matrix.tile_rows) if same else matrix.decode_rows
    if matrix.gemv_rows:   # a row's bits are the same in calls of up to the crossover, and in calls past it
        matrix.invariant_rows = matrix.gemv_rows
    if device.type == "cuda":
        _warm_triton(matrix)
        _warm_paths(matrix)
    return matrix


# The Triton launches warmed in this process, by what selects their compiled specialization.
_WARMED = set()


def _warm_triton(m):
    """The Triton kernels this matrix's calls can reach, each run once (here, at load) per specialization class the
    calls will meet, so no request JIT-compiles one (and a captured chunk or round can hold them): the fixed-tile
    prompt GEMM over the widths it multiplies (the matrix's chunks, or the matrix), for each tile it picks and row
    counts divisible by 16 or not, into FP32 and the activations' dtype; the Triton GEMV at each row count it takes
    (its tile autotuned per shape). The prompt decoders are warmed with the weight-only matrices (_warm_decoders);
    mma-rows and decode-gemv's CUDA GEMVs are compiled ahead of time, cuBLASLt picks its kernels without compiling."""
    import torch
    from . import device_nvfp4
    if _sixteen_bit(m) and _fixed_tiles(m) and m.modules["tiles"] is not None:
        dtype = torch.bfloat16   # fixed-tile prompt GEMMs take BF16 rows
        weight = m.tensors["weight"] if m.format == "bf16" else None
        device = weight.device if weight is not None else next(t.device for t in m.tensors.values()
                                                                if isinstance(t, torch.Tensor))
        widths = {m.rows} if weight is not None else {n1 - n0 for n0, n1 in row_chunks(m)}
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        space = buffers(device)["workspace"].view(dtype)
        for width in sorted(widths):
            columns = -(-width // 128)
            need = -(-(2 * sms) // columns)   # 128-row tiles the large tile needs at this width (fixed-tile-gemm's rule)
            first = 128 * (need - 1) + 1      # the fewest rows the large tile takes
            # the row ranges of the untuned tiles (17-32, 33-96, past them), each divisible by 16 or not
            for rows in sorted({17, 32, 33, 96, 97, 112, max(17, first), max(32, first + 15)}):
                big = -(-rows // 128) * columns >= 2 * sms
                for out in (torch.float32, dtype):
                    key = ("mm", width, m.columns, rows % 16 == 0, big, out, dtype, _split(m), _cuda(m), rows <= 32,
                           rows <= 96)
                    if key in _WARMED:
                        continue
                    dense = weight if weight is not None else space[:width * m.columns].view(width, m.columns)
                    x = torch.zeros(rows, m.columns, dtype=dtype, device=dense.device)
                    device_nvfp4.mm(x, dense, out, module=m.modules["tiles"], split=_split(m), cuda=_cuda(m))
                    _WARMED.add(key)
    if getattr(m, "triton", None) is not None:
        t = m.tensors
        for rows in range(1, TRITON_ROWS + 1):
            for out in (torch.float32, torch.bfloat16):
                key = ("gemv", m.rows, m.columns, rows, out)
                if key in _WARMED:
                    continue
                x = torch.zeros(rows, m.columns, dtype=torch.bfloat16, device=t["codes"].device)
                device_nvfp4.gemv(x, t["codes"], t["scale"], t["inverse"], dtype=out, native=None, triton=m.triton)
                _WARMED.add(key)


# Row counts the warm-up runs a matrix's prompt route at past its tile: GEMM providers pick kernels by the row count
# (and load each on its first use), so a ladder of counts up to a prompt chunk's size meets them at load.
WARM_ROWS = (65, 100, 128, 129, 200, 256, 384, 512, 768, 1024, 1536, 2048)


def _warm_paths(m):
    """Every call path of the matrix run once at load on zero activations: decode rows at every count it takes (the
    tile's or the GEMVs' instances), the tile's prompt counts, and the prompt route over WARM_ROWS, into its default
    output and FP32, so a request meets no first use (a Triton compile, cuBLAS/cuBLASLt picking and loading a kernel
    for a shape, a CUDA module loaded on its first launch). Matrices of the same shape and arithmetic warm once."""
    import torch
    key = (m.format, m.activations, getattr(m, "decode", None), getattr(m, "prompt", None), getattr(m, "gemm", None),
           m.rows, m.columns, m.decode_rows, m.tile_rows, getattr(m, "path", None), getattr(m, "mma_plan", None),
           tuple((a, b) for a, b, _ in (getattr(m, "runs", None) or ())))
    if ("paths",) + key in _WARMED:
        return
    device = next(t.device for t in m.tensors.values() if isinstance(t, torch.Tensor))
    counts = sorted(set(range(1, m.decode_rows + 1)) | {r for r in (17, 32, 33, 48, 64) if r <= m.tile_rows}
                    | {r for r in WARM_ROWS if r > max(m.decode_rows, m.tile_rows)})
    x = torch.zeros(counts[-1], m.columns, dtype=torch.bfloat16, device=device)
    for rows in counts:
        for out in (None, torch.float32):
            matmul(x[:rows], m, out)
    _WARMED.add(("paths",) + key)


def _tile_plan(matrix, device, tile_rows, fp4):
    """Decode rows (and prompt rows up to tile_rows where the prompt arithmetic is the tile's) through mma-rows: every
    value exact in BF16 and FP32 sums, the prompt rows' quantized activations (decode prompt) or 16-bit ones, a sum's
    order fixed by the matrix and the device (mma-rows' plan, its K splits bounded by the shared partial buffer). With
    `fp4` (gemv auto), W4A4 decode rows (decode prompt) go on the block-scaled FP4 MMA where the device has it
    (mma-rows' nvfp4_mma: the activations' and the weights' E2M1 codes with their block scales, FP32 sums; K a
    multiple of 128), one plan for every decode row count, and the tile then takes no prompt rows."""
    module = matrix.modules["quantize"]
    if module is None or not module.eligible(matrix.rows, matrix.columns):
        return
    weights = matrix.format if matrix.format in ("bf16", "mxfp8", "int4_zp") else "fp8" \
        if matrix.format.startswith("fp8") else "nvfp4"
    if weights == "int4_zp" and (matrix.group % 32 or matrix.columns % matrix.group):
        return
    quantized = (weights == "fp8" and matrix.activations == "fp8") or (weights == "nvfp4" and matrix.activations == "nvfp4")
    prompt = ("fp8_rows" if weights == "fp8" else "nvfp4") if quantized else "bf16"
    decode = prompt if matrix.decode == "prompt" else "bf16"
    fp4 = fp4 and decode == "nvfp4" and matrix.columns % getattr(module, "FP4_STEP", 1 << 30) == 0 and \
        module.fp4_mma(device)
    if fp4:
        decode = "nvfp4_mma"
    if "bf16" != prompt and max(module.scratch_bytes(TILE_ROWS, matrix.columns),
                                module.scratch_bytes(TILE_ROWS, matrix.columns, "nvfp4_mma") if fp4 else 0) \
            > SCRATCH_BYTES:
        return
    groups, warps, splits = module.plan(matrix.rows, matrix.columns, weights, device,
                                        acts="nvfp4_mma" if fp4 else "bf16")
    while splits > 1 and module.partial_elements(TILE_ROWS, matrix.rows, splits) * 4 > PARTIAL_BYTES:
        splits -= 1
    if module.row_tiles(matrix.rows, 1, warps) > COUNTERS:
        return
    matrix.mma, matrix.mma_plan, matrix.mma_weights = module, (groups, warps, splits), weights
    matrix.mma_acts = {"decode": decode, "prompt": prompt}
    weight_only_other = weights == "nvfp4" and not quantized and getattr(matrix, "prompt", "bf16") != "bf16"
    fixed = getattr(matrix, "gemm", "provider") in ("fixed_tiles", "pinned", "pinned_cublaslt", "tile")
    if tile_rows == "auto":
        tile_rows = AUTO_TILES["bf16" if weights == "bf16" else "w8a8" if prompt == "fp8_rows" else
                               "w4a4" if prompt == "nvfp4" else "weight_only"]
    matrix.tile_rows = 0 if weight_only_other or fixed or fp4 or weights == "int4_zp" else tile_rows
    matrix.path = "mma_fp4" if fp4 else "mma"


# gemv crossover: the decode GEMVs' structure in decode-gemv's sweep report (gemv-cuda, keyed by the same weights
# code as mma-rows' decode-tile).
GEMV_STRUCTURE = "gemv-cuda"
TILE_WEIGHTS = {"nvfp4": 0, "fp8": 1, "mxfp8": 2, "bf16": 3, "int4_zp": 4}
_REPORTS = {}


def _report(name):
    """(tuning, report) of crit kernel `name` as the engine's tuning holds them (crit kernels sweep writes
    <id>.json and <id>.report.json side by side), or None without them."""
    from crit_plugins.kernels import tuning_file
    path = tuning_file(name)
    if path is None:
        return None
    if str(path) not in _REPORTS:
        try:
            _REPORTS[str(path)] = (json.loads(path.read_text()),
                                   json.loads(path.with_name(f"{name}.report.json").read_text()))
        except (OSError, ValueError):
            _REPORTS[str(path)] = None
    return _REPORTS[str(path)]


def _times(found, structure, key, device, library=False):
    """{rows: tuned microseconds} of a structure's report rows at the shape `key` (its yardstick library's with
    library), where the tuning was swept on this device's model ({} otherwise): crit_kernels.select.times."""
    import torch
    from crit_kernels import select
    if found is None or found[0].get("device") not in (None, torch.cuda.get_device_name(device)):
        return {}
    return select.times(found[1], structure, key, library)


def _crossover(m, device):
    """With gemv crossover, the most rows a decode call of m sends through decode-gemv's CUDA-core GEMV before
    mma-rows' tile takes it: the largest row count both kernels' sweeps timed at the matrix's shape (their reports
    beside the engine's tuning, swept on this device's model) at which the GEMV's tuned time is no more than the
    tile's at every count timed up to it, so the GEMV takes the calls it is measured faster for and the tile the rest.
    0 (the tile for every decode call) where the matrix is not on the tile or has no CUDA GEMV here, where its decode
    rows take quantized activations (the GEMV's then go through torch's quantizer first, which the reports do not
    time), or where either report lacks the shape."""
    if m.mma is None or getattr(m, "native", None) is None or m.mma_acts["decode"] != "bf16":
        return 0
    fmt = "fp8" if m.format.startswith("fp8") else m.format
    gemv = _times(_report("decode-gemv"), GEMV_STRUCTURE, {"weights": TILE_WEIGHTS[fmt], "N": m.rows, "K": m.columns},
                  device)
    tile = _times(_report("mma-rows"), "decode-tile", {"weights": TILE_WEIGHTS[fmt], "N": m.rows, "K": m.columns},
                  device)
    from crit_kernels import select
    return select.crossover(gemv, tile, m.decode_rows)


def _dot_plan(m, device):
    """An FP8 matrix's 16-bit decode rows on decode-gemv's dot GEMV (a Triton program of 16 rows by a block
    of the matrix on tensor cores, the E4M3 values exact in BF16, FP32 sums, a fixed split of K added in order, the row
    scale after): its program shape from the matrix's shape and the device (fp8_dot_tile), its parts of K cut to what
    the shared partial buffer holds at 16 rows. Faster than the tile from 8 rows on at the measured widths and level
    below; False where the kernel is not here or K is no multiple of 128."""
    import torch
    from . import device_nvfp4
    module = device_nvfp4.dot(device)
    if module is None or m.columns % 128:
        return False
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    bn, bk, warps, split = module.fp8_dot_tile(m.rows, m.columns, sms)
    while split > 1 and module.dot_partial_elements(GEMV_ROWS, m.rows, split) * 4 > PARTIAL_BYTES:
        split //= 2
    m.dot, m.dot_plan, m.path = module, (bn, bk, warps, split), "dot"
    return True


_PINNED = {}


def _pin(m, device):
    """The matrix's prompt GEMMs, each pinned to one cuBLASLt algorithm for every row count (pinned-gemm,
    the matrix's module; None where it is not here, and the prompt rows go one a call through the provider's GEMM):
    by output type, or by chunk width for a matrix decoded a chunk of rows at a time, or by run and output type for
    W4A4 runs. A shape and format is pinned once a device (the choice depends on them, the device and the cuBLASLt
    version only), the checks multiplying this matrix's stored weight where the GEMM reads it as stored."""
    module = m.modules["pinned"]
    if module is None:
        return None
    space, t = buffers(device)["gemm"], m.tensors

    def get(fmt, n, weight=None):
        key = (device_key(device), fmt, n, m.columns)
        if key not in _PINNED:
            found = module.pin(fmt, n, m.columns, device, workspace=GEMM_BYTES, buffer=space, weight=weight)
            # the pin is the process's, for every engine on the device: its alpha and beta too (process_kept)
            for name in ("_one", "_zero"):
                if hasattr(getattr(found, name, None), "untyped_storage"):
                    setattr(found, name, process_kept(device, f"pinned.{fmt}.{n}x{m.columns}.{name[1:]}",
                                                      getattr(found, name)))
            _PINNED[key] = found
        return _PINNED[key]

    if m.format == "bf16":
        return {torch_dtype: get(fmt, m.rows, (t["weight"], None))
                for torch_dtype, fmt in ((None, "bf16:bf16"), ("fp32", "bf16:fp32"))}
    if m.format == "mxfp8" or (m.format.startswith("fp8") and m.activations == "bf16") or m.activations == "bf16":
        return {n1 - n0: get("bf16:fp32", n1 - n0) for n0, n1 in row_chunks(m)}
    if m.format.startswith("fp8"):   # cuBLASLt lists no split-K-free algorithm with row scales: they go after
        return {"fp32": get("fp8e4m3:fp32", m.rows, (t["weight"], None))}
    if m.runs is None:
        return {"whole": get("nvfp4:fp32", m.rows, (t["weight"], t["scale"]))}
    return {(n0, out): get("nvfp4:" + out, n1 - n0, (t["run_weights"][n0], t["run_scales"][n0]))
            for n0, n1, _ in m.runs for out in ("bf16", "fp32")}


def _native_kind(m):
    """Which native prompt GEMM a matrix's prompt rows take with gemm native: fp8_rows (W8A8 FP8 matrices, each
    activation row in E4M3 by its own scale as the provider path quantizes it: fp8-block-rows' generic path, the
    32-element block sums of e4m3 MMAs times both scales on the CUDA cores), mx (MXFP8 matrices with MXFP8 activations:
    fp8-block-rows' block-scaled kind::mxf8f6f4 MMAs on sm_120a), nvfp4 (W4A4 NVFP4 matrices: int-block-experts'
    block-scaled kind::mxf4nvf4 MMAs), or None (the matrix's other prompt paths)."""
    if m.format.startswith("fp8") and m.activations == "fp8":
        return "fp8_rows"
    if m.format == "mxfp8" and m.activations == "mxfp8":
        return "mx"
    if m.format == "nvfp4" and m.activations == "nvfp4":
        return "nvfp4"
    return None


NATIVE_KERNELS = {"fp8_rows": "fp8-block-rows gemm-native", "mx": "fp8-block-rows gemm-native",
                  "nvfp4": "int-block-experts gemm-native"}


def _native_plan(m, device):
    """The matrix's native prompt GEMM (gemm native, _native_kind), or None where its kernel is not here or does not
    take the matrix (the provider path then serves, the same arithmetic in cuBLASLt's order): {kind, module, table
    (the kernel's matrix table, holding the tensors' pointers: the matrix keeps them), jobs (one GemmJob, its count
    written a call), ...}. Not the declared order and not row invariant: the tensor cores sum a CTA tile's blocks in
    their own order, which the tuning and the prompt's length choose. W4A4's E4M3 block scales are read row major,
    which the matrix keeps tiled (for cuBLASLt and the decode kernels): each call copies them into the shared
    workspace first (an eighth of the codes' bytes), so matrices whose scales outgrow it keep the provider path; a
    build with NATIVE_TILED_SCALES reads both scales tiled instead (no copy), and with NATIVE_COLUMN_SCALES takes
    stacked matrices' inverse global scales as column scales."""
    import torch
    kind, t = _native_kind(m), m.tensors
    module = m.modules["fp4_native" if kind == "nvfp4" else "fp8_native"] if kind else None
    if module is None or m.columns % (64 if kind == "nvfp4" else 32):
        return None
    jobs = torch.zeros(3, dtype=torch.int32, device=device)   # GemmJob: matrix 0, first row 0, count
    if kind == "fp8_rows":
        scales = t["scale"].reshape(m.rows, 1).contiguous()
        table = module.matrix_table([(t["weight"].view(torch.uint8), scales, 1, m.columns, 1.0)], device)
        return {"kind": kind, "module": module, "table": table, "jobs": jobs, "keep": scales, "mx": False}
    if kind == "mx":
        table = module.matrix_table([(t["weight"].view(torch.uint8), t["scale"], 1, MX_GROUP, 1.0)], device)
        return {"kind": kind, "module": module, "table": table, "jobs": jobs, "mx": m.columns % 128 == 0}
    blocks = m.columns // 16
    tiles = math.ceil(m.rows / 128)
    inverse = t["inverse_rows"]
    one = bool((inverse == inverse[:1]).all())
    if getattr(module, "NATIVE_TILED_SCALES", False) and module.tiled_supported(int4=False):
        # The kernel reads the weights' and the activations' block scales in the tiled layout the matrix keeps (no
        # copy a call); stacked matrices' own inverse global scales as its column scales (one rounding to BF16 after).
        columns = getattr(module, "NATIVE_COLUMN_SCALES", False) and not one
        table = module.matrix_table([(t["codes"], t["scale"].view(torch.uint8),
                                      0.25 * float(inverse[0]) if one else 0.25, False)], device)
        return {"kind": kind, "module": module, "table": table, "jobs": jobs, "mx": True, "rows_inverse": not one,
                "tiled": module.TILED_ACTS | module.TILED_WEIGHTS, "columns": inverse if columns else None}
    if tiles * 128 * blocks > WORKSPACE_BYTES:
        return None
    space = buffers(device)["workspace"].view(torch.uint8)[:tiles * 128 * blocks]
    rows = space[:m.rows * blocks].view(m.rows, blocks)
    # The tiled layout as [row tiles][column tiles][32][4][4] (to_blocked's order), seen as the row-major
    # [row tiles][4][32][column tiles][4] it scatters: one strided copy a call, no temporaries.
    tiled = t["scale"].view(torch.uint8).view(tiles, blocks // 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
    target = space.view(tiles, 4, 32, blocks // 4, 4)
    # post 1/4: the kernel's sums are in units of both operands' E2M1 x 2 integers (int-block-experts' declared
    # representation); one inverse global scale for every row goes in it too, each row's own (stacked matrices) on
    # the FP32 output.
    table = module.matrix_table([(t["codes"], rows, 0.25 * float(inverse[0]) if one else 0.25, False)], device)
    return {"kind": kind, "module": module, "table": table, "jobs": jobs, "permuted": tiled, "target": target,
            "mx": True, "rows_inverse": not one, "tiled": 0, "columns": None}


def _native_rows(x, m, out_dtype):
    """Prompt rows through the matrix's native GEMM (_native_plan) into FP32, then out_dtype (BF16 by default): FP8
    rows quantized by the provider path's quantizer (each row in E4M3 by its own scale), MXFP8 rows by fp8-block-rows'
    MXFP8 quantizer (group 32), NVFP4 rows by mma-rows' quantizer at the input scale (the decode rows'); each row's global
    scale (1 / its matrix's, stacked matrices' own) on the FP32 sums."""
    import torch
    p, t = m.native_gemm, m.tensors
    tokens = x.shape[0]
    pin = getattr(m, "pin_rows", None)
    if pin and tokens > pin:   # pinned: pieces of PIN_ROWS rows, each row's bits its own
        return torch.cat([_native_rows(x[r:r + pin], m, out_dtype) for r in range(0, tokens, pin)])
    bound = pin or tokens      # the launch's token bound: the configuration's lookup and the grid
    # BF16 out straight from the GEMM's epilogue (the FP32 sums rounded once, no cast after) where the build has it
    # and nothing multiplies the sums after (stacked W4A4 matrices' own inverse global scales do)
    direct = (out_dtype in (None, torch.bfloat16) and getattr(p["module"], "NATIVE_BF16_OUT", False)
              and (not p.get("rows_inverse") or p.get("columns") is not None))
    out = torch.empty(tokens, m.rows, dtype=torch.bfloat16 if direct else torch.float32, device=x.device)
    p["jobs"][2:3].fill_(tokens)
    jobs = p["jobs"].view(torch.uint8)
    if p["kind"] == "fp8_rows":
        from crit_plugins.quantized import carried
        found = carried(x, NATIVE_FORM)   # from the kernel that made the rows (activation_form), or quantized here
        q, row_scale = quantized_fp8_rows(x, m.modules["quantize"]) if found is None else found
        p["module"].gemm_native(p["table"], jobs, m.rows, bound, q.view(torch.uint8), row_scale.reshape(tokens, 1),
                                m.columns, out, mx=False)
    elif p["kind"] == "mx":
        codes, scales = p["module"].quantize(_mx_input(x), MX_GROUP, p["module"].MX)
        p["module"].gemm_native(p["table"], jobs, m.rows, bound, codes, scales, MX_GROUP, out, mx=p["mx"])
    else:
        # The decode rows' and the provider path's NVFP4 activations (mma-rows' quantizer, nvfp4_rows' bits; the
        # kernel's own quantize_nvfp4 rounds some blocks to other codes), their scales in the tiled layout.
        codes, blocked = quantized_nvfp4_rows(x, t["input_scale"], m.modules["quantize"])
        if p["tiled"]:   # read tiled by the kernel, with the matrix's own tiled scales
            p["module"].gemm_native(p["table"], jobs, m.rows, bound, codes.view(torch.uint8), blocked.view(torch.uint8),
                                    t["input_scale"], out, int4=False, col_scale=p["columns"], tiled=p["tiled"])
        else:            # an older build: both scales row major (the matrix's copied into the workspace a call)
            p["target"].copy_(p["permuted"])
            tiles, blocks = math.ceil(tokens / 128), m.columns // 16
            scales = blocked.view(torch.uint8).view(tiles, blocks // 4, 32, 4, 4).permute(0, 3, 2, 1, 4) \
                .reshape(tiles * 128, blocks)[:tokens]
            p["module"].gemm_native(p["table"], jobs, m.rows, bound, codes.view(torch.uint8), scales,
                                    t["input_scale"], out, int4=False)
        if p["rows_inverse"] and p["columns"] is None:
            out.mul_(t["inverse_rows"][None, :])
    return out if direct else _out(out, out_dtype)


def _mx_input(x):
    import torch
    return x if x.dtype in (torch.bfloat16, torch.float32) and x.is_contiguous() else x.to(torch.bfloat16).contiguous()


def mx_codes(x):
    """MXFP8 activation codes in torch, fp8-block-rows' quantize(kind=MX) at group 32 bit for bit: per 32 inputs the
    shared scale 2^(floor(log2 amax) - 8) (clamped to 2^-127 .. 2^127; 1 for an all-zero group) and E4M3 codes of
    value / scale, round to nearest even, saturating: (codes float8_e4m3fn [rows][cols], scales FP32 [rows][cols / 32])."""
    import torch
    v = x.float().reshape(x.shape[0], -1, MX_GROUP)
    amax = v.abs().amax(-1)
    _, e = torch.frexp(amax)
    shared = torch.where(amax > 0, e - 9, torch.zeros_like(e)).clamp(-127, 127)
    scale = torch.ldexp(torch.ones_like(amax), shared)
    codes = (v / scale[..., None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return codes.reshape(x.shape), scale


def mx_values(x, module=None):
    """Activation rows as MXFP8 values in BF16 (an E4M3 code times its group's power of two: exact), from
    fp8-block-rows' quantizer (module) where it is here, else from mx_codes (the same bits)."""
    import torch
    if module is not None and x.is_cuda:
        if hasattr(module, "quantized_values"):   # the values in one launch (a decode call makes them every time)
            return module.quantized_values(_mx_input(x), MX_GROUP, module.MX)
        codes, scale = module.quantize(_mx_input(x), MX_GROUP, module.MX)
        codes = codes.view(torch.float8_e4m3fn)
    else:
        codes, scale = mx_codes(x)
    values = codes.float().reshape(x.shape[0], -1, MX_GROUP) * scale[..., None]
    return values.reshape(x.shape).to(torch.bfloat16)


# ------------------------------------------------------------------------------------------------------ INT4 (AWQ, GPTQ)

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)   # nibble p of an AWQ word holds element AWQ_ORDER[p] (along the outputs)


def _nibbles(words, order=None):
    """int32 words [..., j] -> values 0..15 [..., 8 j + e], nibble p holding element order[p] (in sequence without)."""
    import torch
    w = words.to(torch.int64) & 0xFFFFFFFF
    parts = [(w >> (4 * p)) & 15 for p in range(8)]
    if order is not None:
        placed = [None] * 8
        for p, e in enumerate(order):
            placed[e] = parts[p]
        parts = placed
    return torch.stack(parts, -1).reshape(*words.shape[:-1], -1)


def repack_int4(tensors, format, device):
    """An AWQ or GPTQ matrix's tensors in crit's INT4 rows, exactly: (codes uint8 [out][in / 2] (element 2i in the
    low nibble of byte i), scales FP16 [out][in / group], zeros uint8 [out][in / group], group, perm int64 [in] or
    None: with GPTQ's act order the inputs sorted by group (stable), a row's input k the checkpoint's input
    perm[k]). decode-gemv's repack_awq / repack_gptq where that kernel is here, else the same bytes in torch."""
    import torch
    from . import device_nvfp4
    qweight = tensors["qweight"].to(device)
    qzeros = tensors["qzeros"].to(device)
    scales = tensors["scales"].to(device=device, dtype=torch.float16)
    if format == "awq":
        k, n = qweight.shape[0], qweight.shape[1] * 8
    else:
        k, n = qweight.shape[0] * 8, qweight.shape[1]
    groups = scales.shape[0]
    if groups < 1 or k % groups or tuple(scales.shape) != (groups, n) or tuple(qzeros.shape) != (groups, n // 8):
        raise ValueError(f"an {format} matrix of {n} x {k} has scales [{k} / group][{n}] and qzeros [{k} / group]"
                         f"[{n // 8}], not {list(scales.shape)} and {list(qzeros.shape)}")
    group = k // groups
    if n % 8:
        raise ValueError(f"an {format} matrix has a multiple of 8 outputs, not {n}")
    offset = tensors.get("zero_offset", 1 if format == "gptq" else 0)
    offset = int(offset.reshape(-1)[0]) if isinstance(offset, torch.Tensor) else int(offset)
    g_idx = tensors.get("g_idx") if format == "gptq" else None
    module = device_nvfp4.rows_kernel() if device.type == "cuda" else None
    if module is not None and callable(getattr(module, "repack_awq", None)):
        if format == "awq":
            codes, s, z = module.repack_awq(qweight, qzeros, scales, group)
            return codes, s, z, group, None
        codes, s, z, perm = module.repack_gptq(qweight, qzeros, scales, group, g_idx=g_idx, zero_offset=offset)
        return codes, s, z, group, perm
    if format == "awq":   # the same bytes in torch: unpack, place, repack
        q = _nibbles(qweight, AWQ_ORDER)                     # [k][n]
        zeros = _nibbles(qzeros, AWQ_ORDER)                  # [groups][n]
    else:
        q = _nibbles(qweight.t().contiguous()).t()           # [k][n]: word j of output n holds inputs 8j..8j+7
        zeros = _nibbles(qzeros) + offset
    perm = None
    if g_idx is not None:
        g_idx = g_idx.to(device, torch.int64)
        plain = torch.arange(k, device=device) // group
        if not torch.equal(g_idx, plain):
            perm = torch.sort(g_idx, stable=True).indices
            if not torch.equal(g_idx[perm], plain):
                raise ValueError("a gptq matrix's g_idx has groups that are not `group` inputs each")
            q = q[perm]
    rows = q.t().contiguous()                                # [n][k]
    codes = (rows[:, 0::2] | (rows[:, 1::2] << 4)).to(torch.uint8)
    return codes, scales.t().contiguous(), zeros.t().contiguous().to(torch.uint8), group, perm


def _int4(tensors, format, device):
    """An awq or gptq matrix in crit's INT4 rows (repack_int4): Matrix format int4_zp, tensors codes, scales, zeros;
    group and perm (act order) on the matrix; weight only (16-bit activations)."""
    codes, scales, zeros, group, perm = repack_int4(tensors, format, device)
    matrix = Matrix("int4_zp", codes.shape[0], codes.shape[1] * 2, {"codes": codes, "scales": scales, "zeros": zeros},
                    "bf16")
    matrix.stored, matrix.group, matrix.perm = format, group, perm
    matrix.gemm, matrix.decode, matrix.decode_rows = "provider", "bf16", GEMV_ROWS
    return matrix


def _int4_prompt_plan(m, device):
    """An INT4 matrix's prompt rows on mma-rows' prompt tile (m.prompt_tile: (module, splits)), each decoded weight
    serving 64 rows a CTA: the decode tile's plan where the matrix is on it (a prompt row then has its decode row's
    bits), else the tile's own plan for the matrix; None where mma-rows is not here or does not take the matrix (the
    torch fallback: the exact values a chunk of rows at a time, FP32 GEMMs)."""
    module = m.modules["quantize"]
    m.prompt_tile = None
    if module is None or not callable(getattr(module, "mm_prompt", None)) or not module.eligible(m.rows, m.columns) \
            or m.group % 32 or m.columns % m.group:
        return
    splits = m.mma_plan[2] if m.mma is not None else module.plan(m.rows, m.columns, "int4_zp", device)[2]
    m.prompt_tile = (module, splits)


def _int4_values(m, n0, n1):
    """Rows n0..n1 of an INT4 matrix as FP32 values (code - zero) * scale (exact)."""
    import torch
    t, g = m.tensors, m.group
    codes = t["codes"][n0:n1]
    q = torch.stack(((codes & 15).float(), (codes >> 4).float()), -1).reshape(n1 - n0, m.columns)
    z = t["zeros"][n0:n1].float().repeat_interleave(g, 1)
    return (q - z) * t["scales"][n0:n1].float().repeat_interleave(g, 1)


def _int4_matmul(x, m, out_dtype):
    """x times an INT4 matrix: x's inputs in the rows' order (act order: x[:, perm]); decode rows on the tile or
    decode-gemv's INT4 GEMV (gemv crossover: the GEMV up to its rows), prompt rows on the prompt tile; without the
    kernels, the exact values in FP32 a chunk of rows at a time, each decode row on its own."""
    import torch
    from . import device_nvfp4
    if m.perm is not None:
        x = x.index_select(1, m.perm)
    if x.shape[0] <= m.decode_rows:
        if x.shape[0] > m.gemv_rows and _tiled(x, m, "decode"):
            return _tile(x, m, out_dtype, "decode")
        x16 = x if x.dtype in (torch.bfloat16, torch.float16) else x.to(torch.bfloat16)
        if m.native is not None:
            dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16
            out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
            t = m.tensors
            m.native.gemv_int4(device_nvfp4._aligned(x16), t["codes"], t["scales"], t["zeros"], out, m.group)
            return _out(out, out_dtype)
        out = torch.empty(x.shape[0], m.rows, dtype=torch.float32, device=x.device)
        for n0, n1 in device_nvfp4.chunks(m.rows, m.columns):
            out[:, n0:n1] = device_nvfp4.one_row_at_a_time(x16.float(), _int4_values(m, n0, n1), torch.float32)
        return _out(out, out_dtype)
    if m.prompt_tile is not None:
        module, splits = m.prompt_tile
        dtype = out_dtype if out_dtype in (torch.float32, torch.float16) else torch.bfloat16
        out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
        x16 = device_nvfp4._aligned(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
        t = m.tensors
        scratch, partial = call_buffers(x.device, "scratch", "partial")
        module.mm_prompt(x16, t["codes"], out, "int4_zp", t["scales"], None, "bf16", 1.0, False, splits, scratch,
                         t["zeros"], m.group, **_prompt_parts(x.device, module, "bf16", partial))
        return _out(out, out_dtype)
    flags = torch.backends.cuda.matmul
    before, flags.allow_tf32 = flags.allow_tf32, False   # FP32 products, not TF32
    try:
        xf = x.float()
        out = torch.empty(x.shape[0], m.rows, dtype=torch.float32, device=x.device)
        for n0, n1 in device_nvfp4.chunks(m.rows, m.columns):
            out[:, n0:n1] = xf @ _int4_values(m, n0, n1).t()
    finally:
        flags.allow_tf32 = before
    return _out(out, out_dtype)


def _prompt_kernel(m):
    """The kernel a matrix's prompt rows go through, for the facts (prompt_kernels)."""
    gemm = getattr(m, "gemm", "provider")
    if m.format == "int4_zp":
        return "mma-rows prompt-tile" if m.prompt_tile is not None else "torch"
    if m.native_gemm is not None:
        return NATIVE_KERNELS[m.native_gemm["kind"]] + (" pinned" if getattr(m, "pin_rows", None) else "")
    if gemm == "tile":
        return "mma-rows fp4-prompt-tile" if m.mma_acts["decode"] == "nvfp4_mma" else "mma-rows prompt-tile"
    if gemm == "pinned_cublaslt":
        return "pinned-gemm" if m.pinned is not None else "provider, one row a call"
    if _sixteen_bit(m) and _fixed_tiles(m):
        return "fixed-tile-gemm" if m.modules["tiles"] is not None else "torch, one row a call"
    if gemm == "pinned":
        return "provider, one row a call"   # a quantized matrix whose crit GEMM is not here
    if gemm == "native" and getattr(m, "prompt", None) == "fp8" and m.modules.get("fp8_native") is not None \
            and m.columns % 32 == 0:
        return "fp8-block-rows gemm-native-channel"
    return "provider"


# The structure each prompt arithmetic's native GEMM runs (prompt_gemm native), whose sweep report the selector reads:
# its tuned time and its yardstick's (the provider path's library) at the matrix's shape.
NATIVE_STRUCTURES = {"fp8_rows": ("fp8-block-rows", "gemm-native-channel"), "mx": ("fp8-block-rows", "gemm-native"),
                     "nvfp4": ("int-block-experts", "gemm-native"), "bf16": ("fixed-tile-gemm", "cuda-mm-split"),
                     "fp8_decoded": ("fp8-block-rows", "gemm-native-channel")}


def _stored_shape(tensors, format):
    """(rows, columns) of a matrix's stored tensors (None, None for INT4's, whose prompt GEMM is crit's tile)."""
    if format in INT4_FORMATS:
        return None, None
    weight = tensors["weight"]
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    return rows, columns * 2 if format == "nvfp4" else columns


def _auto_gemm(kind, rows, columns, device):
    """prompt_gemm auto for a matrix (crit_kernels.select): native where the sweep's report of the kind's native GEMM
    (NATIVE_STRUCTURES, swept on this device) measured it at least as fast as its yardstick, the provider's library,
    over the prompt row counts both timed at the matrix's shape; provider where the library was faster; NATIVE_AUTO,
    the measured rule, where the reports do not cover the shape."""
    from crit_kernels import select
    default = "native" if NATIVE_AUTO.get(kind) else "provider"
    target = NATIVE_STRUCTURES.get(kind)
    if target is None or rows is None or device.type != "cuda":
        return default
    found, key = _report(target[0]), {"N": rows, "K": columns}
    return select.fastest([("native", _times(found, target[1], key, device)),
                           ("provider", _times(found, target[1], key, device, library=True))], None, default)


def _auto_kind(format, activations, prompt, fp8_activations, mx_activations):
    """A matrix's prompt arithmetic, the key of NATIVE_AUTO: fp8_rows (W8A8 FP8), mx (MXFP8 with MXFP8 activations),
    nvfp4 (W4A4), bf16 (16-bit operands: BF16 matrices and the BF16-decoded chunks of weight-only ones), fp8_decoded
    (weight-only NVFP4 prompts in fp8: FP8-decoded chunks against FP8 activation rows, on fp8-block-rows' per-channel
    GEMM), or None (weight-only prompts in fp16_acc, FP16 sums no crit kernel computes; INT4 rows, crit's tile)."""
    if format == "nvfp4":
        return "nvfp4" if activations == "nvfp4" else "bf16" if prompt == "bf16" else \
            "fp8_decoded" if prompt == "fp8" else None
    if format == "mxfp8":
        return "mx" if mx_activations == "mxfp8" else "bf16"
    if format.startswith("fp8"):
        return "fp8_rows" if fp8_activations == "fp8" else "bf16"
    return "bf16" if format == "bf16" else None


def _sixteen_bit(m):
    """The matrix's prompt rows multiply 16-bit operands: a BF16 matrix, or a weight-only one decoded to BF16 a chunk
    at a time (MXFP8 with 16-bit activations, W8A16, W4A16 with prompt bf16)."""
    if m.format == "bf16":
        return True
    if m.format == "mxfp8":
        return m.activations != "mxfp8" or m.native_gemm is None
    return m.activations == "bf16" and getattr(m, "prompt", "bf16") == "bf16"


def _split(m):
    """native's 16-bit prompt GEMMs take fixed-tile-gemm's split-K GEMM (mm_split: not row invariant, as native's
    quantized GEMMs are not); fixed_tiles and pinned keep its row-invariant mm."""
    return getattr(m, "gemm", "provider") == "native"


def _cuda(m):
    """native's and pinned's 16-bit prompt GEMMs take fixed-tile-gemm's CUDA GEMM where it is in the build (mm_cuda,
    row invariant, for pinned; mm_cuda_split for native); fixed_tiles keeps the Triton mm's bits."""
    return getattr(m, "gemm", "provider") in ("native", "pinned")


def _fixed_tiles(m):
    """16-bit prompt GEMMs on fixed-tile-gemm: prompt_gemm fixed_tiles and pinned (one row at a time through torch
    where the kernel is not here, keeping the bits), and native where the kernel is here (torch's GEMM otherwise)."""
    gemm = getattr(m, "gemm", "provider")
    return gemm in ("fixed_tiles", "pinned") or (gemm == "native" and m.modules["tiles"] is not None)


_BUFFERS = {}


class _Buffers(dict):
    """A device's shared buffers by name, each made the first time it is asked for: the process's, for every engine
    on the device (process_kept); one set a lane (crit_plugins.branches), so calls on a branch's stream never share
    a buffer with the main stream's."""

    def __init__(self, device, lane=0):
        super().__init__()
        self.device, self.lane = device, lane

    def __missing__(self, name):
        import torch
        make = {"workspace": lambda: torch.empty(WORKSPACE_BYTES // 2, dtype=torch.bfloat16, device=self.device),
                "scratch": lambda: torch.empty(SCRATCH_BYTES, dtype=torch.uint8, device=self.device),
                "partial": lambda: torch.empty(PARTIAL_BYTES // 4, dtype=torch.float32, device=self.device),
                "counters": lambda: torch.zeros(COUNTERS, dtype=torch.int32, device=self.device),
                "gemm": lambda: torch.empty(GEMM_BYTES, dtype=torch.uint8, device=self.device)}[name]
        self[name] = process_kept(self.device, f"buffers.{name}" + (f".lane{self.lane}" if self.lane else ""), make)
        return self[name]


def buffers(device):
    """The buffers every matrix on `device` shares in the current call's lane (crit_plugins.branches.lane):
    {name: tensor}, each made at its first use. Lane 0's take BUFFER_BYTES at most; a branch's lane runs decode calls,
    whose only buffer here is the tile counters (LANE_BYTES; their scratch is the engine's lane scratch). The plugin's
    memory() declares both."""
    from crit_plugins.branches import lane
    key = (device_key(device), lane())
    if key not in _BUFFERS:
        _BUFFERS[key] = _Buffers(device, key[1])
    return _BUFFERS[key]


_SCRATCH = {}   # device -> the engines' scratches there (crit_plugins.memory's Scratch), the last made first
CALL_BUFFERS = {"scratch": SCRATCH_BYTES, "partial": PARTIAL_BYTES}   # what a call only computes in, by name


def use_scratch(device, scratch, use=True):
    """An engine's scratch for the calls on `device` (use False: the engine closes, its scratch is used no more).
    The tile activations and the partial sums of a call are scratch: written and read inside the call."""
    held = _SCRATCH.setdefault(device_key(device), [])
    if scratch in held:
        held.remove(scratch)
    if use:
        held.insert(0, scratch)


def call_buffers(device, *names):
    """A call's scratch buffers by name, together ("scratch": mma-rows' tile activations, uint8; "partial": its
    partial sums, FP32): taken from the engine's scratch by every call where an engine gave one (use_scratch), else
    the device's shared buffers of those names."""
    held = _SCRATCH.get(device_key(device))
    if not held:
        shared = buffers(device)
        return [shared[name] for name in names]
    import torch
    found = held[0].take(*(CALL_BUFFERS[name] for name in names))
    found = [found] if len(names) == 1 else found
    return [taken.view(torch.float32) if name == "partial" else taken for name, taken in zip(names, found)]


def row_chunks(m):
    """The matrix-row ranges a prompt GEMM decodes one at a time into the workspace: multiples of 128 rows of
    WORKSPACE_BYTES at most (one range where the whole matrix fits), fixed by the matrix's shape."""
    step = max(128, WORKSPACE_BYTES // (2 * m.columns) // 128 * 128)
    return [(n, min(m.rows, n + step)) for n in range(0, m.rows, step)]


def _decoded(x, m, decode, gemm, dtype=None, finish=None, out_dtype=None, default=None):
    """The prompt rows' product with the matrix decoded chunk by chunk (row_chunks): decode(n0, n1, out) writes rows
    [n0, n1) into the workspace view `out` (of `dtype`), gemm(x, out, n0, n1) multiplies them and finish(y, n0, n1)
    applies the chunk's scales; each chunk's columns are written into the output (out_dtype, else `default`, else
    the GEMM's), one rounding."""
    import torch
    space = buffers(x.device)["workspace"]
    if dtype is not None:
        space = space.view(dtype)
    ranges, final = row_chunks(m), None
    for n0, n1 in ranges:
        dense = space[:(n1 - n0) * m.columns].view(n1 - n0, m.columns)
        decode(n0, n1, dense)
        y = gemm(x, dense, n0, n1)
        if finish is not None:
            y = finish(y, n0, n1)
        if len(ranges) == 1:
            return _out(y, out_dtype, default or y.dtype)
        if final is None:
            final = torch.empty(x.shape[0], m.rows, dtype=out_dtype or default or y.dtype, device=x.device)
        final[:, n0:n1].copy_(y)
    return final


def _tile(x, m, out_dtype, phase):
    """Rows through mma-rows (64 a call), in out_dtype (BF16 unless FP32 or FP16 is asked for), the activations as
    `phase` (decode or prompt) takes them; rows that carry themselves in the activations' form (_carried) as they
    are, without the pre-pass."""
    import torch
    from . import device_nvfp4
    scratch, partial = call_buffers(x.device, "scratch", "partial")
    counters = buffers(x.device)["counters"]
    groups, warps, splits = m.mma_plan
    acts = m.mma_acts[phase]
    dtype = out_dtype if out_dtype in (torch.float32, torch.float16) else torch.bfloat16
    out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
    w, scales, row_scale, blocked, g = _tile_operands(m)
    zp = {"zeros": m.tensors["zeros"], "group": m.group} if m.mma_weights == "int4_zp" else {}
    quantized = _carried(x, m, acts)
    if quantized is None:
        x16 = device_nvfp4._aligned(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
    for r0 in range(0, x.shape[0], TILE_ROWS):
        r1 = min(x.shape[0], r0 + TILE_ROWS)
        if quantized is not None:
            m.mma.mm_rows(quantized[0][r0:r1], w, out[r0:r1], m.mma_weights, scales, row_scale, acts, g, blocked,
                          groups, warps, splits, None, partial, counters, act_scale=quantized[1][r0:r1], **zp)
        else:
            m.mma.mm_rows(x16[r0:r1], w, out[r0:r1], m.mma_weights, scales, row_scale, acts, g, blocked, groups,
                          warps, splits, scratch, partial, counters, **zp)
    return out if out_dtype is None or out.dtype == out_dtype else out.to(out_dtype)


QUANTIZED = {"fp8_rows": "fp8_rows"}   # mma-rows' activations -> the form rows carry them in (crit_plugins.quantized)


NATIVE_FORM = "fp8_codes"              # and the form the native prompt GEMM reads its FP8 rows in


def _carried(x, m, acts):
    """(values, scale) of rows x that carry themselves as mma-rows' `acts` quantizes them (crit_plugins.quantized:
    written by the kernel that made the rows, the pre-pass's bits), where the matrix's build takes them; else None."""
    from crit_plugins.quantized import carried
    form = QUANTIZED.get(acts)
    if form is None or acts not in getattr(m.mma, "QUANTIZED", ()):
        return None
    found = carried(x, form)
    if found is None or found[0].shape != (x.shape[0], m.columns) or found[0].stride(1) != 1 \
            or found[0].stride(0) % 8 or found[0].data_ptr() % 16 or not found[1].is_contiguous():
        return None
    return found


def activation_form(m, rows, prompt):
    """The form (crit_plugins.quantized.FORMS) a call of `rows` rows in that phase reads its rows in where they
    carry it, or None where the call's path quantizes or multiplies the rows itself: matmul's routing, a matrix on
    mma-rows' tiles whose activations there are quantized, or W8A8 prompt rows on the native GEMM."""
    if getattr(m, "mma", None) is None or m.format in ("int4_zp", "fp8:block"):
        return None
    if prompt and rows <= m.decode_rows:
        rows = m.decode_rows + 1   # a short prompt chunk is padded past the decode rows
    if rows <= m.decode_rows:
        acts = None if rows <= m.gemv_rows else m.mma_acts["decode"]
    elif getattr(m, "gemm", "provider") == "tile":
        acts = m.mma_acts["decode"]
    elif rows > m.tile_rows:
        plan = getattr(m, "native_gemm", None)   # _native_rows' FP8 rows, but for the pieces of pinned ones
        return NATIVE_FORM if plan is not None and plan["kind"] == "fp8_rows" and not getattr(m, "pin_rows", None) else None
    else:
        acts = m.mma_acts["prompt"]
    return QUANTIZED.get(acts) if acts in getattr(m.mma, "QUANTIZED", ()) else None


# The fused hooks (crit_plugins.fused) a matrix's decode rows take on decode-gemv's dot GEMV: each the kernel core's
# definition of the norms kernel's arithmetic, so a fused call has the separate calls' bits. The GEMV's act_mul
# prologue (the gated products silu_mul, gelu_mul, gelu_tanh_mul) is not offered: measured 2 to 4 times the plain
# GEMV's time at decode shapes (every program makes the activations of its whole K range again), slower than the
# separate act_mul launch it saves (wsl-evidence 2026-12-07-add-kernel-fusion-to-crit). The gated product is offered
# as the gate|up product's epilogue instead (act_mul: its halves, each output column's gate and value in one program),
# and a mix's gated stream sum as the up product's (stream_sum), and a gated-delta layer's decay and beta as its b|a
# product's (softplus_decay), each where the GEMV has them (GROUPED_EPILOGUES).
HOOKS = {"silu_gates": ("silu_gates",), "act_mul": ("act_mul",), "stream_sum": ("stream_sum",),
         "softplus_decay": ("softplus_decay",)}
ACT_CODES = {"silu": 0, "gelu": 1, "gelu_tanh": 2, "sigmoid": 3, "none": 4}   # crit_kcore.epilogue's act codes


def fuses(m, hook, rows, prompt):
    """Whether a call of `rows` rows in that phase takes `hook` (HOOKS; NAME or (NAME, *shape)) in its own launch:
    decode rows of an FP8 matrix on the dot GEMV (16-bit activations), which takes every decode row; prompt rows and
    the other paths do the neighbour's work apart. act_mul, softplus_decay and stream_sum read the matrix's rows as
    parts (the halves, ("stream_sum", streams)): a matrix of its own rows (none padded at load), the parts dividing
    them and the GEMV's tile, the streams a count the GEMV takes."""
    name, shape = (hook, ()) if isinstance(hook, str) else (hook[0], tuple(hook[1:]))
    if name not in HOOKS or prompt or rows > m.decode_rows or getattr(m, "path", None) != "dot":
        return False
    if name == "silu_gates":
        return True
    if name not in getattr(m.dot, "GROUPED_EPILOGUES", ()) or getattr(m, "out_rows", None) is not None:
        return False
    parts = 2 if name in ("act_mul", "softplus_decay") else (int(shape[0]) if shape else 0)
    if name == "stream_sum" and parts not in getattr(m.dot, "STREAM_PARTS", ()):
        return False
    return parts > 1 and m.rows % parts == 0 and m.dot_plan[0] % parts == 0


def fused_matmul(x, m, prologue=None, epilogue=None):
    """matmul()'s decode rows with a fused hook (fuses() says where), each output the bits the norms kernel gives
    after the plain product: epilogue ("silu_gates", rank, divisor, scale): (y, w) = silu_gates of the product's rows
    (y [tokens][rank] BF16, w FP32 [tokens][rows - rank] or None); ("act_mul", activation): y [tokens][rows / 2] BF16,
    the gated product of its halves; ("stream_sum", streams, activation, scale): y [tokens][dim] BF16, the streams
    [tokens][S][dim] (BF16) summed under the product as their gates; ("softplus_decay", bias, rate): (decay, beta)
    FP32 [tokens][rows / 2] each, norms.softplus_decay of the product's halves b | a. A matrix padded at load
    (out_rows): its own rows' outputs, views of the padded call's (w's row stride the padded rows'; the epilogues
    over parts not offered)."""
    import torch
    from . import device_nvfp4
    tokens = x.shape[0]
    if prologue is not None:
        raise ValueError(f"quantized-projections: no prologue {prologue}")
    epi, w = None, None
    width = m.rows
    name = epilogue[0] if epilogue is not None else None
    if name is not None and name not in HOOKS:
        raise ValueError(f"quantized-projections: no epilogue {name}")
    if name == "silu_gates":
        _, rank, divisor, scale = epilogue
        w = torch.empty(tokens, m.rows - rank, dtype=torch.float32, device=x.device) if m.rows > rank else None
        epi, width = ("silu_gates", rank, divisor, scale, w), rank
    elif name == "act_mul":
        epi, width = ("act_mul", ACT_CODES[epilogue[1]]), m.rows // 2
    elif name == "stream_sum":
        _, streams, activation, scale = epilogue
        if streams.dtype != torch.bfloat16 or streams.dim() != 3 or streams.shape[0] != tokens:
            raise ValueError("quantized-projections: stream_sum's streams are BF16 [tokens][streams][dim]")
        epi, width = ("stream_sum", streams, ACT_CODES[activation], float(scale)), m.rows // streams.shape[1]
    elif name == "softplus_decay":
        _, bias, rate = epilogue
        w = torch.empty(tokens, m.rows // 2, dtype=torch.float32, device=x.device)
        epi, width = ("softplus_decay", bias, rate, w), m.rows // 2
    if x.dtype != torch.bfloat16 or x.stride(-1) != 1:
        raise ValueError("quantized-projections: a fused call takes BF16 rows of unit column stride")
    out = torch.empty(tokens, width, dtype=torch.float32 if name == "softplus_decay" else torch.bfloat16,
                      device=x.device)
    device_nvfp4._warmed(("dot", m.rows, m.columns, x.dtype, out.dtype, epi is not None), "the FP8 dot GEMV")
    partial = call_buffers(x.device, "partial")[0]
    m.dot.gemv_fp8_dot(x, m.tensors["weight"], m.tensors["scale"], out, m.dot_plan, partial, epilogue=epi,
                       **_dot_counters(x.device, m.dot))
    if name in ("act_mul", "stream_sum"):
        return out
    if name == "softplus_decay":
        return out, w
    rows = getattr(m, "out_rows", None)
    if rows is not None and w is not None:
        w = w[:, :rows - epilogue[1]] if rows > epilogue[1] else None
    return out, w


def matmul(x, m, out_dtype=None, prompt=False):
    """y [tokens][rows] = x [tokens][columns] W^T, in BF16 (FP16 for a weight-only matrix's fp16_acc prompt rows,
    the format they accumulate in), or in out_dtype when given (FP32 for logits: every path accumulates in FP32, so
    the sums are not rounded to 16 bits first). Up to the matrix's decode_rows rows are decode rows, more prompt rows;
    up to its invariant_rows rows, each row's bits are those of the row alone. prompt: the rows are a prompt chunk,
    which takes the prompt rows' arithmetic at every length: a chunk no longer than a decode call is padded past it
    (zero rows, dropped from the result), so a short prompt's rows are those of the same rows in a longer prompt.
    A matrix padded with zero rows at load (out_rows): its own rows, a view of the padded product (its row stride
    the padded rows')."""
    y = _matmul(x, m, out_dtype, prompt)
    rows = getattr(m, "out_rows", None)
    return y if rows is None else y[:, :rows]


def _matmul(x, m, out_dtype=None, prompt=False):
    if x.shape[-1] != m.columns:
        raise ValueError(f"activations of width {x.shape[-1]} for a matrix of {m.columns} columns")
    if prompt and x.shape[0] <= m.decode_rows:
        import torch
        padded = torch.zeros(m.decode_rows + 1, x.shape[1], dtype=x.dtype, device=x.device)
        padded[:x.shape[0]] = x
        return _matmul(_padded_carry(x, padded), m, out_dtype)[:x.shape[0]]
    if m.format == "int4_zp":
        return _int4_matmul(x, m, out_dtype)
    if m.format == "fp8:block":
        return _fp8_block_matmul(x, m, out_dtype)
    if m.format == "mxfp8" and m.activations == "mxfp8" and (
            m.decode == "prompt" if x.shape[0] <= m.decode_rows else
            m.native_gemm is None or (x.shape[0] <= m.tile_rows and _tiled(x, m, "prompt"))):
        # MXFP8 activations as values (an E4M3 code times a power of two: exact in BF16) for the paths that multiply
        # 16-bit rows; the native GEMM quantizes its own (the same codes).
        x = mx_values(x, m.modules["fp8_native"])
    if x.shape[0] <= m.decode_rows:
        if x.shape[0] <= m.gemv_rows:   # gemv crossover: the GEMV's calls
            return _decode_rows(x, m, out_dtype)
        return _tile(x, m, out_dtype, "decode") if _tiled(x, m, "decode") else _decode_rows(x, m, out_dtype)
    if getattr(m, "gemm", "provider") == "tile":
        if _tiled(x, m, "decode"):
            return _prompt_tile(x, m, out_dtype)
        raise ValueError(f"prompt_gemm tile keeps a prompt row's bits those of the row decoded, on mma-rows' tiles, "
                         f"which take no {x.dtype} activations for this matrix: give it the activations its decode rows "
                         f"take, or choose another prompt_gemm")
    if x.shape[0] <= m.tile_rows and _tiled(x, m, "prompt"):
        return _tile(x, m, out_dtype, "prompt")
    return _prompt_rows(x, m, out_dtype)


def _padded_carry(x, padded):
    """padded (x's rows, then zero rows) carrying what x carries, the zero rows' with zero scales (their outputs are
    zeros, and dropped)."""
    import torch
    from crit_plugins.quantized import attach, carried
    for form in (*QUANTIZED.values(), NATIVE_FORM):
        found = carried(x, form)
        if found is not None:
            tensors = tuple(torch.zeros(padded.shape[0], *t.shape[1:], dtype=t.dtype, device=t.device) for t in found)
            for wide, t in zip(tensors, found):
                wide[:x.shape[0]] = t
            attach(padded, form, tensors)
    return padded


def _prompt_tile(x, m, out_dtype):
    """Prompt rows through mma-rows' prompt tile (gemm tile): the decode rows' activations and the matrix's plan, so
    every output has the bits the row has as a decode row; in out_dtype (BF16 unless FP32 or FP16 is asked for).
    A tile's splits of K run in several CTAs where the shared partial sums hold them (_prompt_parts). Quantized
    activations go through the shared scratch, or the shared workspace where it holds more rows than the scratch
    (a call's buffer, which no other path of the call uses), as many rows a call as it holds (64 at least): each call
    reads the whole matrix again, and a short call cannot fill the GPU (a 2,048-row prompt of a 320 x 10240 FP8
    matrix in 192-row calls took 7.9 times one call's time)."""
    import torch
    from . import device_nvfp4
    scratch, partial = call_buffers(x.device, "scratch", "partial")   # taken together: apart, they would overlap
    _, _, splits = m.mma_plan
    acts = m.mma_acts["decode"]
    dtype = out_dtype if out_dtype in (torch.float32, torch.float16) else torch.bfloat16
    out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
    w, scales, row_scale, blocked, g = _tile_operands(m)
    quantized = _carried(x, m, acts)
    if quantized is not None:   # the rows as their kernel quantized them: no pre-pass, no scratch, one call
        m.mma.mm_prompt(quantized[0], w, out, m.mma_weights, scales, row_scale, acts, g, blocked, splits, None,
                        act_scale=quantized[1], **_prompt_parts(x.device, m.mma, acts, partial))
        return out if out_dtype is None or out.dtype == out_dtype else out.to(out_dtype)
    x16 = device_nvfp4._aligned(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
    if acts == "nvfp4_mma":   # the FP4 prompt tile's scratch: codes, then block scales of rows padded to 128
        row = m.columns // 2 + (m.columns // 16 + 3) // 4 * 4
        if x.shape[0] * row > SCRATCH_BYTES and WORKSPACE_BYTES > SCRATCH_BYTES:
            scratch = buffers(x.device)["workspace"].view(torch.uint8)
        step = max(TILE_ROWS, scratch.numel() // row // 128 * 128 - 128)
    elif acts == "bf16":
        step = x.shape[0]
    else:   # the quantized values (2 bytes a value) and the FP8 row scales
        row = m.columns * 2 + 4
        if x.shape[0] * row > SCRATCH_BYTES and WORKSPACE_BYTES > SCRATCH_BYTES:
            scratch = buffers(x.device)["workspace"].view(torch.uint8)
        step = max(TILE_ROWS, scratch.numel() // row // 16 * 16)
    parts = _prompt_parts(x.device, m.mma, acts, partial)
    for r0 in range(0, x.shape[0], step):
        r1 = min(x.shape[0], r0 + step)
        m.mma.mm_prompt(x16[r0:r1], w, out[r0:r1], m.mma_weights, scales, row_scale, acts, g, blocked, splits,
                        scratch, **parts)
    return out if out_dtype is None or out.dtype == out_dtype else out.to(out_dtype)


def _dot_counters(device, module):
    """The dot GEMV's tile counters (the decode tile's, used by one call at a time in stream order: left zero), with
    which a call's parts of K are added in the GEMV's own launch, every output's bits unchanged (no reduce launch).
    Nothing for a build whose gemv_fp8_dot does not take them."""
    code = getattr(getattr(module, "gemv_fp8_dot", None), "__code__", None)
    if code is None or "counters" not in code.co_varnames:
        return {}
    return {"counters": buffers(device)["counters"]}


def _prompt_parts(device, module, acts, partial):
    """mm_prompt's partial sums and counters (the call's partial buffer, taken with its scratch, and the decode
    tile's counters, used by one call at a time in stream order: they are left zero), with which a tile's splits of K
    run in several CTAs, every output's bits unchanged: a short prompt or a narrow matrix fills the GPU (the FP4
    prompt tile's too). Nothing for a build whose mm_prompt does not take them."""
    code = getattr(getattr(module, "mm_prompt", None), "__code__", None)
    if code is None or "partial" not in code.co_varnames:
        return {}
    return {"partial": partial, "counters": buffers(device)["counters"]}


def _tile_operands(m):
    """(w, scales, row_scale, blocked, input_scale) of a matrix on mma-rows' tiles."""
    t = m.tensors
    if m.mma_weights == "bf16":
        return t["weight"], None, None, False, 1.0
    if m.mma_weights == "fp8":
        return t["weight"], None, t["scale"], False, 1.0
    if m.mma_weights == "mxfp8":
        return t["weight"], t["scale"], None, False, 1.0
    if m.mma_weights == "int4_zp":
        return t["codes"], t["scales"], None, False, 1.0
    if m.activations == "nvfp4":
        return t["codes"], t["scale"], t["inverse_rows"], True, t["input_scale"]
    return t["codes"], t["scale"], t["inverse"], False, 1.0


def _tiled(x, m, phase):
    """Whether the tile takes these activations: BF16 ones, or FP32 ones it multiplies in BF16 (16-bit activations,
    as the other paths take them); quantized activations of another type, and FP16 ones, take the other paths, which
    quantize or multiply them as they are."""
    import torch
    return m.mma is not None and (x.dtype == torch.bfloat16 or (x.dtype == torch.float32 and m.mma_acts[phase] == "bf16"))


def _out(y, out_dtype, dtype=None):
    import torch
    wanted = out_dtype or dtype or torch.bfloat16
    return y if y.dtype == wanted else y.to(wanted)


def _decode_rows(x, m, out_dtype):
    """Decode rows, each row in an order of its own: the GEMVs (on the prompt rows' quantized activations, or on the
    16-bit ones), or without the kernel cuBLASLt one row a call (quantized activations) or the torch fallbacks."""
    import torch
    from . import device_nvfp4
    if m.format == "bf16":
        return _bf16_rows(x.to(torch.bfloat16), m, out_dtype or torch.bfloat16)
    if m.path == "dot":
        x16 = x if x.dtype in (torch.bfloat16, torch.float16) else x.to(torch.bfloat16)
        x16 = x16 if x16.stride(-1) == 1 else x16.contiguous()
        out = torch.empty(x.shape[0], m.rows, dtype=torch.float32 if out_dtype == torch.float32 else torch.bfloat16,
                          device=x.device)
        device_nvfp4._warmed(("dot", m.rows, m.columns, x16.dtype, out.dtype), "the FP8 dot GEMV")
        m.dot.gemv_fp8_dot(x16, m.tensors["weight"], m.tensors["scale"], out, m.dot_plan,
                           call_buffers(x.device, "partial")[0], **_dot_counters(x.device, m.dot))
        return _out(out, out_dtype)
    if m.path == "cublaslt":
        return torch.cat([_prompt_rows(x[r:r + 1], m, out_dtype) for r in range(x.shape[0])])
    dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16   # BF16 out unless FP32 is asked for
    t = m.tensors
    quantized = m.decode == "prompt" and m.activations in ("fp8", "nvfp4")
    if not quantized:
        x16 = x if x.dtype in (torch.bfloat16, torch.float16) else x.to(torch.bfloat16)
    if m.format == "nvfp4" and m.activations == "bf16":
        return _out(device_nvfp4.gemv(x16, t["codes"], t["scale"], t["inverse"], dtype=dtype, native=m.native,
                                      triton=m.triton), out_dtype)
    if m.format == "nvfp4":
        # W4A4: the activations as the prompt rows quantize them (e2m1 x block scale, exact in BF16, over the input
        # scale) or 16-bit; the weights' blocked scales as stored.
        # The input scale folds into the GEMV's row factor (inverse_input: 1 / (global scale x input scale), made at
        # load), so the GEMV's epilogue writes the output: no division or cast after it.
        rows = nvfp4_values(x, t["input_scale"]) if quantized else x16
        return _out(device_nvfp4.gemv(rows, t["codes"], t["scale"], t["inverse_input"] if quantized else
                                      t["inverse_rows"], dtype=dtype, native=m.native, blocked=True), out_dtype)
    out = torch.empty(x.shape[0], m.rows, dtype=torch.float32 if quantized else dtype, device=x.device)
    if quantized:   # FP8: each row in E4M3 by its own scale, as the prompt rows; the row scale after the sum
        q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])   # one kernel where mma-rows is here
        device_nvfp4.gemv_fp8(q.to(torch.bfloat16), t["weight"], t["scale"], out, m.native)
        return _out(out * row_scale[:, None], out_dtype)
    device_nvfp4.gemv_fp8(x16, t["weight"], t["scale"], out, m.native)
    return _out(out, out_dtype)


def _pinned_rows(x, m, out_dtype):
    """Prompt rows of a BF16, W8A8 or W4A4 matrix through its pinned GEMMs (_pin): every row's bits the same at any
    row count, in any chunk and in a padded bucket. FP8 rows multiply into FP32, their row scales and the matrix's
    column scales after, rounded once into the output; W4A4 runs take one over both global scales as their epilogue
    factor and write their columns of one output. (Matrices decoded a chunk at a time take theirs in _chunk_gemm.)"""
    import torch
    t, p = m.tensors, m.pinned
    if m.format == "bf16":
        x16 = x.to(torch.bfloat16).contiguous()
        if out_dtype == torch.float32:
            return p["fp32"].mm(x16, t["weight"])
        return _out(p[None].mm(x16, t["weight"]), out_dtype)
    if m.format.startswith("fp8") and m.activations == "fp8":
        q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])
        y = p["fp32"].mm(q, t["weight"]).mul_(row_scale[:, None])
        if out_dtype == torch.float32:
            return y.mul_(t["scale"][None, :])
        return torch.mul(y, t["scale"][None, :], out=torch.empty(y.shape, dtype=out_dtype or torch.bfloat16,
                                                                 device=y.device))
    if m.format == "nvfp4" and m.activations == "nvfp4":
        codes, scales = quantized_nvfp4_rows(x, t["input_scale"], m.modules["quantize"])
        if m.runs is None:
            y = p["whole"].mm(codes, t["weight"], scales, t["scale"])
            return _out(y.mul_(t["inverse"] / t["input_scale"]), out_dtype)
        out = "fp32" if out_dtype == torch.float32 else "bf16"
        y = torch.empty(x.shape[0], m.rows, dtype=torch.float32 if out == "fp32" else torch.bfloat16, device=x.device)
        for n0, n1, _ in m.runs:
            p[n0, out].mm(codes, t["run_weights"][n0], scales, t["run_scales"][n0], t["run_alpha"][n0],
                          out=y[:, n0:n1])
        return _out(y, out_dtype)
    raise AssertionError("decoded matrices multiply their chunks through _decoded")


def _one_row_a_call(x, m, out_dtype):
    """Prompt rows of a pinned matrix where pinned-gemm is not here: one row a call through the provider's
    path, whose GEMM then takes one algorithm for every row (correct, much slower)."""
    import torch
    return torch.cat([_provider_rows(x[r:r + 1], m, out_dtype) for r in range(x.shape[0])])


def _prompt_rows(x, m, out_dtype):
    if getattr(m, "native_gemm", None) is not None:
        return _native_rows(x, m, out_dtype)
    gemm = getattr(m, "gemm", "provider")
    decoded = m.format == "mxfp8" or m.activations == "bf16"
    if gemm == "pinned_cublaslt" and not decoded:
        return _pinned_rows(x, m, out_dtype) if m.pinned is not None else _one_row_a_call(x, m, out_dtype)
    if gemm == "pinned" and not decoded and m.format != "bf16":
        return _one_row_a_call(x, m, out_dtype)   # crit's GEMM for this matrix is not here: one row a call
    return _provider_rows(x, m, out_dtype)


def _chunk_gemm(m, out_dtype):
    """gemm(x, w, n0, n1) for a matrix decoded a chunk of rows at a time: the fixed-tile GEMM, the chunk's pinned GEMM
    (or one row a call without pinned-gemm), or torch's; into out_dtype, FP32 for pinned ones."""
    import torch
    from . import device_nvfp4
    gemm = getattr(m, "gemm", "provider")
    if _fixed_tiles(m):
        return lambda x, w, n0, n1: device_nvfp4.mm(x, w, out_dtype, module=m.modules["tiles"], split=_split(m), cuda=_cuda(m))
    if gemm == "pinned_cublaslt" and m.pinned is not None:
        return lambda x, w, n0, n1: m.pinned[n1 - n0].mm(x.contiguous(), w)
    if gemm == "pinned_cublaslt":
        return lambda x, w, n0, n1: device_nvfp4.one_row_at_a_time(x, w, torch.float32)
    return lambda x, w, n0, n1: _bf16_gemm(x, w, out_dtype)


def _provider_rows(x, m, out_dtype):
    import torch
    from . import device_nvfp4
    if m.format == "bf16" and _fixed_tiles(m):
        return device_nvfp4.mm(x.to(torch.bfloat16), m.tensors["weight"], out_dtype or torch.bfloat16,
                               module=m.modules["tiles"], split=_split(m), cuda=_cuda(m))
    if m.format == "bf16":
        return _bf16_gemm(x.to(torch.bfloat16), m.tensors["weight"], out_dtype)
    if m.format == "mxfp8":
        t, x16 = m.tensors, x.to(torch.bfloat16)
        fixed = _fixed_tiles(m)
        return _decoded(x16, m, lambda n0, n1, out: device_nvfp4.decode_mxfp8(t["weight"][n0:n1], t["scale"][n0:n1], out),
                        _chunk_gemm(m, out_dtype or torch.bfloat16 if fixed else out_dtype), out_dtype=out_dtype,
                        default=torch.bfloat16)
    if m.format.startswith("fp8") and m.activations == "bf16":
        # W8A16: the E4M3 codes widened exactly to BF16 a chunk of rows at a time, FP32 sums, the row scale after.
        t, x16 = m.tensors, x.to(torch.bfloat16)
        return _decoded(x16, m, lambda n0, n1, out: out.copy_(t["weight"][n0:n1]), _chunk_gemm(m, torch.float32),
                        finish=lambda y, n0, n1: y.mul_(t["scale"][None, n0:n1]), out_dtype=out_dtype,
                        default=torch.bfloat16)
    if m.format.startswith("fp8"):
        q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])
        if out_dtype in (None, torch.bfloat16):   # the scales in cuBLASLt's epilogue, BF16 out
            return torch._scaled_mm(q, m.tensors["weight"].t(), scale_a=row_scale[:, None].contiguous(),
                                    scale_b=m.tensors["scale"][None, :], out_dtype=torch.bfloat16)
        one = torch.ones((), dtype=torch.float32, device=x.device)
        y = torch._scaled_mm(q, m.tensors["weight"].t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
        return _out(y * row_scale[:, None] * m.tensors["scale"][None, :], out_dtype)
    if m.activations == "bf16":
        t = m.tensors
        prompt = getattr(m, "prompt", "bf16")
        if prompt == "fp8" and getattr(m, "gemm", "provider") == "native" and _fp8_chunks(m) is not None:
            return _fp8_decoded_rows(x, m, out_dtype)
        if prompt == "fp8":
            q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])
            scale_a = row_scale[:, None].contiguous()
            return _decoded(q, m, lambda n0, n1, out: device_nvfp4.decode_fp8(t["codes"][n0:n1], t["scale"][n0:n1],
                                                                             t["fp8_factor"][n0:n1], out,
                                                                             m.modules["rows"]),
                            lambda q, w8, n0, n1: torch._scaled_mm(q, w8.t(), scale_a=scale_a,
                                                                   scale_b=t["row_scale"][n0:n1][None, :],
                                                                   out_dtype=out_dtype or torch.bfloat16),
                            torch.float8_e4m3fn, out_dtype=out_dtype)
        if prompt == "fp16_acc":
            flags = torch.backends.cuda.matmul
            before = flags.allow_fp16_accumulation
            flags.allow_fp16_accumulation = True
            try:
                return _decoded(x.to(torch.float16), m,
                                lambda n0, n1, out: device_nvfp4.decode(t["codes"][n0:n1], t["scale"][n0:n1],
                                                                        t["inverse"][n0:n1], out, m.modules["rows"]),
                                lambda x, w, n0, n1: torch.mm(x, w.t()), torch.float16, out_dtype=out_dtype,
                                default=torch.float16)
            finally:
                flags.allow_fp16_accumulation = before
        # e2m1 x block scale is exact in BF16: the matrix's values decoded without the inverse global scale, which
        # multiplies the FP32 sums after, as the decode GEMV applies it (decode and prompt rows differ in order only).
        return _decoded(x.to(torch.bfloat16), m,
                        lambda n0, n1, out: device_nvfp4.decode(t["codes"][n0:n1], t["scale"][n0:n1], t["ones"][n0:n1],
                                                                out, m.modules["rows"]),
                        _chunk_gemm(m, torch.float32),
                        finish=lambda y, n0, n1: y.mul_(t["inverse"][None, n0:n1]), out_dtype=out_dtype,
                        default=torch.bfloat16)
    t = m.tensors
    codes, scales = quantized_nvfp4_rows(x, t["input_scale"], m.modules["quantize"])
    if out_dtype in (None, torch.bfloat16) and m.runs is not None:
        # Each run of rows sharing a global scale: one block-scaled GEMM whose tensor-wide factors are the activations'
        # and the run's global scales, BF16 out.
        import torch.nn.functional as F
        block, tensor = F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise
        swizzled, plain = F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE
        def run(n0, n1, factor):
            return F.scaled_mm(codes, t["weight"][n0:n1].t(), [scales, t["input_rcp"]], [block, tensor],
                               [t["run_scales"][n0], factor], [block, tensor], swizzle_a=[swizzled, plain],
                               swizzle_b=[swizzled, plain], output_dtype=torch.bfloat16)
        if len(m.runs) == 1:
            return run(*m.runs[0])
        y = torch.empty(x.shape[0], m.rows, dtype=torch.bfloat16, device=x.device)
        for n0, n1, factor in m.runs:   # each run's output into its columns, freed before the next run's GEMM
            y[:, n0:n1].copy_(run(n0, n1, factor))
        return y
    y = torch._scaled_mm(codes, t["weight"].t(), scale_a=scales, scale_b=t["scale"], out_dtype=torch.float32)
    return _out(y * (t["inverse"] / t["input_scale"]), out_dtype)


def _fp8_chunks(m):
    """Weight-only NVFP4 prompts in fp8 under native: one fp8-block-rows per-channel GEMM table a decoded chunk (the
    chunk's FP8 rows in the shared workspace, its rows' scales), made on first use outside a capture; None where the
    kernel is not here or the matrix's width is no multiple of 32."""
    import torch
    found = getattr(m, "fp8_chunk_plans", None)
    if found is not None:
        return found or None
    module = m.modules.get("fp8_native")
    if module is None or m.columns % 32:
        m.fp8_chunk_plans = {}
        return None
    t = m.tensors
    device = t["codes"].device
    space = buffers(device)["workspace"].view(torch.float8_e4m3fn)
    plans = {}
    for n0, n1 in row_chunks(m):
        dense = space[:(n1 - n0) * m.columns].view(n1 - n0, m.columns)
        scales = t["row_scale"][n0:n1].reshape(n1 - n0, 1).contiguous()
        table = module.matrix_table([(dense.view(torch.uint8), scales, 1, m.columns, 1.0)], device)
        plans[(n0, n1)] = (dense, scales, table, torch.zeros(3, dtype=torch.int32, device=device))
    m.fp8_chunk_plans = plans
    return plans


def _fp8_decoded_rows(x, m, out_dtype):
    """Weight-only NVFP4 prompt rows in fp8 on crit's kernels: each activation row in E4M3 by its own scale (the
    provider path's codes), each chunk of the matrix decoded to FP8 rows (decode-gemv's decoder) and multiplied by
    fp8-block-rows' per-channel GEMM with both scales in its epilogue (BF16 out where the build has it)."""
    import torch
    from . import device_nvfp4
    t, plans = m.tensors, m.fp8_chunk_plans
    module = m.modules["fp8_native"]
    tokens = x.shape[0]
    q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])   # one kernel where mma-rows is here
    q8, scale_a = q.view(torch.uint8).contiguous(), row_scale.reshape(tokens, 1).contiguous()
    direct = out_dtype in (None, torch.bfloat16) and getattr(module, "NATIVE_BF16_OUT", False)
    dtype = torch.bfloat16 if direct else torch.float32
    final = None if len(plans) == 1 else torch.empty(tokens, m.rows, dtype=dtype, device=x.device)
    for (n0, n1), (dense, scales, table, jobs) in plans.items():
        device_nvfp4.decode_fp8(t["codes"][n0:n1], t["scale"][n0:n1], t["fp8_factor"][n0:n1], dense, m.modules["rows"])
        out = torch.empty(tokens, n1 - n0, dtype=dtype, device=x.device)
        jobs[2:3].fill_(tokens)
        module.gemm_native(table, jobs.view(torch.uint8), n1 - n0, tokens, q8, scale_a, m.columns, out, mx=False)
        if final is None:
            final = out
        else:
            final[:, n0:n1].copy_(out)
    return final if direct else _out(final, out_dtype)


def _bf16_gemm(x, w, out_dtype):
    """x [M][K] BF16 times w [N][K] BF16 through torch, in BF16 or out_dtype (FP32 sums either way; torch has no CPU
    kernel for a BF16 GEMM into FP32, so on the CPU the BF16 values multiply in FP32)."""
    import torch
    if out_dtype is None or out_dtype == torch.bfloat16:
        return torch.nn.functional.linear(x, w)
    if not x.is_cuda:
        return (x.float() @ w.float().t()).to(out_dtype)
    return torch.mm(x, w.t(), out_dtype=out_dtype)


def _bf16_rows(x, m, dtype):
    """Up to GEMV_ROWS rows times a BF16 matrix, each row's bits the same alone and beside the others: decode-gemv's
    BF16 GEMV where that kernel is here, else one row at a time through torch (whose GEMM picks its kernel by the row
    count)."""
    import torch
    from . import device_nvfp4
    native = getattr(m, "native", None)
    out = torch.empty(x.shape[0], m.rows, dtype=torch.float32 if dtype == torch.float32 else torch.bfloat16,
                      device=x.device)
    device_nvfp4.gemv_bf16(x, m.tensors["weight"], out, native)
    return out if out.dtype == dtype else out.to(dtype)


def dense(m):
    """The matrix's decoded values [rows][columns] in FP32 (what matmul multiplies the activations' codes with)."""
    import torch
    if m.format == "bf16":
        return m.tensors["weight"].float()
    if m.format == "int4_zp":
        return _int4_values(m, 0, m.rows)
    if m.format == "mxfp8":
        return torch.ldexp(m.tensors["weight"].float(), m.tensors["scale"].int().repeat_interleave(32, dim=1) - 127)
    if m.format == "fp8:block":
        b0, b1 = m.tensors["block"]
        scale = m.tensors["scale"].repeat_interleave(b0, 0)[:m.rows].repeat_interleave(b1, 1)
        return m.tensors["weight"].view(torch.float8_e4m3fn).float() * scale
    if m.format.startswith("fp8"):
        return m.tensors["weight"].float() * m.tensors["scale"][:, None]
    if m.activations == "bf16":
        codes, scales = m.tensors["codes"], m.tensors["scale"].float()
    else:
        codes = m.tensors["weight"].view(torch.uint8)
        scales = from_blocked(m.tensors["scale"], m.rows, m.columns // 16).float()
    values = decode_e2m1(codes)
    inverse = m.tensors["inverse"].reshape(-1)[:, None]
    return (values.view(m.rows, -1, 16) * scales[..., None]).reshape(m.rows, m.columns) * inverse


def quantized_fp8_rows(x, module):
    """fp8_rows' codes and scales, by mma-rows' quantizer in one kernel (module, the matrix's) where it is
    here and x is BF16 (the same bits), else by fp8_rows."""
    import torch
    from . import device_nvfp4
    module = module if x.dtype == torch.bfloat16 else None
    if module is None:
        return fp8_rows(x)
    x = device_nvfp4._aligned(x)
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    module.quantize_fp8_rows(x, q, scale)
    return q, scale


def quantized_nvfp4_rows(x, input_scale, module):
    """nvfp4_rows' codes and tiled block scales, by mma-rows' quantizer in one kernel (module, the matrix's)
    where it is here and x is BF16 (the same bits), else by nvfp4_rows."""
    import torch
    from . import device_nvfp4
    module = module if x.dtype == torch.bfloat16 else None
    if module is None:
        return nvfp4_rows(x, input_scale)
    x = device_nvfp4._aligned(x)
    tokens, columns = x.shape
    codes = torch.empty(tokens, columns // 2, dtype=torch.uint8, device=x.device)
    scales = torch.empty(math.ceil(tokens / 128) * 128 * math.ceil(columns / 64) * 4, dtype=torch.uint8,
                         device=x.device)
    module.quantize_nvfp4(x, input_scale, codes, scales)
    return codes.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)


def fp8_rows(x):
    """Activation rows in E4M3, each by its own scale (absolute maximum / 448): (codes, scales [tokens])."""
    import torch
    x = x.float()
    scale = (x.abs().amax(dim=-1) / E4M3_MAX).clamp(min=1e-12)
    return (x / scale[:, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn), scale


def nvfp4_values(x, input_scale):
    """Activation rows as nvfp4_rows quantizes them, as values: e2m1(code) * e4m3(block scale) in BF16 (exact: at most 6
    significant bits), the value times input_scale ([tokens][columns])."""
    import torch
    codes, scale = _nvfp4_quantize(x, input_scale)
    table = constants(x.device)["table"]
    tokens, columns = codes.shape
    values = table[codes.long()].view(tokens, -1, 16) * scale.float()[..., None]
    return values.view(tokens, columns).to(torch.bfloat16)


def _nvfp4_quantize(x, input_scale):
    """E2M1 codes [tokens][columns] (uint8) and E4M3 block scales [tokens][columns / 16] of activation rows."""
    import torch
    x = x.float()
    tokens, columns = x.shape
    blocks = x.view(tokens, columns // 16, 16)
    scale = (blocks.abs().amax(dim=-1) / E2M1_MAX * input_scale).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    decoded = scale.float() / input_scale
    scaled = torch.where(decoded[..., None] > 0, blocks / decoded[..., None].clamp(min=1e-30), torch.zeros_like(blocks))
    return encode_e2m1(scaled.reshape(tokens, columns)), scale


def nvfp4_rows(x, input_scale):
    """Activation rows in NVFP4 under `input_scale`: (packed E2M1 codes [tokens][columns / 2], block scales in the
    tiled layout). Each block of 16 values gets the E4M3 scale amax / 6 * input_scale; values divide by its decoded
    value over input_scale and round to the nearest E2M1 magnitude, ties to the even code."""
    import torch
    codes, scale = _nvfp4_quantize(x, input_scale)
    return pack_e2m1(codes).view(torch.float4_e2m1fn_x2), to_blocked(scale)


def encode_e2m1(values):
    """E2M1 codes (uint8 0..15) of values already in E2M1's range: nearest magnitude, ties to the even code."""
    import torch
    magnitude = values.abs().clamp(max=E2M1_MAX)
    table = constants(values.device)
    code = torch.bucketize(magnitude, table["bounds"].to(magnitude.dtype), right=False)
    code = code + torch.isin(magnitude, table["ties"].to(magnitude.dtype)).to(code.dtype)
    return (code | ((values < 0).to(code.dtype) << 3)).to(torch.uint8)


def decode_e2m1(packed):
    """Values of packed E2M1 bytes ([rows][columns / 2] uint8): [rows][columns] FP32."""
    import torch
    table = constants(packed.device)["table"]
    low, high = (packed & 15).long(), (packed >> 4).long()
    return torch.stack((table[low], table[high]), dim=-1).reshape(packed.shape[0], -1)


def pack_e2m1(codes):
    """Codes [rows][columns] into bytes [rows][columns / 2]: code 2i in the low nibble of byte i."""
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


def to_blocked(scales):
    """Block scales [rows][blocks] in the 128 x 4 tiled layout block-scaled cuBLASLt kernels read (zero padded)."""
    import torch
    rows, columns = scales.shape
    row_tiles, column_tiles = math.ceil(rows / 128), math.ceil(columns / 4)
    padded = torch.zeros(row_tiles * 128, column_tiles * 4, dtype=scales.dtype, device=scales.device)
    padded[:rows, :columns] = scales
    tiles = padded.view(row_tiles, 128, column_tiles, 4).permute(0, 2, 1, 3)
    return tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def from_blocked(blocked, rows, columns):
    """The inverse of to_blocked: [rows][blocks]."""
    row_tiles, column_tiles = math.ceil(rows / 128), math.ceil(columns / 4)
    tiles = blocked.view(-1, 32, 4, 4).transpose(1, 2).reshape(row_tiles, column_tiles, 128, 4).permute(0, 2, 1, 3)
    return tiles.reshape(row_tiles * 128, column_tiles * 4)[:rows, :columns]


# Draft-only re-encoding: the formats a stored matrix may be re-encoded to, and from which stored formats.
ENCODINGS = {"nvfp4": ("bf16", "fp8:channel", "fp8:tensor"), "fp8": ("bf16",)}


def stored_bytes(tensors, format):
    """The bytes a matrix's stored tensors take (what a pass multiplying it reads)."""
    names = ("weight", "scale", "global_scale") if format == "nvfp4" else ("weight", "scale")
    return sum(tensors[n].numel() * tensors[n].element_size() for n in names if n in tensors)


def release(device):
    """Torch's cached blocks nothing uses go back to the device (nothing happens on a host): the encoders' FP64 slices,
    a load's warm-up, a stored copy its holder dropped. Torch's allocator would otherwise keep them reserved and cut
    the next matrices out of them, which holds them for the engine's lifetime."""
    import torch
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def row_padding(encode, rows, columns):
    """The zero rows a 16-bit matrix of `rows` x `columns` takes so that `encode` holds it (fp8: rows up to a multiple
    of 16, where its columns are one already), or 0: its products are its own rows all the same (matmul's view), each
    the bits it has unpadded (an output row reads its weight row alone)."""
    if str(encode).split(":")[0] == "fp8" and rows % 16 and not columns % 16:
        return -rows % 16
    return 0


def encoding_problem(encode, rows, columns):
    """Why a matrix of `rows` x `columns` is not held re-encoded to `encode`, or None: fp8 multiplies through
    cuBLASLt, which takes rows and columns in multiples of 16; nvfp4 holds a block scale per 16 columns."""
    base = str(encode).split(":")[0]
    if base == "fp8" and (rows % 16 or columns % 16):
        return (f"fp8 multiplies through cuBLASLt, which takes rows and columns in multiples of 16, not "
                f"{rows} x {columns}")
    if base == "nvfp4" and columns % 16:
        return f"nvfp4 holds a block scale per 16 columns, not {columns} columns"
    return None


def reencode(tensors, format, encode, device=None):
    """A draft-only matrix's stored tensors re-encoded to `encode`: (tensors, format) as load() takes them.

    nvfp4: global scale g = FP32(6 * 448 / amax) over the matrix (1 for an all-zero one); per 16 values the E4M3 scale
    e4m3(amax(block) * g / 6) and E2M1 codes e2m1(v * g / scale), round to nearest even, saturating at 448 and 6,
    zero for a zero scale: nvfp4.py's quantize_row at g, code for code and byte for byte. fp8: per row the FP32 scale
    amax / 448 (1 for an all-zero row) and E4M3 codes e4m3(v / scale), the same rounding (fp8:channel). The stored
    values are taken exactly (FP64) and the encoders run on `device` (the weight's own unless given), a slice of rows
    at a time."""
    tensors, format = _encode(tensors, format, encode, device)
    release(tensors["weight"].device)   # after the encoders returned: their last slices have no holder any more
    return tensors, format


def _encode(tensors, format, encode, device):
    from crit_plugins.encodings import encode as encoded
    if encode not in ENCODINGS:
        raise ValueError(f"a draft-only matrix re-encodes to {', '.join(ENCODINGS)}, not {encode!r}")
    if format not in ENCODINGS[encode]:
        raise ValueError(f"a stored {format} matrix does not re-encode to {encode} "
                         f"(from {', '.join(ENCODINGS[encode])}: re-encoding only makes a matrix smaller)")
    return encoded(tensors, format, encode, device)
