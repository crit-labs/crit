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

A step that multiplies through this module can be captured in a CUDA graph: its tables (quantizers.constants) and its
shared buffers are on the device from the load on."""
import json
import math
from functools import partial

from crit_plugins.arithmetic import Arithmetic, Path, alike, compute, levels, one_row_a_call, pick
from crit_plugins.device import DECODE_ROWS, device_key
from crit_plugins.kernels import allows, order

from .int4 import INT4_FORMATS, repack_int4
from .quantizers import (MX_GROUP, _mx_input, constants, decode_e2m1, from_blocked, mx_values, nvfp4_row_scales,
                         nvfp4_values, own_scale_nvfp4_rows, process_kept, quantized_fp8_rows, quantized_nvfp4_rows,
                         to_blocked)

# The folder of the plugin whose plugin.json declares the crit kernels device_nvfp4 loads (decode-gemv, fixed-tile-gemm,
# mma-rows, pinned-gemm): quantized-projections' plugin.py sets it.
KERNEL_FOLDER = None

FORMATS = ("bf16", "fp8:channel", "fp8:tensor", "mxfp8", "nvfp4", "fp8:block", "awq", "gptq")
# fp8:block matrices' activations: E4M3 per this many inputs at amax / 448 (fp8-block-rows' declared quantizer), the
# FP8 block checkpoints' own activation granularity (their 128-wide weight blocks)
FP8_BLOCK_GROUP = 128
FP8_BLOCK_LAYOUTS = ("plain", "visit")   # an fp8:block matrix's codes as stored, or in the visit order (_fp8_block)
DECODES = ("prompt", "bf16")   # decode rows' activations: the prompt rows' (quantized like them), or 16-bit
# The most rows a decode call takes, by its kernel (Matrix.decode_rows), each row with the bits of the row alone.
TILE_ROWS = 64    # mma-rows' tile (its MAX_ROWS)
GEMV_ROWS = 16    # decode-gemv's GEMVs, fp8-block-rows' rows and the torch fallbacks
TRITON_ROWS = 8   # the Triton NVFP4 GEMV
# The fewest rows a prompt call computes: a shorter chunk is padded with zero rows, so the kernels that choose by the row
# count choose for it as for a longer prompt.
PROMPT_ROWS = GEMV_ROWS + 1


# Each row as the sum of two quantized ones, the second the first's error quantized again (mma-rows' pair acts): nearly
# BF16's precision on the format's own instruction, in both phases, so on the tile alone (gemm tile).
PAIRS = {"nvfp4": "nvfp4_pair", "fp8": "fp8_pair"}
ACTIVATIONS = ("nvfp4", "bf16", PAIRS["nvfp4"])
# FP8 matrices' prompt rows: W8A8, or W8A16 (the E4M3 weights exact in BF16), or pairs
FP8_ACTIVATIONS = ("fp8", "bf16", PAIRS["fp8"])


class Matrix:
    """A stored matrix on a device: its tensors by role, the kernels that took it when it loaded (_finish) and its
    paths ({phase: (crit_plugins.arithmetic.Path, ...)}), which say what a call of each phase runs, what it multiplies
    and in what order: matmul, the fused hooks, the activation forms, the facts and the exactness are all read off
    them."""
    out_rows = None          # a matrix padded with zero rows at load (row_padding): its own rows, which matmul returns
    group = perm = None      # an INT4 matrix's columns a scale, and its columns' stored order (act order)
    decode = prompt = "bf16"   # its DECODES and, weight only in NVFP4, its PROMPTS
    gemm = "provider"        # its prompt GEMM (GEMMS), as its shape and the kernels here allow
    gemv_takes = GEMV_ROWS   # the most rows a call of its GEMV or fallback takes
    native = triton = dot = None   # decode-gemv's module where its CUDA, Triton or dot GEMV takes the decode rows
    mma = mma_acts = None    # mma-rows' module where its tile takes them, with the activations' name there by phase
    gemv_rows = tile_rows = 0   # the most rows a decode call sends a GEMV before the tile, a prompt call the tile
    pinned = native_gemm = pin_rows = tiles = chunks = prompt_tile = runs = None   # what its prompt GEMM runs with
    copy = None              # the matrix a weight-only NVFP4 one's prompt rows multiply: its FP8 copy (load's
                             # prompt_copy), or itself as a W4A4 one (prompt nvfp4: the same codes)
    paths = None

    def __init__(self, format, rows, columns, tensors, activations="bf16"):
        self.format, self.rows, self.columns, self.tensors = format, rows, columns, tensors
        self.activations = activations   # the format's own (fp8, mxfp8, nvfp4), or bf16: weight only

    @property
    def operands(self):
        return operands(self.format, self.activations, self.decode, self.prompt, self.gemm == "tile")

    @property
    def path(self):
        """The decode rows' kernel for the facts (decode_paths), gemv_ before the tile's under gemv crossover."""
        return ("gemv_" if self.gemv_rows else "") + self.paths["decode"][-1].kernel

    @property
    def prompt_kernel(self):
        """The kernel of the prompt rows past tile_rows, for the facts (prompt_kernels)."""
        return self.paths["prompt"][-1].kernel


# A weight-only NVFP4 matrix's prompt arithmetics (PROMPTS): its values decoded to BF16 with FP32 sums or to FP16 with
# FP16 sums, or rounded to FP8 rows and multiplied with FP8 activation rows, or its codes as they are with NVFP4
# activation rows (W4A4, each row under an input scale of its own).
WEIGHT_ONLY = {"bf16": Arithmetic("bf16"), "fp16_acc": Arithmetic("fp16", sums="fp16"),
               "fp8": Arithmetic("fp8", weights="fp8_rows"), "nvfp4": Arithmetic("nvfp4")}


def operands(format, activations, decode="prompt", prompt="bf16", exact=False):
    """What a matrix stored in `format` multiplies in each phase: {phase: Arithmetic}, the order left to the path that
    takes the rows. activations: the format's own (fp8, mxfp8, nvfp4: W8A8 and W4A4), or any other name for 16-bit ones
    (weight only). decode: what decode rows multiply (DECODES). prompt: a weight-only NVFP4 matrix's prompt
    arithmetic (PROMPTS). exact: prompt rows multiply what the decode rows do (the prompt tile)."""
    own = format.split(":")[0]
    rows = Arithmetic(activations if activations in (own, PAIRS.get(own)) else "bf16")
    decoded = rows if decode == "prompt" else Arithmetic("bf16")
    if exact:
        rows = decoded
    elif own == "nvfp4" and activations != own:
        rows = WEIGHT_ONLY[prompt]
    return {"decode": decoded, "prompt": rows}


def _scalar(tensor, what):
    values = tensor.float().reshape(-1)
    if values.numel() != 1:
        raise ValueError(f"an nvfp4 matrix has one {what}, not {values.numel()}")
    return float(values[0])


PROMPTS = ("bf16", "fp16_acc", "fp8", "nvfp4")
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
GEMVS = ("auto", "mma", "fp4", "native", "triton", "crossover")
PROMPT_TILES = ("auto", 0, 64, 128, 192, 256)   # tile_rows: the most prompt rows a call sends through the tile
# tile_rows "auto": by a matrix's prompt arithmetic, the prompt rows the tile takes before its prompt path is the
# faster (measured on an RTX 5090 at 16 to 256 rows over 23 matrices of three models, 640 to 248320 rows: the tile
# reads the weights once, but its MMAs and decodes grow with the rows): weight-only prompts, whose prompt path decodes
# the matrix for a GEMM, up to 64 (the tile won there on every matrix, and at 96 on all but one); W4A4, W8A8 and BF16,
# whose prompt paths are cuBLASLt GEMMs on the stored or quantized values, none past the decode rows.
AUTO_TILES = {"weight_only": 64, "w4a4": 0, "w8a8": 0, "bf16": 0}

# Buffers every matrix on a device shares, declared by the plugin's memory(): the decoded rows of a prompt GEMM (a
# chunk of matrix rows at a time), mma-rows' quantized activations, and the partial sums and tile counters of
# decode-gemv's dot GEMV and of mma-rows' prompt tile.
# Calls run in stream order (a projection at a time), as a model's forward makes them. Each buffer is made at its
# first use, which is a matrix's load (it runs every path it takes once): a device whose matrices never decode a
# chunk of rows or pin a GEMM holds neither's workspace.
WORKSPACE_BYTES = 64 << 20
SCRATCH_BYTES = (TILE_ROWS * 32768 * 2 + 15) // 16 * 16 + TILE_ROWS * 4   # tile activations of up to 32768 columns
PARTIAL_BYTES = 64 << 20
COUNTERS = 1 << 14
GEMM_BYTES = 32 << 20      # the pinned prompt GEMMs' cuBLASLt workspace
BUFFER_BYTES = WORKSPACE_BYTES + SCRATCH_BYTES + PARTIAL_BYTES + 4 * COUNTERS + GEMM_BYTES
LANE_BYTES = 4 * COUNTERS  # a branch lane's own buffer (crit_plugins.branches): its calls' counters


def load(tensors, format, device=None, activations="nvfp4", prompt="bf16", gemm="provider", gemv="auto",
         decode="prompt", decode_rows=TILE_ROWS, tile_rows="auto", fp8_activations="fp8", mx_activations="bf16",
         fp8_block_layout="plain", prompt_copy=False):
    """A Matrix on `device` (the weight's own unless given) from a checkpoint's tensors by role, with the paths its rows
    take (Matrix.paths). By option:

    gemv (GEMVS), the decode rows' kernel. auto: FP8 matrices' 16-bit rows on decode-gemv's dot GEMV, every other
    matrix on mma-rows' tensor-core tile where that kernel is here and takes it (K a multiple of 32), quantized rows as
    codes on its FP4 and FP8 MMAs. fp4: as auto without the dot GEMV. mma: the tile in BF16 alone. crossover:
    decode-gemv's CUDA GEMV up to the measured crossover, the tile past it. native: the CUDA GEMV (weight-only NVFP4
    widths that are no multiple of 32 on the Triton one). triton: the Triton NVFP4 GEMV. A matrix the tile does not take
    goes as native; where no kernel is here, quantized rows go one a call through the prompt rows' GEMM and 16-bit ones
    through torch.
    decode_rows: the most rows of a decode call, 8 to TILE_ROWS, as far as the kernel takes so many (GEMV_ROWS or
    TRITON_ROWS off the tile). decode (DECODES): what they multiply, the prompt rows' activations or 16-bit ones.
    tile_rows (PROMPT_TILES): on the tile, the prompt calls it takes too, 64 rows a launch, where the prompt arithmetic
    is the tile's (all but weight-only NVFP4 prompts in fp16_acc or fp8) and the prompt GEMM is not one that keeps a
    prompt row's bits its own way.

    activations (ACTIVATIONS): an nvfp4 matrix's, nvfp4 for W4A4, nvfp4_pair or bf16 for weight only; `prompt`
    (PROMPTS) is then its prompt arithmetic: decoded to BF16 with FP32 sums, to FP16 with FP16 sums, or to FP8 rows against FP8 activation
    rows, or (nvfp4) as stored against NVFP4 activation rows, each under an input scale of its own, on the W4A4 GEMMs. prompt_copy: with fp8 prompts, the matrix's FP8 rows stay on the device beside its codes (a byte a value),
    and its prompt rows multiply them as an FP8 matrix's do, where they are else decoded at every call.
    fp8_activations (FP8_ACTIVATIONS), mx_activations (MX_ACTIVATIONS): the same choice for fp8 and mxfp8 ones.
    Pairs (PAIRS) are mma-rows' tiles alone: gemm tile and gemv fp4. A matrix those do not take (its width, or a device
    without the instruction) multiplies 16-bit activations.

    gemm (GEMMS), the prompt GEMM. provider: torch's (cuBLAS, cuBLASLt). native: crit's GEMMs accumulated in the tensor
    cores (_native_plan; 16-bit operands on fixed-tile-gemm's, K split). pinned: those GEMMs in one configuration a
    shape. pinned_cublaslt: cuBLASLt's with one algorithm a shape (_pin). fixed_tiles: fixed-tile-gemm's Triton GEMM for
    16-bit operands. tile (gemv mma or fp4): mma-rows' prompt tile with the decode rows' activations and order. auto:
    native or provider, as measured (_auto_gemm). Weight-only NVFP4 prompts take pinned, pinned_cublaslt and tile in
    bf16 alone.

    awq and gptq matrices (INT4_FORMATS) load into crit's INT4 rows (format int4_zp, _int4), weight only: decode rows on
    the tile or decode-gemv's INT4 GEMV, prompt rows on mma-rows' prompt tile."""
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
    asked = gemm
    if gemm == "auto":   # crit's prompt GEMM or the provider's, by what the sweep measured (_auto_gemm)
        stored = tensors["qweight" if format in INT4_FORMATS else "weight"]
        gemm = _auto_gemm(_auto_kind(format, activations, prompt, fp8_activations, mx_activations),
                          *_stored_shape(tensors, format), torch.device(device) if device is not None else stored.device)
    if not 8 <= decode_rows <= TILE_ROWS:
        raise ValueError(f"a decode call takes 8 to {TILE_ROWS} rows, not {decode_rows}")
    if gemv not in GEMVS:
        raise ValueError(f"decode rows go through {', '.join(GEMVS)}, not {gemv!r}")
    if tile_rows not in PROMPT_TILES:
        raise ValueError(f"tile_rows is one of {PROMPT_TILES}, not {tile_rows}")
    if fp8_activations not in FP8_ACTIVATIONS:
        raise ValueError(f"fp8 activations are {', '.join(FP8_ACTIVATIONS)}, not {fp8_activations!r}")
    if mx_activations not in MX_ACTIVATIONS:
        raise ValueError(f"mxfp8 activations are {', '.join(MX_ACTIVATIONS)}, not {mx_activations!r}")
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
    if format == "fp8:block":
        return _fp8_block(tensors, device, gemm, decode_rows, modules, fp8_block_layout)
    own = {"fp8": fp8_activations, "mxfp8": mx_activations, "nvfp4": activations}.get(format.split(":")[0], "bf16")
    if own in PAIRS.values():
        if gemm != "tile" or gemv != "fp4":
            raise ValueError(f"{own} activations run on mma-rows' tiles in both phases: prompt_gemm tile and gemv fp4, "
                             f"not {gemm} and {gemv}")
        own = own if _takes_pairs(modules["quantize"], format.split(":")[0], *_stored_shape(tensors, format),
                                  device) else "bf16"
    m = PLACED[format](tensors, format, device, own, prompt)
    m.modules = modules
    m.decode = decode if m.activations != "bf16" else "bf16"
    # fixed_tiles multiplies 16-bit operands; an INT4 matrix has crit's one prompt kernel
    if format not in INT4_FORMATS and not (gemm == "fixed_tiles" and m.activations in ("fp8", "nvfp4")):
        m.gemm = gemm
    if prompt_copy and format == "nvfp4" and m.activations == "bf16" and prompt == "fp8":
        m.copy = _fp8_copy(m, device, asked, decode_rows)
    elif format == "nvfp4" and m.activations == "bf16" and prompt == "nvfp4":
        m.copy = _w4a4(m, tensors["global_scale"], device, asked, decode_rows)
    return _finish(m, device, gemv, decode_rows, tile_rows)


def _takes_pairs(module, weights, rows, columns, device):
    """Whether mma-rows' pair tiles take a rows x columns matrix on `device`."""
    acts = PAIRS[weights]
    return module is not None and acts in module.ACTS and columns % module.CODE_STEPS[acts] == 0 and \
        module.eligible(rows, columns) and module.scratch_bytes(TILE_ROWS, columns, acts) <= SCRATCH_BYTES and \
        module.pair_mma(weights, device)


def _fp8_copy(m, device, gemm, decode_rows):
    """A weight-only NVFP4 matrix's FP8 rows (device_nvfp4.decode_fp8, the values a prompt call decodes a chunk at a
    time) as an FP8 matrix of its own, whose prompt GEMM the matrix's prompt rows take; no decode row reads it."""
    import torch
    from . import device_nvfp4
    t, weight = m.tensors, torch.empty(m.rows, m.columns, dtype=torch.float8_e4m3fn, device=device)
    device_nvfp4.decode_fp8(t["codes"], t["scale"], t["fp8_factor"], weight, m.modules["rows"])
    return load({"weight": weight, "scale": t["row_scale"]}, "fp8:channel", device, gemm=gemm, gemv="native",
                decode_rows=decode_rows, tile_rows=0)


def _w4a4(m, global_scale, device, gemm, decode_rows):
    """A weight-only NVFP4 matrix as a W4A4 one over the same codes, whose prompt GEMM its prompt rows take
    (_own_scale_rows): its input scale is 1, each row bringing its own; it holds its block scales once more, in the
    tiled layout."""
    import torch
    t = m.tensors
    return load({"weight": t["codes"], "scale": t["scale"], "global_scale": global_scale,
                 "input_scale": torch.ones(1)}, "nvfp4", device, activations="nvfp4", gemm=gemm, gemv="native",
                decode_rows=decode_rows, tile_rows=0)


def _bf16(tensors, format, device, activations, prompt):
    import torch
    w = tensors["weight"].to(device=device, dtype=torch.bfloat16).contiguous()
    return Matrix(format, w.shape[0], w.shape[1], {"weight": w})


def _mxfp8(tensors, format, device, activations, prompt):
    import torch
    w = tensors["weight"].to(device).view(torch.float8_e4m3fn).contiguous()
    exponents = tensors["scale"].to(device).view(torch.uint8).contiguous()
    if w.shape[1] % 32 or tuple(exponents.shape) != (w.shape[0], w.shape[1] // 32):
        raise ValueError(f"an mxfp8 matrix of {w.shape[0]} x {w.shape[1]} has {w.shape[0]} x {w.shape[1] // 32} "
                         f"E8M0 scales (and a multiple of 32 columns), not {tuple(exponents.shape)}")
    return Matrix(format, w.shape[0], w.shape[1], {"weight": w, "scale": exponents}, activations)


def _fp8(tensors, format, device, activations, prompt):
    import torch
    w = tensors["weight"].to(device).view(torch.float8_e4m3fn).contiguous()
    scale = tensors["scale"].to(device=device, dtype=torch.float32).reshape(-1)
    if format == "fp8:channel" and scale.numel() != w.shape[0]:
        raise ValueError(f"an fp8:channel matrix has one scale per output row ({w.shape[0]}), not {scale.numel()}")
    if format == "fp8:tensor" and scale.numel() != 1:
        raise ValueError("an fp8:tensor matrix has one scale")
    if w.shape[0] % 16 or w.shape[1] % 16:
        raise ValueError(f"an fp8 matrix multiplies through cuBLASLt, which takes rows and columns in multiples of "
                         f"16, not {w.shape[0]} x {w.shape[1]}")
    return Matrix(format, w.shape[0], w.shape[1], {"weight": w, "scale": scale.expand(w.shape[0]).contiguous()},
                  activations)


def _nvfp4(tensors, format, device, activations, prompt):
    import torch
    from . import device_nvfp4
    codes = tensors["weight"].to(device).view(torch.uint8).contiguous()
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
        m = Matrix(format, rows, columns, found)
        m.prompt = prompt
        return m
    if activations == PAIRS["nvfp4"]:   # each row brings its scale; the codes are read with blocked scales
        return Matrix(format, rows, columns, {"codes": codes, "scale": to_blocked(scales), "inverse": inverse},
                      activations)
    if "input_scale" not in tensors:
        raise ValueError("an nvfp4 matrix with nvfp4 activations needs the activations' input_scale")
    # W4A4: the codes as cuBLASLt reads them, the block scales once in its tiled layout (the decode GEMV reads that
    # layout too), the inverse global scales [1][rows] for the prompt rows' epilogue and [rows] for the GEMV.
    found = {"weight": codes.view(torch.float4_e2m1fn_x2), "codes": codes, "scale": to_blocked(scales),
             "inverse": inverse[None, :], "inverse_rows": inverse,
             "input_scale": _scalar(tensors["input_scale"], "input scale")}
    found["input_rcp"] = torch.tensor(1.0 / found["input_scale"], dtype=torch.float32, device=device)
    found["inverse_input"] = (inverse / found["input_scale"]).contiguous()   # the native GEMV's epilogue factor
    m = Matrix(format, rows, columns, found, activations)
    m.runs = _runs(found, rows, columns, device)
    return m


def _fp8_block(tensors, device, gemm, decode_rows, modules, layout="plain"):
    """An fp8:block matrix (FP8 in b0 x b1 blocks of FP32 scales) stored as is, on crit's fp8-block-rows: W8A8
    against activations quantized per FP8_BLOCK_GROUP inputs by its declared quantizer (amax / 448). Decode rows (up
    to decode_rows, 8 a job) on its declared rows; prompt rows on its declared staged GEMM (gemm-staged: the same
    order, so a prompt row has the bits of the row decoded), or, with prompt_gemm native (and auto), its tensor-core
    GEMM (gemm-native-blocks: faster, its order following the call, so prompt_gemm pinned takes the staged one). The job
    tables are made here, so a captured call copies nothing from the host. layout (FP8_BLOCK_LAYOUTS): plain, the codes
    as stored; visit, each row's blocks of 32 stored once at load in the kernel core's visit order, which the rows and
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
    native = gemm == "native"
    visit = layout == "visit" and not native
    if visit:
        w = module.to_visit_weights(w)
    table = module.matrix_table([(w, scale, b0, b1, 1.0, module.VISIT if visit else module.PLAIN)])
    m = Matrix("fp8:block", rows, columns, {"weight": w, "scale": scale, "table": table, "block": (b0, b1)}, "fp8")
    m.layout = "visit" if visit else "plain"
    m.fb, m.modules, m.decode, m.decode_rows = module, modules, "prompt", min(decode_rows, GEMV_ROWS)
    m.row_jobs = {n: module.row_jobs([(0, list(range(a, min(a + 8, n))), list(range(a, min(a + 8, n))))
                                      for a in range(0, n, 8)], device) for n in range(1, m.decode_rows + 1)}
    m.gemm = "native" if native else "staged"
    structure = "gemm-native-blocks" if native else "gemm-staged"
    run = partial(_fp8_block_matmul, prompt=True)
    _take(m, (_path(m, "decode", "fp8-block-rows rows", partial(_fp8_block_matmul, prompt=False), m.decode_rows,
                    **order("fp8-block-rows", "rows")),),
          (_path(m, "prompt", f"fp8-block-rows {structure}", run, **order("fp8-block-rows", structure)),))
    if device.type == "cuda":   # every launch once, at load: nothing compiles or allocates first inside a capture
        x = torch.zeros(m.decode_rows + 1, columns, dtype=torch.bfloat16, device=device)
        for n, prompt in ((1, False), (m.decode_rows, False), (m.decode_rows + 1, True)):
            _fp8_block_matmul(x[:n], m, None, prompt)
    return m


def _fp8_block_matmul(x, m, out_dtype, prompt):
    """y = x W^T of an fp8:block matrix: the rows quantized per FP8_BLOCK_GROUP, then its decode rows or prompt GEMM
    (the staged GEMM's activations in its visit order: the same codes and scales, each token's blocks of a visit one
    contiguous piece; on an RTX 5090 at 2,048 tokens 1.20x and 1.41x the plain order's speed on 5120 x 2560 and
    12288 x 5120, the GEMM's default tiles)."""
    import torch
    from crit_plugins.device import prompt_job
    fb, table = m.fb, m.tensors["table"]
    n = x.shape[0]
    staged = prompt and m.gemm == "staged"
    codes, scales = fb.quantize(x if x.dtype in (torch.float32, torch.bfloat16) else x.float(), FP8_BLOCK_GROUP,
                                fb.AMAX, order=fb.VISIT if staged else fb.PLAIN)
    if not prompt:
        out = torch.empty(n, m.rows, dtype=torch.float32, device=x.device)
        fb.rows(table, m.row_jobs[n], m.rows, codes, scales, FP8_BLOCK_GROUP, out)
    else:
        job = prompt_job(x.device, n)
        if m.gemm == "native":
            dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16
            out = torch.empty(n, m.rows, dtype=dtype, device=x.device)
            fb.gemm_native(table, job, m.rows, n, codes, scales, FP8_BLOCK_GROUP, out, mx=False)
        else:
            out = torch.empty(n, m.rows, dtype=torch.float32, device=x.device)
            fb.gemm_staged(table, job, m.rows, n, codes, scales, FP8_BLOCK_GROUP, out, order=fb.VISIT)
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


def _finish(m, device, gemv, decode_rows, tile_rows):
    """The matrix with the kernels that take it, asked in order of preference (`gemv` for its decode rows, its gemm for
    its prompt rows), the most rows a decode call takes (decode_rows: its kernel's, at most the option), its paths, and
    every launch those can make run once."""
    _gemvs(m, device, gemv)
    # auto: FP8's 16-bit decode rows on the dot GEMV, one kernel for every decode row
    dot = gemv == "auto" and m.format.startswith("fp8") and m.operands["decode"].activations == "bf16" and \
        _dot_plan(m, device)
    if gemv in ("auto", "mma", "fp4", "crossover") and not dot:
        _tile_plan(m, device, tile_rows, codes=gemv != "mma")
    m.decode_rows = min(m.gemv_takes if m.mma is None else TILE_ROWS, decode_rows)
    if gemv == "crossover":
        rows = _crossover(m, device)
        # Core makes decode calls of up to DECODE_ROWS rows, so past a lower crossover a row's kernel, and with it its
        # bits, would follow the rows beside it: for an engine that asks nothing of its decode rows' bits
        m.gemv_rows = rows if rows >= DECODE_ROWS or allows("decode", "repeatable") else 0
    if m.gemm == "tile" and getattr(m.mma, "mm_prompt", None) is None:
        m.gemm = "provider"   # no decode tile for this matrix, or a kernel without the prompt tile
    if m.gemm == "pinned_cublaslt":
        m.pinned = _pin(m, device)
    elif m.gemm in ("native", "pinned"):
        m.native_gemm = _native_plan(m, device)
        m.pin_rows = PIN_ROWS if m.gemm == "pinned" else None
        m.chunks = _fp8_chunks(m, device) if m.gemm == "native" and m.prompt == "fp8" and m.copy is None else None
    if m.format == "int4_zp":
        _int4_prompt_plan(m, device)
    prompt = _prompt_paths(m)
    _take(m, _decode_paths(m, prompt[-1]), prompt)
    if device.type == "cuda":
        _warm_triton(m)
        _warm_paths(m)
    return m


def _gemvs(m, device, gemv):
    """decode-gemv's GEMV for the decode rows the tile does not take: its CUDA one (m.native: of an FP8 or MXFP8 matrix
    whatever `gemv` says, else unless it says triton, for K a multiple of 8 in BF16, of 32 in NVFP4 and in an INT4
    group), or of a weight-only NVFP4 matrix the Triton one."""
    from . import device_nvfp4
    past = {"bf16": m.columns % 8, "nvfp4": m.columns % 32, "int4_zp": (m.group or 0) % 32}.get(m.format)
    if past is None or (past == 0 and gemv != "triton"):
        m.native = device_nvfp4.native(device)
    if m.native is None and m.format == "nvfp4" and m.activations == "bf16":
        m.triton = device_nvfp4.triton(device)
        m.gemv_takes = GEMV_ROWS if m.triton is None else TRITON_ROWS


def _take(m, decode, prompt):
    """The matrix with its paths, and what follows from them: the most rows of a decode call whose rows keep the bits of
    the row alone (call_rows), of a call in either phase (invariant_rows: past a decode call where the tile takes
    short prompt calls with the decode rows' arithmetic), and the level of each phase's rows (levels)."""
    m.paths = {"decode": tuple(_as_given(path, m) for path in decode),
               "prompt": tuple(_as_given(path, m) for path in prompt)}
    m.call_rows = m.invariant_rows = alike(decode, m.decode_rows)
    if m.tile_rows and not m.gemv_rows and prompt[0].arithmetic == decode[-1].arithmetic:
        m.invariant_rows = max(m.call_rows, m.tile_rows)
    m.levels = levels(m.paths, m.call_rows)


def _path(m, phase, kernel, run, rows=None, form=None, **how):
    """A Path of the matrix for the phase's rows, multiplying what the phase does in the order `how` names."""
    return Path(kernel, m.operands[phase]._replace(**how), run, rows, form)


def _decode_paths(m, prompt):
    """The decode rows' paths: mma-rows' tile, with a GEMV before it for the short calls gemv crossover gives one; a
    GEMV alone where the tile does not take the matrix."""
    tile = () if m.mma is None else (_tile_path(m, "decode", m.decode_rows),)
    return tile if tile and not m.gemv_rows else (_gemv_path(m, prompt), *tile)


def _gemv_path(m, prompt):
    """The GEMV of the decode rows off the tile. Without a kernel, 16-bit rows go through torch one at a time, and
    quantized ones one a call through the prompt rows' GEMM (`prompt`, their path at any length)."""
    way = partial(_path, m, "decode", rows=m.gemv_rows or m.decode_rows)
    if m.dot is not None:
        return way("dot", _dot_rows, **order("decode-gemv", "gemv-triton", "dot", *m.dot_plan))
    if m.native is not None:
        return way("gemv", GEMV_RUNS[m.format], **order("decode-gemv", "gemv-cuda"))
    if m.triton is not None:
        return way("triton", GEMV_RUNS[m.format], **order("decode-gemv", "gemv-triton"))
    if m.operands["decode"].activations in ("fp8", "nvfp4"):
        return one_row_a_call(prompt, "cublaslt")
    return way("torch", GEMV_RUNS[m.format], order=("torch", "decode"))


# mma-rows' activations -> its decode tile's structure for them, and the path's name in the facts
TILES = {"nvfp4_mma": ("fp4-tile", "mma_fp4"), "fp8_mma": ("fp8-tile", "mma_fp8"),
         "nvfp4_pair": ("fp4-tile", "mma_fp4_pair"), "fp8_pair": ("fp4-tile", "mma_fp8_pair")}
TILE_KERNELS = ("mma", *(kernel for _, kernel in TILES.values()))


def _tile_path(m, phase, rows):
    acts = m.mma_acts[phase]
    structure, kernel = TILES.get(acts, ("decode-tile", "mma"))
    return _path(m, phase, kernel, partial(_tile, phase=phase), rows, _form(m, acts),
                 **order("mma-rows", structure, m.splits))


def _prompt_paths(m):
    """The prompt rows' paths: the tile for calls of up to tile_rows rows, then the matrix's prompt GEMM."""
    return ((_tile_path(m, "prompt", m.tile_rows),) if m.tile_rows else ()) + (_prompt_gemm(m),)


def _prompt_gemm(m):
    """The path of prompt calls of any length: the matrix's prompt GEMM (GEMMS), by what its rows multiply."""
    way = partial(_path, m, "prompt")
    rows = m.operands["prompt"]
    if m.copy is not None:   # the copy's GEMM, over the copy
        path = m.copy.paths["prompt"][-1]
        return path._replace(arithmetic=path.arithmetic._replace(weights=rows.weights),
                             run=partial(_own_scale_rows if m.prompt == "nvfp4" else _copy_rows, path.run))
    if m.format == "int4_zp":
        if m.prompt_tile is None:
            return way("torch", _int4_prompt_values)
        return way("mma-rows prompt-tile", _int4_prompt_tile, **order("mma-rows", "prompt-tile", m.prompt_tile[1]))
    if m.gemm == "tile":
        acts = m.mma_acts["decode"]
        structure = "fp4-prompt-tile" if TILES.get(acts, ("",))[0] == "fp4-tile" else "prompt-tile"
        return way(f"mma-rows {structure}", _prompt_tile, form=_form(m, acts), **order("mma-rows", structure, m.splits))
    if m.native_gemm is not None:
        kernel = NATIVE_KERNELS[m.native_gemm["kind"]]
        form = NATIVE_FORM if m.native_gemm["kind"] == "fp8_rows" else None
        if m.pin_rows:   # one configuration a shape, launched as for so many rows whatever the call's
            return way(kernel + " pinned", _native_rows, m.pin_rows, form, order=(kernel, "as for", m.pin_rows))
        return way(kernel, _native_rows, form=form)
    if rows.sums == "fp16":
        return way("provider", _fp16_rows)
    if rows.weights == "fp8_rows":
        return way("provider", _fp8_provider_rows) if m.chunks is None else \
            way("fp8-block-rows gemm-native-channel", _fp8_native_rows)
    if rows.activations in ("bf16", "mxfp8"):
        return _sixteen_bit_gemm(m, way)
    fp8 = rows.activations == "fp8"
    if m.pinned is not None:
        return way("pinned-gemm", _pinned_rows, **order("pinned-gemm", "lt-fp8" if fp8 else "lt-block"))
    provider = way("provider", _scaled_fp8 if fp8 else _scaled_nvfp4)
    # pinned: a matrix whose GEMM is not here still keeps each prompt row's bits its own
    return one_row_a_call(provider, "provider, one row a call") if m.gemm.startswith("pinned") else provider


def _copy_rows(run, x, m, out_dtype):
    return run(x, m.copy, out_dtype)


def _own_scale_rows(run, x, m, out_dtype):
    """Prompt rows in NVFP4, each under an input scale of its own (quantizers.nvfp4_row_scales), through the matrix's W4A4
    GEMM: on crit's, the rows quantized with their scales in one kernel and those in the GEMM's epilogue; else (`run`)
    rows divided by them before it and its products multiplied by them after."""
    import torch
    from crit_plugins.device import prompt_job
    w, module = m.copy, m.modules["quantize"]
    p, tokens = w.native_gemm, x.shape[0]
    if p is None or not p["tiled"] or not getattr(p["module"], "NATIVE_ROW_SCALES", False) or \
            (p["rows_inverse"] and p["columns"] is None) or not hasattr(module, "quantize_nvfp4_rows") or \
            x.dtype != torch.bfloat16:
        scale = nvfp4_row_scales(x)[:, None]
        return _out(run(x.float() / scale, w, torch.float32) * scale, out_dtype)
    codes, blocked, row_scale = own_scale_nvfp4_rows(x, module)
    direct = out_dtype in (None, torch.bfloat16) and getattr(p["module"], "NATIVE_BF16_OUT", False)
    out = torch.empty(tokens, m.rows, dtype=torch.bfloat16 if direct else torch.float32, device=x.device)
    p["module"].gemm_native(p["table"], prompt_job(x.device, tokens), m.rows, tokens, codes, blocked, 1.0, out,
                            int4=False, col_scale=p["columns"], tiled=p["tiled"], row_scale=row_scale)
    return out if direct else _out(out, out_dtype)


def _sixteen_bit_gemm(m, way):
    """The prompt GEMM of a matrix that multiplies 16-bit values, a BF16 one's as stored or another's decoded a chunk of
    rows at a time (_sixteen_bit_rows): fixed-tile-gemm's under native (its CUDA GEMM with K split, the order following
    the call), pinned (without the split) and fixed_tiles (its Triton GEMM), pinned-gemm's, or the provider's. Where the
    kernel is not here, a prompt GEMM that keeps a row's bits its own multiplies one row at a time."""
    structure = {"native": "cuda-mm-split", "pinned": "cuda-mm", "fixed_tiles": "mm"}.get(m.gemm)
    if structure is not None and m.modules["tiles"] is not None:
        m.tiles = {"split": m.gemm == "native", "cuda": m.gemm != "fixed_tiles"}
        kernel, multiply, how = "fixed-tile-gemm", _tiles_gemm, order("fixed-tile-gemm", structure)
    elif m.gemm in ("pinned", "fixed_tiles"):
        kernel, multiply, how = "torch, one row a call", _row_gemm, {"order": ("torch", "one row a call")}
    elif m.pinned is not None:
        kernel, multiply, how = "pinned-gemm", _pinned_gemm, order("pinned-gemm", "lt-dense")
    elif m.gemm == "pinned_cublaslt":
        kernel, multiply, how = "provider, one row a call", _row_gemm, {"order": ("torch", "one row a call")}
    else:
        kernel, multiply, how = "provider", _bf16_gemm, {}
    return way(kernel, partial(_sixteen_bit_rows, multiply=multiply), **how)


def _as_given(path, m):
    """`path` over the rows as the slot's caller gives them: an INT4 matrix's put in its stored order (act order), MXFP8
    activations made their values (an E4M3 code times a power of two: exact in BF16) but for the native GEMM, which
    quantizes them itself (the same codes)."""
    if m.perm is not None:
        return path._replace(run=partial(_in_stored_order, path.run))
    if path.arithmetic.activations == "mxfp8" and path.run is not _native_rows:
        return path._replace(run=partial(_as_values, path.run))
    return path


def _in_stored_order(run, x, m, out_dtype, **hook):
    return run(x.index_select(1, m.perm), m, out_dtype, **hook)


def _as_values(run, x, m, out_dtype, **hook):
    return run(mx_values(x, m.modules["fp8_native"]), m, out_dtype, **hook)


# The Triton launches warmed in this process, by what selects their compiled specialization.
_WARMED = set()


def _warm_triton(m):
    """The Triton kernels this matrix's calls can reach, each run once (here, at load) per specialization class the
    calls will meet, so no request JIT-compiles one (and a captured chunk or round can hold them): the fixed-tile
    prompt GEMM over the widths it multiplies (the matrix's chunks, or the matrix), for each tile it picks and row
    counts divisible by 16 or not, into FP32 and the activations' dtype; the Triton GEMV at each row count it takes
    (its tile autotuned per shape). The prompt decoders are compiled with the matrix's own paths (_warm_paths);
    mma-rows and decode-gemv's CUDA GEMVs are compiled ahead of time, cuBLASLt picks its kernels without compiling."""
    import torch
    from . import device_nvfp4
    if m.tiles is not None:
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
                    key = ("mm", width, m.columns, rows % 16 == 0, big, out, dtype, *m.tiles.values(), rows <= 32,
                           rows <= 96)
                    if key in _WARMED:
                        continue
                    dense = weight if weight is not None else space[:width * m.columns].view(width, m.columns)
                    x = torch.zeros(rows, m.columns, dtype=dtype, device=dense.device)
                    _tiles_gemm(x, dense, out, m)
                    _WARMED.add(key)
    if m.triton is not None:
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
    """Every call path of the matrix run once at load on zero activations: decode rows at every count a GEMV takes and at
    the longer ones of the tile, the tile's prompt counts, and the prompt route over WARM_ROWS, into its default output
    and FP32, so a request meets no first use (a Triton compile, cuBLAS/cuBLASLt picking and loading a kernel for a
    shape, a CUDA module loaded on its first launch). Matrices of the same shape and arithmetic warm once."""
    import torch
    key = (m.format, m.rows, m.columns, m.decode_rows, tuple((a, b) for a, b, _ in m.runs or ()),
           *((phase, path.kernel, path.arithmetic, path.rows) for phase, paths in m.paths.items() for path in paths))
    if ("paths",) + key in _WARMED:
        return
    device = next(t.device for t in m.tensors.values() if isinstance(t, torch.Tensor))
    longer = (PROMPT_ROWS, 32, 33, 48, 64)
    calls = [(rows, False) for rows in range(1, m.decode_rows + 1) if rows <= GEMV_ROWS or rows in longer]
    calls += [(rows, True) for rows in longer if rows <= m.tile_rows]
    calls += [(rows, True) for rows in WARM_ROWS if rows > m.tile_rows]
    x = torch.zeros(max(rows for rows, _ in calls), m.columns, dtype=torch.bfloat16, device=device)
    for rows, prompt in calls:
        for out in (None, torch.float32):
            matmul(x[:rows], m, out, prompt=prompt)
    _WARMED.add(("paths",) + key)


# The activations whose rows mma-rows multiplies as codes, on the instruction for them where the device has it: the
# same quantized rows as the BF16 tile's, in a sum's order of their own (mma-rows' ACTS, TILES).
CODES = {"nvfp4": ("nvfp4_mma", "fp4_mma"), "fp8_rows": ("fp8_mma", "fp8_mma")}


def _tile_plan(m, device, tile_rows, codes):
    """mma-rows for the decode rows (and the prompt rows up to tile_rows where the prompt arithmetic is the tile's),
    where the kernel is here and takes the matrix: FP32 sums of the prompt rows' quantized activations (decode prompt)
    or 16-bit ones, every value exact in BF16, in the matrix's own order (m.splits: mma-rows' order_splits). With
    `codes` quantized rows go as codes on the FP4 MMA (W4A4; K a multiple of 128) or the FP8 MMA (W8A8) where the device
    has it: CODES. Prompt rows that keep their decode rows' bits (gemm tile) hold W8A8 to the BF16 tile, whose sums its
    prompt tile has."""
    module = m.modules["quantize"]
    if module is None or not module.eligible(m.rows, m.columns):
        return
    weights = m.format.split(":")[0]   # mma-rows' names
    if weights == "int4_zp" and (m.group % 32 or m.columns % m.group):
        return
    pair = m.activations in PAIRS.values()
    prompt = m.activations if pair else \
        {"fp8": "fp8_rows", "nvfp4": "nvfp4"}.get(m.activations, "bf16")   # MXFP8's own are 16-bit values here
    decode = prompt if m.decode == "prompt" else "bf16"
    if codes and decode in CODES and (decode == "nvfp4" and m.columns % module.FP4_STEP == 0 or
                                      decode == "fp8_rows" and m.gemm != "tile"):
        acts, there = CODES[decode]
        decode = acts if getattr(module, there)(device) else decode
    if prompt != "bf16" and max(module.scratch_bytes(TILE_ROWS, m.columns, acts) for acts in (prompt, decode)) \
            > SCRATCH_BYTES:
        return
    m.mma, m.mma_weights = module, weights
    m.splits = module.order_splits(m.rows, m.columns, weights, decode)
    m.mma_acts = {"decode": decode, "prompt": decode if decode in TILES else prompt}
    if tile_rows == "auto":
        tile_rows = AUTO_TILES["bf16" if weights == "bf16" else {"fp8_rows": "w8a8", "nvfp4": "w4a4"}.get(
            prompt, "weight_only")]
    own_way = m.gemm in ("fixed_tiles", "pinned", "pinned_cublaslt", "tile") or m.prompt != "bf16" or \
        weights == "int4_zp"
    m.tile_rows = 0 if own_way else tile_rows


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
    if m.mma is None or m.native is None or m.mma_acts["decode"] != "bf16":
        return 0
    key = {"weights": TILE_WEIGHTS[m.mma_weights], "N": m.rows, "K": m.columns}
    gemv = _times(_report("decode-gemv"), GEMV_STRUCTURE, key, device)
    tile = _times(_report("mma-rows"), "decode-tile", key, device)
    from crit_kernels import select
    return select.crossover(gemv, tile, min(m.decode_rows, GEMV_ROWS))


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
    m.dot, m.dot_plan, m.gemv_takes = module, (bn, bk, warps, split), min(m.gemv_takes, module.DOT_ROWS)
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
    if m.activations in ("bf16", "mxfp8"):   # decoded to 16-bit values a chunk of rows at a time
        return {n1 - n0: get("bf16:fp32", n1 - n0) for n0, n1 in row_chunks(m)}
    if m.format.startswith("fp8"):   # cuBLASLt lists no split-K-free algorithm with row scales: they go after
        return {"fp32": get("fp8e4m3:fp32", m.rows, (t["weight"], None))}
    if m.runs is None:
        return {"whole": get("nvfp4:fp32", m.rows, (t["weight"], t["scale"]))}
    return {(n0, out): get("nvfp4:" + out, n1 - n0, (t["run_weights"][n0], t["run_scales"][n0]))
            for n0, n1, _ in m.runs for out in ("bf16", "fp32")}


def _native_kind(m):
    """Which native prompt GEMM a matrix's prompt rows take with gemm native, its key in NATIVE_KERNELS: fp8_rows (W8A8
    FP8 matrices, each activation row in E4M3 by its own scale as the provider path quantizes it: fp8-block-rows'
    generic path, the 32-element block sums of e4m3 MMAs times both scales on the CUDA cores), mx (MXFP8 matrices with
    MXFP8 activations: fp8-block-rows' block-scaled kind::mxf8f6f4 MMAs on sm_120a), nvfp4 (W4A4 NVFP4 matrices:
    int-block-experts' block-scaled kind::mxf4nvf4 MMAs), or None (the matrix's other prompt paths)."""
    return {"fp8": "fp8_rows", "mxfp8": "mx", "nvfp4": "nvfp4"}.get(m.activations)


NATIVE_KERNELS = {"fp8_rows": "fp8-block-rows gemm-native", "mx": "fp8-block-rows gemm-native",
                  "nvfp4": "int-block-experts gemm-native"}


def _native_plan(m, device):
    """The matrix's native prompt GEMM (gemm native, _native_kind), or None where its kernel is not here or does not
    take the matrix (the provider path then serves, the same arithmetic in cuBLASLt's order): {kind, module, table
    (the kernel's matrix table, holding the tensors' pointers: the matrix keeps them), ...}. Not the declared order
    and not row invariant: the tensor cores sum a CTA tile's blocks in their own order, which the tuning and the
    prompt's length choose. W4A4's E4M3 block scales are read row major, which the matrix keeps tiled (for cuBLASLt
    and the decode kernels): each call copies them into the shared workspace first (an eighth of the codes' bytes), so
    matrices whose scales outgrow it keep the provider path; a build with NATIVE_TILED_SCALES reads both scales tiled
    instead (no copy), and with NATIVE_COLUMN_SCALES takes stacked matrices' inverse global scales as column scales."""
    import torch
    kind, t = _native_kind(m), m.tensors
    module = m.modules["fp4_native" if kind == "nvfp4" else "fp8_native"] if kind else None
    if module is None or m.columns % (64 if kind == "nvfp4" else 32):
        return None
    if kind == "fp8_rows":
        scales = t["scale"].reshape(m.rows, 1).contiguous()
        table = module.matrix_table([(t["weight"].view(torch.uint8), scales, 1, m.columns, 1.0)], device)
        return {"kind": kind, "module": module, "table": table, "keep": scales, "mx": False}
    if kind == "mx":
        table = module.matrix_table([(t["weight"].view(torch.uint8), t["scale"], 1, MX_GROUP, 1.0)], device)
        return {"kind": kind, "module": module, "table": table, "mx": m.columns % 128 == 0}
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
        return {"kind": kind, "module": module, "table": table, "mx": True, "rows_inverse": not one,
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
    return {"kind": kind, "module": module, "table": table, "permuted": tiled, "target": target,
            "mx": True, "rows_inverse": not one, "tiled": 0, "columns": None}


def _native_rows(x, m, out_dtype):
    """Prompt rows through the matrix's native GEMM (_native_plan) into FP32, then out_dtype (BF16 by default): FP8
    rows quantized by the provider path's quantizer (each row in E4M3 by its own scale), MXFP8 rows by fp8-block-rows'
    MXFP8 quantizer (group 32), NVFP4 rows by mma-rows' quantizer at the input scale (the decode rows'); each row's global
    scale (1 / its matrix's, stacked matrices' own) on the FP32 sums. Pinned, every launch is configured as for pin_rows
    rows, the most a call then takes (its path's rows)."""
    import torch
    from crit_plugins.device import prompt_job
    p, t = m.native_gemm, m.tensors
    tokens = x.shape[0]
    bound = m.pin_rows or tokens   # the launch's token bound: the configuration's lookup and the grid
    # BF16 out straight from the GEMM's epilogue (the FP32 sums rounded once, no cast after) where the build has it
    # and nothing multiplies the sums after (stacked W4A4 matrices' own inverse global scales do)
    direct = (out_dtype in (None, torch.bfloat16) and getattr(p["module"], "NATIVE_BF16_OUT", False)
              and (not p.get("rows_inverse") or p.get("columns") is not None))
    out = torch.empty(tokens, m.rows, dtype=torch.bfloat16 if direct else torch.float32, device=x.device)
    job = prompt_job(x.device, tokens)
    if p["kind"] == "fp8_rows":
        from crit_plugins.quantized import carried
        found = carried(x, NATIVE_FORM)   # from the kernel that made the rows (activation_form), or quantized here
        q, row_scale = quantized_fp8_rows(x, m.modules["quantize"]) if found is None else found
        p["module"].gemm_native(p["table"], job, m.rows, bound, q.view(torch.uint8), row_scale.reshape(tokens, 1),
                                m.columns, out, mx=False)
    elif p["kind"] == "mx":
        codes, scales = p["module"].quantize(_mx_input(x), MX_GROUP, p["module"].MX)
        p["module"].gemm_native(p["table"], job, m.rows, bound, codes, scales, MX_GROUP, out, mx=p["mx"])
    else:
        # The decode rows' and the provider path's NVFP4 activations (mma-rows' quantizer, nvfp4_rows' bits; the
        # kernel's own quantize_nvfp4 rounds some blocks to other codes), their scales in the tiled layout.
        codes, blocked = quantized_nvfp4_rows(x, t["input_scale"], m.modules["quantize"])
        if p["tiled"]:   # read tiled by the kernel, with the matrix's own tiled scales
            p["module"].gemm_native(p["table"], job, m.rows, bound, codes.view(torch.uint8), blocked.view(torch.uint8),
                                    t["input_scale"], out, int4=False, col_scale=p["columns"], tiled=p["tiled"])
        else:            # an older build: both scales row major (the matrix's copied into the workspace a call)
            p["target"].copy_(p["permuted"])
            tiles, blocks = math.ceil(tokens / 128), m.columns // 16
            scales = blocked.view(torch.uint8).view(tiles, blocks // 4, 32, 4, 4).permute(0, 3, 2, 1, 4) \
                .reshape(tiles * 128, blocks)[:tokens]
            p["module"].gemm_native(p["table"], job, m.rows, bound, codes.view(torch.uint8), scales,
                                    t["input_scale"], out, int4=False)
        if p["rows_inverse"] and p["columns"] is None:
            out.mul_(t["inverse_rows"][None, :])
    return out if direct else _out(out, out_dtype)


def _int4(tensors, format, device, activations, prompt):
    """An awq or gptq matrix in crit's INT4 rows (repack_int4): Matrix format int4_zp, tensors codes, scales, zeros;
    group and perm (act order) on the matrix; weight only (16-bit activations)."""
    codes, scales, zeros, group, perm = repack_int4(tensors, format, device)
    m = Matrix("int4_zp", codes.shape[0], codes.shape[1] * 2, {"codes": codes, "scales": scales, "zeros": zeros})
    m.group, m.perm = group, perm
    return m


# a matrix on the device from a checkpoint's tensors, by its stored format (load; fp8:block's is _fp8_block)
PLACED = {"bf16": _bf16, "fp8:channel": _fp8, "fp8:tensor": _fp8, "mxfp8": _mxfp8, "nvfp4": _nvfp4, "awq": _int4,
          "gptq": _int4}


def _int4_prompt_plan(m, device):
    """An INT4 matrix's prompt rows on mma-rows' prompt tile (m.prompt_tile: (module, splits)), each decoded weight
    serving 64 rows a CTA, in the matrix's order (a prompt row has its decode row's bits where those are on the decode
    tile); None where mma-rows is not here or does not take the matrix (the torch fallback: the exact values a chunk
    of rows at a time, FP32 GEMMs)."""
    module = m.modules["quantize"]
    m.prompt_tile = None
    if module is None or not callable(getattr(module, "mm_prompt", None)) or not module.eligible(m.rows, m.columns) \
            or m.group % 32 or m.columns % m.group:
        return
    m.prompt_tile = (module, module.order_splits(m.rows, m.columns, "int4_zp"))


def _int4_values(m, n0, n1):
    """Rows n0..n1 of an INT4 matrix as FP32 values (code - zero) * scale (exact)."""
    import torch
    t, g = m.tensors, m.group
    codes = t["codes"][n0:n1]
    q = torch.stack(((codes & 15).float(), (codes >> 4).float()), -1).reshape(n1 - n0, m.columns)
    z = t["zeros"][n0:n1].float().repeat_interleave(g, 1)
    return (q - z) * t["scales"][n0:n1].float().repeat_interleave(g, 1)


def _int4_gemv(x, m, out_dtype):
    """Decode rows of an INT4 matrix off the tile: decode-gemv's INT4 GEMV, or without the kernel the exact values in
    FP32, a chunk of matrix rows at a time, each row on its own."""
    import torch
    from . import device_nvfp4
    if m.native is not None:
        dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16
        out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
        t = m.tensors
        m.native.gemv_int4(device_nvfp4._aligned(x), t["codes"], t["scales"], t["zeros"], out, m.group)
        return _out(out, out_dtype)
    out = torch.empty(x.shape[0], m.rows, dtype=torch.float32, device=x.device)
    for n0, n1 in device_nvfp4.chunks(m.rows, m.columns):
        out[:, n0:n1] = device_nvfp4.one_row_at_a_time(x.float(), _int4_values(m, n0, n1), torch.float32)
    return _out(out, out_dtype)


def _int4_prompt_tile(x, m, out_dtype):
    """Prompt rows of an INT4 matrix on mma-rows' prompt tile (_int4_prompt_plan)."""
    import torch
    from . import device_nvfp4
    module, splits = m.prompt_tile
    dtype = out_dtype if out_dtype in (torch.float32, torch.float16) else torch.bfloat16
    out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
    t = m.tensors
    module.mm_prompt(device_nvfp4._aligned(x), t["codes"], out, "int4_zp", t["scales"], splits=splits, zeros=t["zeros"],
                     group=m.group, partial=call_buffers(x.device, "partial")[0],
                     counters=buffers(x.device)["counters"])
    return _out(out, out_dtype)


def _int4_prompt_values(x, m, out_dtype):
    """Prompt rows of an INT4 matrix without the kernel: the exact values in FP32, a chunk of matrix rows at a time."""
    import torch
    from . import device_nvfp4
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
        return "nvfp4" if "nvfp4" in (activations, prompt) else "bf16" if prompt == "bf16" else \
            "fp8_decoded" if prompt == "fp8" else None
    if format == "mxfp8":
        return "mx" if mx_activations == "mxfp8" else "bf16"
    if format.startswith("fp8"):
        return "fp8_rows" if fp8_activations == "fp8" else "bf16"
    return "bf16" if format == "bf16" else None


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
    whose only buffer here is their counters (LANE_BYTES; what they compute in is the engine's lane scratch). The
    plugin's memory() declares both."""
    from crit_plugins.branches import lane
    key = (device_key(device), lane())
    if key not in _BUFFERS:
        _BUFFERS[key] = _Buffers(device, key[1])
    return _BUFFERS[key]


_SCRATCH = {}   # device -> the engines' scratches there (crit_plugins.memory's Scratch), the last made first


def use_scratch(device, scratch, use=True):
    """An engine's scratch for the calls on `device` (use False: the engine closes, its scratch is used no more).
    The tile activations and the partial sums of a call are scratch: written and read inside the call."""
    held = _SCRATCH.setdefault(device_key(device), [])
    if scratch in held:
        held.remove(scratch)
    if use:
        held.insert(0, scratch)


def call_buffers(device, *names, partial=PARTIAL_BYTES):
    """A call's scratch buffers by name, together, as two takes would overlap ("scratch": mma-rows' tile activations,
    uint8; "partial": its partial sums, FP32, `partial` bytes): taken from the engine's scratch by every call where an
    engine gave one (use_scratch), else the device's shared buffers of those names."""
    if not names:
        return []
    held = _SCRATCH.get(device_key(device))
    if not held:
        shared = buffers(device)
        return [shared[name] for name in names]
    import torch
    found = held[0].take(*(partial if name == "partial" else SCRATCH_BYTES for name in names))
    found = [found] if len(names) == 1 else found
    return [taken.view(torch.float32) if name == "partial" else taken for name, taken in zip(names, found)]


def row_chunks(m):
    """The matrix-row ranges a prompt GEMM decodes one at a time into the workspace: multiples of 128 rows of
    WORKSPACE_BYTES at most (one range where the whole matrix fits), fixed by the matrix's shape."""
    step = max(128, WORKSPACE_BYTES // (2 * m.columns) // 128 * 128)
    return [(n, min(m.rows, n + step)) for n in range(0, m.rows, step)]


def _decoded(x, m, decode, gemm, dtype=None, finish=None, out_dtype=None):
    """The prompt rows' product with the matrix decoded chunk by chunk (row_chunks): decode(n0, n1, out) writes rows
    [n0, n1) into the workspace view `out` (of `dtype`), gemm(x, out, n0, n1) multiplies them and finish(y, n0, n1)
    applies the chunk's scales; each chunk's columns are written into the output (out_dtype, else the GEMM's), one
    rounding."""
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
            return _out(y, out_dtype, y.dtype)
        if final is None:
            final = torch.empty(x.shape[0], m.rows, dtype=out_dtype or y.dtype, device=x.device)
        final[:, n0:n1].copy_(y)
    return final


def _tile(x, m, out_dtype, phase, out=None, epilogue=None):
    """Rows through mma-rows (64 a call), in out_dtype (BF16 unless FP32 or FP16 is asked for), the activations as
    `phase` (decode or prompt) takes them; rows that carry themselves in the activations' form (_carried) as they
    are, without the pre-pass. A call of more than 16 rows brings partial sums: the kernel may give it its prompt tile,
    whose splits of K run in several CTAs. epilogue: mm_rows' own (fused_matmul: one call's rows, into its `out`)."""
    import torch
    from . import device_nvfp4
    acts = m.mma_acts[phase]
    if out is None:
        dtype = out_dtype if out_dtype in (torch.float32, torch.float16) else torch.bfloat16
        out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
    w, scales, row_scale, blocked, g = _tile_operands(m)
    more = {"zeros": m.tensors["zeros"], "group": m.group} if m.mma_weights == "int4_zp" else {}
    if epilogue is not None:
        more["epilogue"] = epilogue
    quantized = _carried(x, m, acts)
    given = quantized[0] if quantized is not None else device_nvfp4._aligned(x)
    sums = 0 if epilogue is not None else 4 * m.mma.partial_elements(min(x.shape[0], TILE_ROWS), m.rows, m.splits, acts)
    takes = [name for name, taken in (("scratch", quantized is None and acts != "bf16"), ("partial", sums)) if taken]
    more.update(zip(takes, call_buffers(x.device, *takes, partial=sums)))
    if sums:
        more["counters"] = buffers(x.device)["counters"]
    for r0 in range(0, x.shape[0], TILE_ROWS):
        r1 = min(x.shape[0], r0 + TILE_ROWS)
        if quantized is not None:
            more["act_scale"] = quantized[1][r0:r1]
        m.mma.mm_rows(given[r0:r1], w, out[r0:r1], m.mma_weights, scales, row_scale, acts, g, blocked,
                      splits=m.splits, **more)
    return out if out_dtype is None or out.dtype == out_dtype else out.to(out_dtype)


# mma-rows' activations -> the form rows carry them in (crit_plugins.quantized), and the form the native prompt GEMM
# reads its FP8 rows in
QUANTIZED = {"fp8_rows": "fp8_rows", "fp8_mma": "fp8_codes"}
NATIVE_FORM = "fp8_codes"


def _form(m, acts):
    """The form mma-rows' tiles read the matrix's rows in where they carry it, or None for rows it takes as they are."""
    return QUANTIZED.get(acts) if acts in m.mma.QUANTIZED else None


def _carried(x, m, acts):
    """(values, scale) of rows x that carry themselves as mma-rows' `acts` quantizes them (crit_plugins.quantized:
    written by the kernel that made the rows, the pre-pass's bits), where the matrix's build takes them; else None."""
    from crit_plugins.quantized import carried
    form = _form(m, acts)
    found = None if form is None else carried(x, form)
    if found is None or found[0].shape != (x.shape[0], m.columns) or found[0].stride(1) != 1 \
            or found[0].stride(0) * found[0].element_size() % 16 or found[0].data_ptr() % 16 \
            or not found[1].is_contiguous():
        return None
    return found


def activation_form(m, rows, prompt):
    """The form (crit_plugins.quantized.FORMS) a call of `rows` rows in that phase reads its rows in where they
    carry it, or None where its path quantizes or multiplies the rows itself: its path's (Path.form)."""
    return pick(m.paths["prompt"], max(rows, PROMPT_ROWS)).form if prompt else pick(m.paths["decode"], rows).form


def prepass(m, rows, prompt):
    """Whether a call of `rows` rows in that phase quantizes rows that carry nothing in a launch of its own: a form
    that activation_form names, unless mma-rows' tile quantizes them itself (its tuning's knob READS, per matrix and
    row count)."""
    if activation_form(m, rows, prompt) is None:
        return False
    if prompt:
        return True
    return not m.mma.owns_rows(rows, m.rows, m.columns, m.mma_weights, m.mma_acts["decode"], m.splits)


# The fused hooks (crit_plugins.fused) a matrix's decode rows take, each the kernel core's definition of the norms
# kernel's arithmetic, so a fused call has the separate calls' bits: all of HOOKS on decode-gemv's dot GEMV, and on
# mma-rows' tiles those its mm_rows finishes a product with (its EPILOGUES: silu_gates and stream_sum). The GEMV's act_mul
# prologue (the gated products silu_mul, gelu_mul, gelu_tanh_mul) is not offered: measured 2 to 4 times the plain
# GEMV's time at decode shapes (every program makes the activations of its whole K range again), slower than the
# separate act_mul launch it saves. The gated product is offered
# as the gate|up product's epilogue instead (act_mul: its halves, each output column's gate and value in one program),
# and a mix's gated stream sum as the up product's (stream_sum), and a gated-delta layer's decay and beta as its b|a
# product's (softplus_decay), each where the GEMV has them (GROUPED_EPILOGUES).
HOOKS = {"silu_gates": ("silu_gates",), "act_mul": ("act_mul",), "stream_sum": ("stream_sum",),
         "softplus_decay": ("softplus_decay",)}
ACT_CODES = {"silu": 0, "gelu": 1, "gelu_tanh": 2, "sigmoid": 3, "none": 4}   # crit_kcore.epilogue's act codes


def fuses(m, hook, rows, prompt):
    """Whether a call of `rows` rows in that phase takes `hook` (HOOKS; NAME or (NAME, *shape)) in its own launch:
    decode rows on mma-rows' tiles (silu_gates and stream_sum), and those of an FP8 matrix on the dot GEMV (16-bit
    activations), which takes every decode row; prompt rows and the other paths do the neighbour's work apart.
    act_mul, softplus_decay and stream_sum read the matrix's rows as parts (the halves, ("stream_sum", streams)): a
    matrix of its own rows (none padded at load), the parts dividing them and the kernel's tile, the streams a count
    the kernel takes."""
    name, shape = (hook, ()) if isinstance(hook, str) else (hook[0], tuple(hook[1:]))
    if name not in HOOKS or prompt or rows > m.decode_rows:
        return False
    run = pick(m.paths["decode"], rows).kernel
    if run in TILE_KERNELS:
        if name not in m.mma.EPILOGUES:
            return False
        parts = int(shape[0]) if shape else 0
        return name == "silu_gates" or (m.out_rows is None and parts in m.mma.STREAM_PARTS and
                                        m.rows % (8 * parts) == 0)
    if run != "dot":
        return False
    if name == "silu_gates":
        return True
    if name not in getattr(m.dot, "GROUPED_EPILOGUES", ()) or m.out_rows is not None:
        return False
    parts = 2 if name in ("act_mul", "softplus_decay") else (int(shape[0]) if shape else 0)
    if name == "stream_sum" and parts not in getattr(m.dot, "STREAM_PARTS", ()):
        return False
    return parts > 1 and m.rows % parts == 0 and m.dot_plan[0] % parts == 0


def weights(m):
    """The tensors a decode product of the matrix reads from end to end: its codes or values, then its scales where a row
    has one a block (nvfp4, mxfp8, fp8:block, and int4_zp with its zero points)."""
    names = ("codes" if "codes" in m.tensors else "weight", "scale", "scales", "zeros")
    return [m.tensors[name] for name in names if name in m.tensors and m.tensors[name].numel() > m.rows]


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
    pick(m.paths["decode"], tokens).run(x, m, None, out=out, epilogue=epi)
    if name in ("act_mul", "stream_sum"):
        return out
    if name == "softplus_decay":
        return out, w
    if m.out_rows is not None and w is not None:
        w = w[:, :m.out_rows - epilogue[1]] if m.out_rows > epilogue[1] else None
    return out, w


def matmul(x, m, out_dtype=None, *, prompt):
    """y [tokens][rows] = x [tokens][columns] W^T, in BF16 (FP16 for a weight-only matrix's fp16_acc prompt rows,
    the format they accumulate in), or in out_dtype when given (FP32 for logits: every path accumulates in FP32, so
    the sums are not rounded to 16 bits first). The rows are BF16's (another type's are rounded to it, for every path
    alike). prompt, the rows' phase, chooses the arithmetic and, with the number of rows, the path (Matrix.paths):
    False, decode rows, up to the matrix's decode_rows; True, a prompt chunk of any length, one under PROMPT_ROWS rows
    padded to them (zero rows, dropped from the result), so a short prompt's rows are those of the same rows in a longer
    prompt. A matrix padded with zero rows at load (out_rows): its own rows, a view of the padded product (its row
    stride the padded rows')."""
    import torch
    if x.shape[-1] != m.columns:
        raise ValueError(f"activations of width {x.shape[-1]} for a matrix of {m.columns} columns")
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    rows = x.shape[0]
    if prompt and rows < PROMPT_ROWS:
        padded = torch.zeros(PROMPT_ROWS, m.columns, dtype=x.dtype, device=x.device)
        padded[:rows] = x
        y = compute(m.paths["prompt"], _padded_carry(x, padded), m, out_dtype)[:rows]
    else:
        y = compute(m.paths["prompt" if prompt else "decode"], x, m, out_dtype)
    return y if m.out_rows is None else y[:, :m.out_rows]


def _padded_carry(x, padded):
    """padded (x's rows, then zero rows) carrying what x carries, the zero rows' with zero scales (their outputs are
    zeros, and dropped)."""
    import torch
    from crit_plugins.quantized import attach, carried
    for form in {*QUANTIZED.values(), NATIVE_FORM}:
        found = carried(x, form)
        if found is not None:
            tensors = tuple(torch.zeros(padded.shape[0], *t.shape[1:], dtype=t.dtype, device=t.device) for t in found)
            for wide, t in zip(tensors, found):
                wide[:x.shape[0]] = t
            attach(padded, form, tensors)
    return padded


def _prompt_tile(x, m, out_dtype):
    """Prompt rows through mma-rows' prompt tile (gemm tile): the decode rows' activations and the matrix's order, so
    every output has the bits the row has as a decode row; in out_dtype (BF16 unless FP32 or FP16 is asked for).
    A tile's splits of K run in several CTAs where the partial sums hold them, so a short prompt or a narrow matrix
    fills the GPU (the counters are used by one call at a time in stream order and left zero). Quantized
    activations go through the shared scratch, or the shared workspace where it holds more rows than the scratch
    (a call's buffer, which no other path of the call uses), as many rows a call as it holds (64 at least): each call
    reads the whole matrix again, and a short call cannot fill the GPU (a 2,048-row prompt of a 320 x 10240 FP8
    matrix in 192-row calls took 7.9 times one call's time)."""
    import torch
    from . import device_nvfp4
    scratch, partial = call_buffers(x.device, "scratch", "partial")
    acts = m.mma_acts["decode"]
    dtype = out_dtype if out_dtype in (torch.float32, torch.float16) else torch.bfloat16
    out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
    w, scales, row_scale, blocked, g = _tile_operands(m)
    quantized = _carried(x, m, acts)
    if quantized is not None:   # the rows as their kernel quantized them: no pre-pass, no scratch, one call
        m.mma.mm_prompt(quantized[0], w, out, m.mma_weights, scales, row_scale, acts, g, blocked, m.splits, None,
                        act_scale=quantized[1], partial=partial, counters=buffers(x.device)["counters"])
        return out if out_dtype is None or out.dtype == out_dtype else out.to(out_dtype)
    x16 = device_nvfp4._aligned(x)
    if TILES.get(acts, ("",))[0] == "fp4-tile":   # the FP4 prompt tile's scratch, its code rows padded to 128: codes,
        # block scales (NVFP4) and a pair's row scale
        row = (2 * m.columns + 4 if acts == PAIRS["fp8"] else
               (m.columns // 2 + (m.columns // 16 + 3) // 4 * 4) * (2 if acts in PAIRS.values() else 1) + 4)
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
    counters = buffers(x.device)["counters"]
    for r0 in range(0, x.shape[0], step):
        r1 = min(x.shape[0], r0 + step)
        m.mma.mm_prompt(x16[r0:r1], w, out[r0:r1], m.mma_weights, scales, row_scale, acts, g, blocked, m.splits,
                        scratch, partial=partial, counters=counters)
    return out if out_dtype is None or out.dtype == out_dtype else out.to(out_dtype)


def _dot_counters(device, module):
    """The dot GEMV's tile counters (used by one call at a time in stream order: left zero), with which a call's parts
    of K are added in the GEMV's own launch, every output's bits unchanged (no reduce launch).
    Nothing for a build whose gemv_fp8_dot does not take them."""
    code = getattr(getattr(module, "gemv_fp8_dot", None), "__code__", None)
    if code is None or "counters" not in code.co_varnames:
        return {}
    return {"counters": buffers(device)["counters"]}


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
    if m.activations == PAIRS["nvfp4"]:
        return t["codes"], t["scale"], t["inverse"], True, 1.0
    return t["codes"], t["scale"], t["inverse"], False, 1.0


def _out(y, out_dtype, dtype=None):
    import torch
    wanted = out_dtype or dtype or torch.bfloat16
    return y if y.dtype == wanted else y.to(wanted)


def _dot_rows(x, m, out_dtype, out=None, epilogue=None):
    """Decode rows of an FP8 matrix on decode-gemv's dot GEMV (_dot_plan), in BF16 or FP32; epilogue: the GEMV's own
    (fused_matmul: into its `out`)."""
    import torch
    x = x if x.stride(-1) == 1 else x.contiguous()
    if out is None:
        dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16
        out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
    m.dot.gemv_fp8_dot(x, m.tensors["weight"], m.tensors["scale"], out, m.dot_plan,
                       call_buffers(x.device, "partial")[0], epilogue=epilogue, **_dot_counters(x.device, m.dot))
    return out if out_dtype is None else _out(out, out_dtype)


def _fp8_gemv(x, m, out_dtype):
    """Decode rows of an FP8 or MXFP8 matrix on decode-gemv's CUDA GEMV, or one at a time through torch: 16-bit ones (an
    MXFP8 matrix's own as their values), or W8A8's, each row in E4M3 by its own scale as the prompt rows, the row scale
    on the sums."""
    import torch
    from . import device_nvfp4
    t, scale = m.tensors, None
    dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16   # BF16 out unless FP32 is asked for
    if m.activations == "fp8" and m.decode == "prompt":
        q, scale = quantized_fp8_rows(x, m.modules["quantize"])   # one kernel where mma-rows is here
        x, dtype = q.to(torch.bfloat16), torch.float32
    out = torch.empty(x.shape[0], m.rows, dtype=dtype, device=x.device)
    device_nvfp4.gemv_fp8(x, t["weight"], t["scale"], out, m.native)
    return _out(out if scale is None else out * scale[:, None], out_dtype)


def _nvfp4_gemv(x, m, out_dtype):
    """Decode rows of an NVFP4 matrix on decode-gemv's GEMVs, or one at a time through torch: 16-bit ones, or W4A4's as
    the prompt rows quantize them (e2m1 x block scale, exact in BF16, over the input scale)."""
    import torch
    from . import device_nvfp4
    t = m.tensors
    dtype = torch.float32 if out_dtype == torch.float32 else torch.bfloat16
    if m.activations == "bf16":
        return _out(device_nvfp4.gemv(x, t["codes"], t["scale"], t["inverse"], dtype=dtype, native=m.native,
                                      triton=m.triton), out_dtype)
    # The input scale folds into the GEMV's row factor (inverse_input: 1 / (global scale x input scale), made at
    # load), so the GEMV's epilogue writes the output: no division or cast after it. The scales are the blocked ones.
    factor = t["inverse_rows"]
    if m.decode == "prompt":
        x, factor = nvfp4_values(x, t["input_scale"]), t["inverse_input"]
    return _out(device_nvfp4.gemv(x, t["codes"], t["scale"], factor, dtype=dtype, native=m.native, blocked=True),
                out_dtype)


def _pinned_rows(x, m, out_dtype):
    """Prompt rows of a W8A8 or W4A4 matrix through its pinned GEMMs (_pin): every row's bits the same at any row count,
    in any chunk and in a padded bucket. FP8 rows multiply into FP32, their row scales and the matrix's column scales
    after, rounded once into the output; W4A4 runs take one over both global scales as their epilogue factor and write
    their columns of one output. (16-bit operands multiply through _pinned_gemm.)"""
    import torch
    t, p = m.tensors, m.pinned
    if m.activations == "fp8":
        q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])
        y = p["fp32"].mm(q, t["weight"]).mul_(row_scale[:, None])
        if out_dtype == torch.float32:
            return y.mul_(t["scale"][None, :])
        return torch.mul(y, t["scale"][None, :], out=torch.empty(y.shape, dtype=out_dtype or torch.bfloat16,
                                                                 device=y.device))
    codes, scales = quantized_nvfp4_rows(x, t["input_scale"], m.modules["quantize"])
    if m.runs is None:
        y = p["whole"].mm(codes, t["weight"], scales, t["scale"])
        return _out(y.mul_(t["inverse"] / t["input_scale"]), out_dtype)
    out = "fp32" if out_dtype == torch.float32 else "bf16"
    y = torch.empty(x.shape[0], m.rows, dtype=torch.float32 if out == "fp32" else torch.bfloat16, device=x.device)
    for n0, n1, _ in m.runs:
        p[n0, out].mm(codes, t["run_weights"][n0], scales, t["run_scales"][n0], t["run_alpha"][n0], out=y[:, n0:n1])
    return _out(y, out_dtype)


def _sixteen_bit_rows(x, m, out_dtype, multiply):
    """Prompt rows times 16-bit values: multiply(x, w, dtype, m), a GEMM with FP32 sums (_sixteen_bit_gemm), over a BF16
    matrix as stored, or over a quantized one's values, each exact in BF16, decoded a chunk of rows at a time
    (_decoded): MXFP8's whole values; W8A16's codes and W4A16's codes times their block scales, whose row (inverse
    global) scale multiplies the sums after, as the decode GEMVs apply it (decode and prompt rows differ in order
    only)."""
    import torch
    from . import device_nvfp4
    t, dtype = m.tensors, out_dtype or torch.bfloat16
    if m.format == "bf16":
        return _out(multiply(x, t["weight"], dtype, m), out_dtype)
    if m.format == "mxfp8":
        return _decoded(x, m, lambda n0, n1, out: device_nvfp4.decode_mxfp8(t["weight"][n0:n1], t["scale"][n0:n1], out),
                        lambda x, w, n0, n1: multiply(x, w, dtype, m), out_dtype=dtype)
    if m.format == "nvfp4":
        after = t["inverse"]

        def decode(n0, n1, out):
            device_nvfp4.decode(t["codes"][n0:n1], t["scale"][n0:n1], t["ones"][n0:n1], out, m.modules["rows"])
    else:
        after = t["scale"]

        def decode(n0, n1, out):
            out.copy_(t["weight"][n0:n1])
    return _decoded(x, m, decode, lambda x, w, n0, n1: multiply(x, w, torch.float32, m),
                    finish=lambda y, n0, n1: y.mul_(after[None, n0:n1]), out_dtype=dtype)


def _tiles_gemm(x, w, dtype, m):
    """fixed-tile-gemm's GEMM, the one m.tiles names."""
    from . import device_nvfp4
    return device_nvfp4.mm(x, w, dtype, module=m.modules["tiles"], **m.tiles)


def _pinned_gemm(x, w, dtype, m):
    """The pinned GEMM of these matrix rows (_pin): a BF16 matrix's for the output type, a decoded chunk's by its rows,
    in FP32."""
    import torch
    key = w.shape[0] if m.format != "bf16" else "fp32" if dtype == torch.float32 else None
    return m.pinned[key].mm(x.contiguous(), w)


def _row_gemm(x, w, dtype, m):
    """torch's GEMM a row at a time (correct, much slower)."""
    from . import device_nvfp4
    return device_nvfp4.one_row_at_a_time(x, w, dtype)


def _bf16_gemm(x, w, dtype, m=None):
    """x [M][K] BF16 times w [N][K] BF16 through torch, in `dtype` (FP32 sums whatever it is; torch has no CPU kernel
    for a BF16 GEMM into FP32, so on the CPU the BF16 values multiply in FP32)."""
    import torch
    if dtype == torch.bfloat16:
        return torch.nn.functional.linear(x, w)
    if not x.is_cuda:
        return (x.float() @ w.float().t()).to(dtype)
    return torch.mm(x, w.t(), out_dtype=dtype)


def _scaled_fp8(x, m, out_dtype):
    """W8A8 prompt rows through torch._scaled_mm (cuBLASLt): each row in E4M3 by its own scale."""
    import torch
    q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])
    if out_dtype in (None, torch.bfloat16):   # the scales in cuBLASLt's epilogue, BF16 out
        return torch._scaled_mm(q, m.tensors["weight"].t(), scale_a=row_scale[:, None].contiguous(),
                                scale_b=m.tensors["scale"][None, :], out_dtype=torch.bfloat16)
    one = torch.ones((), dtype=torch.float32, device=x.device)
    y = torch._scaled_mm(q, m.tensors["weight"].t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
    return _out(y * row_scale[:, None] * m.tensors["scale"][None, :], out_dtype)


def _scaled_nvfp4(x, m, out_dtype):
    """W4A4 prompt rows through torch's block-scaled GEMMs (cuBLASLt)."""
    import torch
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


def _fp16_rows(x, m, out_dtype):
    """Weight-only NVFP4 prompt rows in fp16_acc: the matrix decoded to FP16, FP16 sums, FP16 out by default."""
    import torch
    from . import device_nvfp4
    t, flags = m.tensors, torch.backends.cuda.matmul
    before, flags.allow_fp16_accumulation = flags.allow_fp16_accumulation, True
    try:
        return _decoded(x.to(torch.float16), m,
                        lambda n0, n1, out: device_nvfp4.decode(t["codes"][n0:n1], t["scale"][n0:n1],
                                                                t["inverse"][n0:n1], out, m.modules["rows"]),
                        lambda x, w, n0, n1: torch.mm(x, w.t()), torch.float16, out_dtype=out_dtype)
    finally:
        flags.allow_fp16_accumulation = before


def _fp8_provider_rows(x, m, out_dtype):
    """Weight-only NVFP4 prompt rows in fp8 through torch._scaled_mm: each activation row in E4M3 by its own scale, the
    matrix decoded to FP8 rows a chunk at a time."""
    import torch
    from . import device_nvfp4
    t, dtype = m.tensors, out_dtype or torch.bfloat16
    q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])
    scale_a = row_scale[:, None].contiguous()
    return _decoded(q, m, lambda n0, n1, out: device_nvfp4.decode_fp8(t["codes"][n0:n1], t["scale"][n0:n1],
                                                                     t["fp8_factor"][n0:n1], out, m.modules["rows"]),
                    lambda q, w8, n0, n1: torch._scaled_mm(q, w8.t(), scale_a=scale_a,
                                                           scale_b=t["row_scale"][n0:n1][None, :], out_dtype=dtype),
                    torch.float8_e4m3fn, out_dtype=dtype)


def _fp8_chunks(m, device):
    """A weight-only NVFP4 matrix's prompt chunks in fp8 under native, {(n0, n1): (the FP8 rows' place in the shared
    workspace, their scales, fp8-block-rows' per-channel GEMM table over both)}; None where the kernel is not here
    or the matrix's width is no multiple of 32."""
    import torch
    module = m.modules["fp8_native"]
    if module is None or m.columns % 32:
        return None
    space, found = buffers(device)["workspace"].view(torch.float8_e4m3fn), {}
    for n0, n1 in row_chunks(m):
        dense = space[:(n1 - n0) * m.columns].view(n1 - n0, m.columns)
        scales = m.tensors["row_scale"][n0:n1].reshape(n1 - n0, 1).contiguous()
        found[n0, n1] = (dense, scales,
                         module.matrix_table([(dense.view(torch.uint8), scales, 1, m.columns, 1.0)], device))
    return found


def _fp8_native_rows(x, m, out_dtype):
    """Weight-only NVFP4 prompt rows in fp8 on crit's kernels: each activation row in E4M3 by its own scale (the
    provider path's codes), each chunk of the matrix decoded to FP8 rows (decode-gemv's decoder) and multiplied by
    fp8-block-rows' per-channel GEMM with both scales in its epilogue (BF16 out where the build has it)."""
    import torch
    from crit_plugins.device import prompt_job
    from . import device_nvfp4
    t, plans = m.tensors, m.chunks
    module = m.modules["fp8_native"]
    tokens = x.shape[0]
    q, row_scale = quantized_fp8_rows(x, m.modules["quantize"])   # one kernel where mma-rows is here
    q8, scale_a = q.view(torch.uint8).contiguous(), row_scale.reshape(tokens, 1).contiguous()
    direct = out_dtype in (None, torch.bfloat16) and getattr(module, "NATIVE_BF16_OUT", False)
    dtype = torch.bfloat16 if direct else torch.float32
    final = None if len(plans) == 1 else torch.empty(tokens, m.rows, dtype=dtype, device=x.device)
    for (n0, n1), (dense, _, table) in plans.items():
        device_nvfp4.decode_fp8(t["codes"][n0:n1], t["scale"][n0:n1], t["fp8_factor"][n0:n1], dense, m.modules["rows"])
        out = torch.empty(tokens, n1 - n0, dtype=dtype, device=x.device)
        module.gemm_native(table, prompt_job(x.device, tokens), n1 - n0, tokens, q8, scale_a, m.columns, out, mx=False)
        if final is None:
            final = out
        else:
            final[:, n0:n1].copy_(out)
    return final if direct else _out(final, out_dtype)


def _bf16_gemv(x, m, out_dtype):
    """Decode rows of a BF16 matrix, each row's bits the same alone and beside the others: decode-gemv's BF16 GEMV where
    that kernel is here, else one row at a time through torch (whose GEMM picks its kernel by the row count)."""
    import torch
    from . import device_nvfp4
    out = torch.empty(x.shape[0], m.rows, dtype=torch.float32 if out_dtype == torch.float32 else torch.bfloat16,
                      device=x.device)
    device_nvfp4.gemv_bf16(x, m.tensors["weight"], out, m.native)
    return _out(out, out_dtype)


# a stored format -> how decode-gemv's GEMVs, or torch a row at a time, multiply its decode rows (_gemv_path)
GEMV_RUNS = {"bf16": _bf16_gemv, "fp8:channel": _fp8_gemv, "fp8:tensor": _fp8_gemv, "mxfp8": _fp8_gemv,
             "nvfp4": _nvfp4_gemv, "int4_zp": _int4_gemv}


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
