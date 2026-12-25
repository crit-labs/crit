"""How a checkpoint keyed by Hugging Face names stores its weight matrices, decided in one place for crit-eval's
ceiling and reference and for engines that load the matrices as stored. Header-only: no tensor bytes, no torch.

A matrix `base` (a module path such as model.layers.0.mlp.down_proj) is stored as one scheme, recognised from the
tensors under `base.` and the model's quantization config (quantization_config, or MLX's quantization):

    plain         base.weight in BF16, F16 or F32
    fp8           base.weight F8_E4M3 with base.weight_scale per tensor, per row or per block (compressed-tensors
                  block_structure), or base.weight_scale_inv per block (weight_block_size: block-scaled FP8 checkpoints)
    nvfp4         E2M1 pairs (low nibble first) with E4M3 group-16 scales and an FP32 global factor:
                  compressed-tensors (U8 base.weight_packed, base.weight_global_scale as a divisor) or ModelOpt
                  (U8 base.weight, base.weight_scale_2 as a multiplier); ModelOpt's scales may be CSF-compressed
                  (base.weight_scale.nvfp4_csf_fixed and .nvfp4_csf_exceptions, csf_scale_shape); or an amax over a
                  denominator (U8 base.weight, the factor base.weight_amax / base.weight_outer_scale_denominator, one
                  amax a matrix of a stack: experts stored as one tensor)
    int           compressed-tensors pack-quantized (I32 base.weight_packed) and int-quantized (I8 base.weight with
                  base.weight_scale)
    awq           AutoAWQ GEMM (base.qweight, base.qzeros, base.scales)
    gptq          GPTQ (base.qweight, base.qzeros, base.scales, base.g_idx)
    mlx           MLX (U32 base.weight, base.scales per group; affine, mxfp4, nvfp4, mxfp8)
    bnb4          bitsandbytes NF4/FP4 (U8 base.weight with base.weight.absmax)
    bnb8          bitsandbytes LLM.int8 (I8 base.weight, base.SCB per row)
    nbits         ONNX Runtime's MatMulNBits (base.nbits_weight, as crit_core.model.onnx names a node's inputs)
    exl3          EXL3 trellis codes (I16 base.trellis [in / 16, out / 16, 16 K] for K bits a weight, 1 to 8 or 1.5,
                  2.5, 3.5) with the input and output sign vectors (base.suh / base.svh, or the bitfields base.su /
                  base.sv) and a base.mcg or base.mul1 marker naming the codebook

stored(tensors, base, quantization) gives the scheme's name, its GEMM rate key for the prefill floor and the
matrix's element count. crit-eval decodes every scheme for its reference (crit_eval.limits.schemes); matrix_parts names the
tensors and scale conventions of the schemes an engine runs as stored (nvfp4, fp8, plain), and describe gives any
matrix of a checkpoint, a GGUF's block formats included, as far as its headers tell (its scheme, shape and format).
A new scheme is one entry in RECOGNISERS.
"""
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

from .config import TEXT_SECTION_KEYS
from .gguf import TYPE_BY_NAME


class SchemeError(ValueError):
    """A matrix stored in a way crit does not decode, or whose tensors disagree with its scheme."""


def quantization_of(config):
    """The quantization config of a model as plain data, from its crit_core.model.ModelConfig or config.json's object:
    quantization_config, the root's or the one a multimodal release nests in its text section, else MLX's
    quantization (MLX checkpoints carry both, alike), else {}."""
    root = config if isinstance(config, Mapping) else config.to_dict()
    text = next((root[key] for key in TEXT_SECTION_KEYS if isinstance(root.get(key), Mapping)), {})
    return next((section[key] for key in ("quantization_config", "quantization") for section in (root, text)
                 if section.get(key)), {})


# Schemes whose only decoders are CUDA kernels, so the reference has no CPU dequantization to match, and
# the tensor each stores per matrix in place of .weight.
UNREAD = {"exl2": ".q_weight"}


def refuse_unread(quantization, names=()):
    """Raise SchemeError for a checkpoint in a scheme of UNREAD, named by its quantization config or by its tensor
    names, so that it is refused rather than read without its matrices."""
    method = quant_method(quantization)
    if method not in UNREAD:
        method = next((m for m, suffix in UNREAD.items() for name in names if name.endswith(suffix)), None)
    if method:
        raise SchemeError(f"{method.upper()} weights are not read: they are decoded only in CUDA kernels, so "
                          "there is no CPU dequantization to check crit's reference against; use the base model or "
                          "another quantization of it")


def quant_method(quantization):
    return str((quantization or {}).get("quant_method") or "").lower()


def _shape(tensors, name):
    tensor = tensors.get(name)
    return None if tensor is None else tuple(tensor.shape)


def _dtype(tensors, name):
    tensor = tensors.get(name)
    return None if tensor is None else tensor.dtype


def mlx_settings(quantization, base):
    """MLX's (bits, group_size, mode) for module `base`, None when it is not quantized."""
    override = (quantization or {}).get(base)
    if override is False:
        return None
    source = override if isinstance(override, dict) else quantization or {}
    return int(source.get("bits", 4)), int(source.get("group_size", 64)), str(source.get("mode", "affine"))


def ct_group(quantization, base, linear=False):
    """The compressed-tensors config group with weights whose targets name matrix `base` (its module name, or `re:`
    a pattern matched from its start, as compressed-tensors matches them), or None; with `linear`, else the first that
    targets the class Linear (every linear matrix the config does not ignore)."""
    groups = [group for group in ((quantization or {}).get("config_groups") or {}).values()
              if base is not None and isinstance(group, dict) and group.get("weights")]
    for group in groups:
        if any(target == base or target.startswith("re:") and re.match(target[3:], base)
               for target in group.get("targets") or ()):
            return group
    return next((group for group in groups if "Linear" in (group.get("targets") or ())), None) if linear else None


def ct_weight_args(quantization, base=None):
    """compressed-tensors' weight quantization args (num_bits, strategy, group_size, symmetric) for matrix `base`:
    of the config groups with weights, the one whose targets name it (ct_group), else the first. A mixed-precision
    checkpoint has a group per scheme (W4A16 beside FP8: FP8 blocks for attention, packed int4 for the experts)."""
    group = ct_group(quantization, base)
    if group is not None:
        return group["weights"]
    groups = [group["weights"] for group in ((quantization or {}).get("config_groups") or {}).values()
              if isinstance(group, dict) and group.get("weights")]
    return groups[0] if groups else {}


def _exl3_stored(tensors, base, quantization):
    if _dtype(tensors, base + ".trellis") != "I16" or len(_shape(tensors, base + ".trellis") or ()) != 3:
        return None
    tiles_in, tiles_out, _ = _shape(tensors, base + ".trellis")
    return "bf16", 256 * tiles_in * tiles_out


def _plain_stored(tensors, base, quantization):
    rate = {"BF16": "bf16", "F16": "bf16", "F32": "bf16"}.get(_dtype(tensors, base + ".weight"))
    return (rate, math.prod(_shape(tensors, base + ".weight"))) if rate else None


def _fp8_stored(tensors, base, quantization):
    if _dtype(tensors, base + ".weight") not in ("F8_E4M3", "F8_E5M2"):
        return None
    return "fp8", math.prod(_shape(tensors, base + ".weight"))


CSF_FIXED, CSF_EXCEPTIONS = ".weight_scale.nvfp4_csf_fixed", ".weight_scale.nvfp4_csf_exceptions"


def csf_scale_shape(fixed_shape):
    """The [rows, groups] E4M3 scale matrix that ModelOpt's CSF encoding (weight_scale_encoding "csf") compresses
    into U8 base.weight_scale.nvfp4_csf_fixed of shape [rows / 16, 16 * (1 + groups / 2)]: per slab of 16 rows, one
    base byte per row, then each row's 4-bit codes (low nibble first), scale = base + code; U32
    base.weight_scale.nvfp4_csf_exceptions words (position row * groups + col in the low 24 bits, the scale byte in
    the high 8) replace the scales outside a row's window."""
    slabs, width = fixed_shape[-2:]
    return tuple(fixed_shape[:-2]) + (slabs * 16, (width // 16 - 1) * 2)


def _nvfp4_stored(tensors, base, quantization):
    for packed in (".weight_packed", ".weight"):
        shape, scale = _shape(tensors, base + packed), _shape(tensors, base + ".weight_scale")
        if scale is None and _dtype(tensors, base + CSF_FIXED) == "U8":
            scale = csf_scale_shape(_shape(tensors, base + CSF_FIXED))
        elif _dtype(tensors, base + ".weight_scale") != "F8_E4M3":
            continue
        if _dtype(tensors, base + packed) == "U8" and scale[-1] * 16 == shape[-1] * 2:
            return "nvfp4", math.prod(shape) * 2
    return None


def _ct_int_stored(tensors, base, quantization):
    if quant_method(quantization) != "compressed-tensors":
        return None
    if _dtype(tensors, base + ".weight_packed") == "I32":
        bits = int(ct_weight_args(quantization, base).get("num_bits", 4))
        rows, words = _shape(tensors, base + ".weight_packed")[-2:]
        experts = math.prod(_shape(tensors, base + ".weight_packed")[:-2])
        return "bf16", experts * rows * (words * 32 // bits)
    if _dtype(tensors, base + ".weight") == "I8" and base + ".weight_scale" in tensors:
        return "fp8", math.prod(_shape(tensors, base + ".weight"))
    return None


def _awq_stored(tensors, base, quantization):
    if quant_method(quantization) != "awq" or base + ".qweight" not in tensors:
        return None
    cols, packed = _shape(tensors, base + ".qweight")
    return "bf16", cols * packed * 8


def gptq_bits(quantization):
    return int(quantization.get("bits", 4))


def _gptq_stored(tensors, base, quantization):
    if quant_method(quantization) != "gptq" or base + ".qweight" not in tensors:
        return None
    packed, rows = _shape(tensors, base + ".qweight")
    cols = (_shape(tensors, base + ".g_idx") or (packed * 32 // gptq_bits(quantization),))[0]
    return "bf16", rows * cols


def _mlx_stored(tensors, base, quantization):
    if _dtype(tensors, base + ".weight") != "U32" or base + ".scales" not in tensors:
        return None
    found = mlx_settings(quantization, base)
    if found is None:
        return None
    bits, _, mode = found
    rows, words = _shape(tensors, base + ".weight")[-2:]
    elements = math.prod(_shape(tensors, base + ".weight")[:-2]) * rows * words * 32 // bits
    return {"affine": "bf16", "mxfp4": "nvfp4", "nvfp4": "nvfp4", "mxfp8": "fp8"}.get(mode, "bf16"), elements


def _bnb4_stored(tensors, base, quantization):
    if _dtype(tensors, base + ".weight") != "U8" or base + ".weight.absmax" not in tensors:
        return None
    return "bf16", math.prod(_shape(tensors, base + ".weight")) * 2


def _bnb8_stored(tensors, base, quantization):
    if _dtype(tensors, base + ".weight") != "I8" or base + ".SCB" not in tensors:
        return None
    return "fp8", math.prod(_shape(tensors, base + ".weight"))


def _nbits_stored(tensors, base, quantization):
    tensor = tensors.get(base + ".nbits_weight")
    if tensor is None:
        return None
    attributes = getattr(tensor, "attributes", {})
    return "bf16", int(attributes.get("N", 0)) * int(attributes.get("K", 0))


# Each scheme's recogniser, (tensors, base, quantization) -> (rate, elements) or None from headers alone. Checked in
# order; the first whose tensors are present names the matrix. A new scheme is one entry here (and its decoder in
# crit-eval's schemes).
RECOGNISERS = {
    "nvfp4": _nvfp4_stored,
    "fp8": _fp8_stored,
    "int": _ct_int_stored,
    "awq": _awq_stored,
    "gptq": _gptq_stored,
    "mlx": _mlx_stored,
    "bnb4": _bnb4_stored,
    "bnb8": _bnb8_stored,
    "nbits": _nbits_stored,
    "exl3": _exl3_stored,
    "plain": _plain_stored,
}
# The tensor that names each scheme's matrix, for the ceiling's walk over a file's tensors.
PRIMARY = (".weight_packed", ".qweight", ".nbits_weight", ".trellis", ".weight")


def stored(tensors, base, quantization=None):
    """(scheme, rate, elements) of matrix `base` from the tensors' headers ({name: TensorInfo}), or None."""
    for name, recognise in RECOGNISERS.items():
        found = recognise(tensors, base, quantization or {})
        if found:
            return (name,) + tuple(found)
    return None


@dataclass(frozen=True)
class StoredMatrix:
    """How one matrix is stored (matrix_parts; describe): what it holds is named here, what it does not hold is None.

    `shape` is the logical [..., out, in] (leading dimensions for stacked experts); `codes` the tensor of the values
    (nvfp4: U8 E2M1 pairs, low nibble first, [..., out, in / 2]; fp8: F8_E4M3 [..., out, in]; plain: the weight);
    `scales` the tensor of its scales: nvfp4 E4M3 per 16 inputs [..., out, in / 16]; fp8 `scale_granularity`
    "tensor", "row" (one per output row) or "block" (`block` rows x columns), always multipliers. `global_scale`
    (nvfp4) is the FP32 factor, a divisor when `global_divides` (compressed-tensors weight_global_scale) and a
    multiplier otherwise (ModelOpt weight_scale_2): weight = code * scale / global, or code * scale * global.
    `input_scale` names the static activation scale the checkpoint declares for its own inference, with
    `input_divides` alike (compressed-tensors input_global_scale divides, ModelOpt and FP8 input_scale multiply);
    None for dynamic or unquantized activations. `layout` is "compressed-tensors", "modelopt" or None.
    `scale_encoding` says how `scales` holds them where that is not the scheme's own way: "csf", ModelOpt's
    CSF-compressed scales (csf_scale_shape), decoded to E4M3 first; "e8m0", MXFP8's one exponent byte per 32 inputs.
    `global_denominator` (nvfp4 layout "amax-denominator"): the tensor the global factor is divided by, weight = code *
    scale * global / denominator, where `global_scale` holds one amax for each matrix of a stack (shape[:-2]) or one
    for all. `bits` a weight and the `group` of inputs one scale covers: of a matrix in integer or trellis codes, whose
    `shape` is None where its headers do not tell it."""
    base: str
    scheme: str
    layout: str | None
    shape: tuple | None
    codes: str
    scales: str | None = None
    scale_granularity: str | None = None
    block: tuple | None = None
    global_scale: str | None = None
    global_divides: bool = False
    input_scale: str | None = None
    input_divides: bool = False
    scale_encoding: str | None = None
    global_denominator: str | None = None
    bits: float | None = None
    group: int | None = None

    @property
    def format(self):
        """The one name of the stored form, which the projections slot loads it by, the engine's facts carry and the
        kernels are swept for: bf16 (any plain floats, which an engine holds in 16 bits), nvfp4, mxfp8, fp8:channel (a
        scale a row), fp8:tensor, fp8:block, or gguf:<TYPE>. None for a matrix no engine runs as it is stored: a scheme
        that is decoded, or codes without scales of their own (a shard of a table whose scale is stored once)."""
        if self.scheme == "plain":
            return "bf16"
        if self.scheme == "gguf":
            return "gguf:" + self.layout
        if self.scales is None:
            return None
        if self.scale_encoding == "e8m0":
            return "mxfp8" if self.block == MXFP8_BLOCK else None
        return FP8_FORMATS[self.scale_granularity] if self.scheme == "fp8" else self.scheme


FP8_FORMATS = {"row": "fp8:channel", "tensor": "fp8:tensor", "block": "fp8:block"}
MXFP8_BLOCK, E8M0 = (1, 32), ("U8", "F8_E8M0")   # MXFP8's scales: the block of one, and the dtypes that hold them


def fp8_block(quantization, base, shape, scale_shape):
    """The (rows, columns) block of FP8 block scales of shape `scale_shape` over a matrix of `shape`, or None when
    they fit no block: the config's weight_block_size or compressed-tensors' block_structure, else 128 x 128 where
    the scales have that grid, else the block that divides the matrix exactly into the scales' grid (modelopt's MXFP8
    keeps one E8M0 scale per 32 inputs of each row, [rows, columns / 32], its group_size per layer)."""
    rows, cols = shape[-2:]
    grid = tuple(scale_shape[-2:])
    quantization = quantization or {}
    configured = quantization.get("weight_block_size") or ct_weight_args(quantization, base).get("block_structure")
    if configured:
        block = tuple(int(n) for n in configured)
        return block if len(block) == 2 and grid == (-(-rows // block[0]), -(-cols // block[1])) else None
    if grid == (-(-rows // 128), -(-cols // 128)):
        return (128, 128)
    if len(grid) == 2 and all(grid) and rows % grid[0] == 0 and cols % grid[1] == 0:
        return (rows // grid[0], cols // grid[1])
    return None


# Schemes matrix_parts describes; the others are decoded (crit-eval) or converted by the engine instead.
PART_SCHEMES = ("nvfp4", "fp8", "plain")


def matrix_parts(tensors, base, quantization=None):
    """The StoredMatrix of matrix `base` ({name: TensorInfo} headers, the model's quantization config), None when no
    matrix is stored there. SchemeError for a matrix in a scheme outside PART_SCHEMES (stored() names it) or whose
    tensors disagree with its scheme."""
    found = stored(tensors, base, quantization)
    if found is None:
        return None
    name = found[0]
    if name not in PART_SCHEMES:
        raise SchemeError(f"{base}: stored as {name}, which crit describes for decoding, not for running as stored "
                          f"({', '.join(PART_SCHEMES)})")
    quantization = quantization or {}
    compressed = quant_method(quantization) == "compressed-tensors"
    has = lambda suffix: base + suffix in tensors
    if name == "plain":
        return StoredMatrix(base, name, None, _shape(tensors, base + ".weight"), base + ".weight")
    if name == "nvfp4":
        if has(".weight_packed"):
            packed, layout, global_scale, divides = ".weight_packed", "compressed-tensors", ".weight_global_scale", True
            input_scale, input_divides = ".input_global_scale", True
        elif has(".weight_amax"):
            return _amax_denominator(tensors, base)
        else:
            packed, layout, global_scale, divides = ".weight", "modelopt", ".weight_scale_2", False
            input_scale, input_divides = ".input_scale", False
        if not has(global_scale):
            raise SchemeError(f"{base}: NVFP4 {layout} weights without {base}{global_scale}")
        if _elements(tensors, base + global_scale) != 1:
            raise SchemeError(f"{base}{global_scale}: expected one global scale, found shape "
                              f"{list(_shape(tensors, base + global_scale))}")
        shape = _shape(tensors, base + packed)
        csf = not has(".weight_scale") and has(CSF_FIXED)
        return StoredMatrix(base, name, layout, shape[:-1] + (shape[-1] * 2,), base + packed,
                            base + (CSF_FIXED if csf else ".weight_scale"), "group16", None, base + global_scale,
                            divides, base + input_scale if has(input_scale) else None, input_divides,
                            "csf" if csf else None)
    # fp8: per tensor, per row or per block, a multiplier whatever its name (weight_scale_inv included)
    shape = _shape(tensors, base + ".weight")
    scale = ".weight_scale_inv" if has(".weight_scale_inv") else ".weight_scale"
    if not has(scale):
        raise SchemeError(f"{base}: FP8 weights without {base}.weight_scale or {base}.weight_scale_inv")
    scale_shape, block = _shape(tensors, base + scale), None
    exponents = _dtype(tensors, base + scale) in E8M0
    if exponents and len(scale_shape) > 1 and scale_shape[:-1] + (scale_shape[-1] * MXFP8_BLOCK[1],) == shape:
        granularity, block = "block", MXFP8_BLOCK   # of a matrix of 32 inputs too, whose rows have one each
    elif math.prod(scale_shape) == 1:
        granularity = "tensor"
    elif scale_shape in (shape[:-1] + (1,), shape[:-1]):
        granularity = "row"
    else:
        granularity = "block"
        block = fp8_block(quantization, base, shape, scale_shape) if len(shape) >= 2 else None
        if block is None:
            raise SchemeError(f"{base}{scale}: shape {list(scale_shape)} is neither one scale, one per row nor one "
                              f"per block of {list(shape)}")
    layout = "compressed-tensors" if compressed else ("modelopt" if quant_method(quantization) == "modelopt" else None)
    return StoredMatrix(base, name, layout, shape, base + ".weight", base + scale, granularity, block,
                        input_scale=base + ".input_scale" if has(".input_scale") else None,
                        scale_encoding="e8m0" if exponents else None)


def _amax_denominator(tensors, base):
    """The StoredMatrix of NVFP4 weights whose global factor is an amax over a denominator: one amax for each matrix
    of a stack ([experts]) or one for all, and one denominator."""
    amax, denominator = base + ".weight_amax", base + ".weight_outer_scale_denominator"
    if denominator not in tensors:
        raise SchemeError(f"{base}: NVFP4 weights with {amax} and without {denominator}")
    shape = _shape(tensors, base + ".weight")
    if _elements(tensors, denominator) != 1:
        raise SchemeError(f"{denominator}: expected one denominator, found shape {list(_shape(tensors, denominator))}")
    if _elements(tensors, amax) not in (1, math.prod(shape[:-2])):
        raise SchemeError(f"{amax}: expected one amax or one for each of the {math.prod(shape[:-2])} matrices of "
                          f"{list(shape)}, found shape {list(_shape(tensors, amax))}")
    return StoredMatrix(base, "nvfp4", "amax-denominator", shape[:-1] + (shape[-1] * 2,), base + ".weight",
                        base + ".weight_scale", "group16", None, amax, False, global_denominator=denominator)


def _elements(tensors, name):
    return math.prod(_shape(tensors, name))


def describe(tensors, base, quantization=None):
    """The StoredMatrix of matrix `base` whatever its scheme, None where no matrix is stored there: for a reader that
    asks what a checkpoint holds, not how to run it. matrix_parts' for a matrix an engine runs as stored; a GGUF's
    (scheme gguf, its type as the layout); else codes, shape, bits and group alone, as for the codes of a scheme
    matrix_parts knows whose own tensors do not make a matrix (a table's shard, its scale stored once for all)."""
    found = stored(tensors, base, quantization)
    if found is None:
        tensor = tensors.get(base + ".weight")
        type_ = TYPE_BY_NAME.get(tensor.dtype) if tensor is not None else None
        if type_ is None or not type_.quantized:
            return None
        return StoredMatrix(base, "gguf", type_.name, tuple(tensor.shape), tensor.name)
    scheme, _, elements = found
    if scheme in PART_SCHEMES:
        try:
            return matrix_parts(tensors, base, quantization)
        except SchemeError:
            pass
    codes = next(tensors[base + suffix] for suffix in PRIMARY if base + suffix in tensors)
    shape = _logical_shape(codes, scheme, elements)
    scales, group = _shape(tensors, base + ".scales") or _shape(tensors, base + ".weight_scale"), None
    if shape is not None and scales is not None and len(scales) > 1:   # AWQ's and GPTQ's are [in / group][out]
        group = shape[-1] // scales[0 if scheme in ("awq", "gptq") else -1]
    return StoredMatrix(base, scheme, None, shape, codes.name, bits=codes.nbytes * 8 / elements, group=group)


def _logical_shape(codes, scheme, elements):
    """[..., out, in] of a matrix of `elements` weights whose codes are `codes`, None where its header does not tell."""
    dims = tuple(codes.shape)
    if scheme == "bnb4":   # one column of bytes: the shape is in a JSON tensor beside it
        return None
    if scheme == "nbits":
        return int(codes.attributes["N"]), int(codes.attributes["K"])
    if scheme == "exl3":   # [in / 16][out / 16][words]
        return 16 * dims[1], 16 * dims[0]
    if scheme == "awq":    # [in][out / 8]
        return elements // dims[0], dims[0]
    if scheme == "gptq":   # [in * bits / 32][out]
        return dims[1], elements // dims[1]
    return dims[:-1] + (elements // math.prod(dims[:-1]),)


def matrices(tensors, quantization=None):
    """{base: StoredMatrix} of every weight matrix (two dimensions or more) under the headers `tensors` (describe)."""
    found = {}
    for name, tensor in tensors.items():
        suffix = next((suffix for suffix in PRIMARY if name.endswith(suffix)), None)
        if suffix is not None and len(tensor.shape) > 1:
            matrix = describe(tensors, name[:-len(suffix)], quantization)
            if matrix is not None:
                found[matrix.base] = matrix
    return found
