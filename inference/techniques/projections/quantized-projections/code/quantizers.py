"""The activations' quantizers in torch, and the layouts of NVFP4 blocks: E4M3 rows by a scale of their own, MXFP8's
groups of 32 by powers of two, NVFP4's blocks of 16 under the matrix's input scale. They give mma-rows' and
fp8-block-rows' codes bit for bit, so a matrix multiplies the same activations with those kernels and without. The
constant tables live on the device once (constants: no host copy a call), so a step that quantizes with them can be
captured in a CUDA graph."""

import math
from crit_plugins.device import device_key

E4M3_MAX, E2M1_MAX = 448.0, 6.0

# E2M1 magnitudes of codes 0..7, the boundaries between them and those whose tie rounds up (to the even code).
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
TIES_UP = (0.75, 1.75, 3.5)
_CONSTANTS = {}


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


MX_GROUP = 32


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


def nvfp4_row_scales(x):
    """[tokens]: one over the input scale each activation row takes of its own, 6 x 448 over its largest |value|, the
    scale with which its largest block's is E4M3's largest."""
    return (x.float().abs().amax(dim=-1) / (6 * E4M3_MAX)).clamp(min=1e-30)


def own_scale_nvfp4_rows(x, module):
    """Activation rows in NVFP4 each under its own input scale (nvfp4_row_scales): (codes, tiled block scales, row
    scales), a row's values its codes' times its row scale, by mma-rows' quantizer in one kernel (module)."""
    import torch
    from . import device_nvfp4
    x = device_nvfp4._aligned(x)
    tokens, columns = x.shape
    codes = torch.empty(tokens, columns // 2, dtype=torch.uint8, device=x.device)
    scales = torch.empty(math.ceil(tokens / 128) * 128 * math.ceil(columns / 64) * 4, dtype=torch.uint8,
                         device=x.device)
    row_scale = torch.empty(tokens, dtype=torch.float32, device=x.device)
    module.quantize_nvfp4_rows(x, codes, scales, row_scale)
    return codes, scales, row_scale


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
