"""A stored matrix encoded again at load (load's encode): from its bf16 or fp8 values to nvfp4 (an E4M3 scale per 16
values, one FP32 global scale, nvfp4.py's rule) or fp8 (E4M3 codes, one FP32 scale a row), which cuts the bytes a step
reads of it. The encoders are torch operations in FP64 and give nvfp4.py's codes and scales exactly."""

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
