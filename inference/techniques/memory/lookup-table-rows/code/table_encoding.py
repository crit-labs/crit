"""How a lookup table is held (the embeddings plugins' `rows` option), and its rows re-encoded once as it is loaded.

A lookup reads a few rows a token, never the whole table, so a table's format does not set a step's speed the way a
matrix's does: a row of a few kilobytes costs about the same gathered on the device, over the link from host memory or
as one random read of a disk (a disk reads a page of at least 4 KiB whatever the row's bytes), and a quantized row
must be decoded on top. What the format changes is capacity: a table a quarter of the size can live in a faster place
(the device instead of host memory, host memory instead of files) and leaves the device's memory to the KV, and a
table in files reads fewer pages and keeps more of itself in the page cache. So a table is held in BF16 unless its
engine asks for capacity:

- bf16 (the default): a table stored in 16 or 32 bits is held as BF16 (F16 and F32 rounded once to the dtype every
  model computes with: an F32 table is half the bytes). A table the checkpoint stores quantized (NVFP4, FP8, a GGUF
  block format) is held as stored and decoded on lookup: decoding it once would give the same values in two to four
  times the bytes.
- stored: every table as the checkpoint stores it (an F32 table in FP32, an F16 one in FP16).
- fp8: a table stored in 16 or 32 bits re-encoded to E4M3 codes with one FP32 scale a row (format fp8:row: about half
  of BF16's bytes); a table stored quantized as stored.
- nvfp4: a table stored in 16 or 32 bits re-encoded to NVFP4 (E2M1 codes, an E4M3 scale per 16 values and one global
  scale: about a quarter of BF16's bytes; a table whose rows are not whole blocks of 16 values is held in BF16); a
  table stored quantized as stored.

The encoders are crit_plugins.encodings' (the projections' re-encodings of a head or trunk, code for code), run a
chunk of rows at a time so a table larger than any one buffer re-encodes as it streams from its files."""

ENCODINGS = ("bf16", "stored", "fp8", "nvfp4")
CHUNK_BYTES = 64 << 20   # the stored rows re-encoded at once
STORED_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}   # checkpoint dtypes a table re-encodes from


def _check(encoding):
    if encoding not in ENCODINGS:
        raise ValueError(f"a table is held as one of {', '.join(ENCODINGS)}, not {encoding!r}")


def held(encoding, dtype, format, width):
    """(format, dtype) a table stored as rows of `dtype` (format None) or in `format` is held in under `encoding`:
    format None (rows of the returned dtype), "fp8:row" or "nvfp4" (rows decoded to the returned dtype, BF16)."""
    import torch
    _check(encoding)
    if format is not None or encoding == "stored" or dtype not in (torch.float16, torch.float32, torch.bfloat16):
        return format, dtype
    if encoding == "fp8":
        return "fp8:row", torch.bfloat16
    if encoding == "nvfp4" and width % 16 == 0:
        return "nvfp4", torch.bfloat16
    return None, torch.bfloat16


def row_bytes(format, width, dtype):
    """The bytes of each part of a row held as `format` ([codes, scales] for the quantized formats)."""
    import torch
    if format == "fp8:row":
        return [width, 4]
    if format == "nvfp4":
        return [width // 2, width // 16]
    return [width * torch.empty(0, dtype=dtype).element_size()]


def held_bytes(encoding, stored, rows, width, nbytes):
    """The bytes a table of `rows` rows of `width` values is held in: stored as `stored` (a checkpoint dtype name: BF16,
    F16 or F32; any other name is a table stored quantized, held as stored) in `nbytes`."""
    import torch
    _check(encoding)
    if stored not in STORED_DTYPES:
        return int(nbytes)
    format, dtype = held(encoding, getattr(torch, STORED_DTYPES[stored]), None, width)
    return int(rows) * sum(row_bytes(format, width, dtype))


def changes(encoding, dtype, format, width):
    """Whether `encoding` holds the table otherwise than it is stored."""
    return held(encoding, dtype, format, width) != (format, dtype)


def tensor_chunks(rows):
    """chunks() over a tensor's rows ([n][width]), CHUNK_BYTES of them at a time."""
    step = max(1, CHUNK_BYTES // max(1, rows.shape[1] * rows.element_size()))

    def chunks():
        for first in range(0, rows.shape[0], step):
            yield rows[first:first + step]
    return chunks


def file_chunks(files, width, dtype):
    """chunks() over the rows of files ([(path, offset, rows)], rows of `width` values of `dtype` in id order), read
    CHUNK_BYTES at a time as CPU tensors."""
    import torch
    size = width * torch.empty(0, dtype=dtype).element_size()
    step = max(1, CHUNK_BYTES // size)

    def chunks():
        for path, offset, rows in files:
            with open(path, "rb", buffering=0) as handle:
                handle.seek(offset)
                for first in range(0, rows, step):
                    count = min(step, rows - first)
                    data = bytearray(count * size)
                    view, at = memoryview(data), 0
                    while at < len(data):
                        got = handle.readinto(view[at:])
                        if not got:
                            raise ValueError(f"{path} ends before its {rows} rows of {size} bytes from {offset}")
                        at += got
                    yield torch.frombuffer(data, dtype=dtype).view(count, width)
    return chunks


def global_scale(chunks):
    """NVFP4's global scale over every row of chunks(): FP32(6 * 448 / amax) (1 for a table of zeros), as
    crit_plugins.encodings.encode takes it; ValueError for a table with values that are not finite."""
    import torch
    from crit_plugins.encodings import E2M1_MAX, E4M3_MAX
    amax = 0.0
    for chunk in chunks():
        values = chunk.float()
        if not bool(torch.isfinite(values).all()):
            raise ValueError("a table with values that are not finite does not re-encode")
        amax = max(amax, float(values.abs().max())) if values.numel() else amax
    return float(torch.tensor(E2M1_MAX * E4M3_MAX / amax if amax > 0 else 1.0, dtype=torch.float32))


def encode(chunk, format, dtype, g=None):
    """One chunk of stored rows ([n][width]) as the parts of the rows held as (format, dtype): uint8 tensors [n][part
    bytes] (row_bytes) on the chunk's device. g: NVFP4's global scale (global_scale)."""
    import torch
    if format is None:
        return [chunk.to(dtype).contiguous().view(torch.uint8).view(chunk.shape[0], -1)]
    from crit_plugins import encodings
    if format == "fp8:row":
        found, _ = encodings.encode({"weight": chunk}, "bf16", "fp8")   # bf16: any 16 or 32-bit dtype, read exactly
        return [found["weight"].view(torch.uint8), found["scale"].contiguous().view(torch.uint8).view(-1, 4)]
    if format == "nvfp4":
        codes, scales = encodings.nvfp4_blocks(chunk.to(torch.float64), g)
        return [codes, scales]
    raise ValueError(f"a table re-encodes to fp8:row or nvfp4, not {format!r}")


def encoded(chunks, format, dtype, sinks):
    """Every chunk of chunks() encoded, each part's rows handed in order to its sink (sinks[i](rows) for part i).
    Returns the table's scale (a multiplier: NVFP4's 1 / g, else 1.0)."""
    g = global_scale(chunks) if format == "nvfp4" else None
    for chunk in chunks():
        for sink, part in zip(sinks, encode(chunk, format, dtype, g)):
            sink(part)
    return 1.0 / g if g is not None else 1.0
