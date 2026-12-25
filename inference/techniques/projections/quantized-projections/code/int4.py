"""INT4 matrices with a zero point a group, as AWQ and GPTQ checkpoints store them, repacked at load into crit's rows
(format int4_zp):

    awq   qweight int32 [in][out / 8] (AWQ's nibble order 0, 2, 4, 6, 1, 3, 5, 7), qzeros int32 [in / group][out / 8]
          (the same order), scales FP16 [in / group][out]
    gptq  qweight int32 [in / 8][out] (eight inputs a word in sequence), qzeros int32 [in / group][out / 8] (zero =
          stored + zero_offset: 1 for checkpoints that store zero - 1, GPTQ's original format, the default; a
          tensor or int zero_offset 0 for those that store the zero), scales FP16 [in / group][out], g_idx [in]
          optional (act order: the inputs sorted by group, x permuted to match on every call)

A value is (code - zero) * scale; decode rows and prompt rows multiply 16-bit activations (W4A16)."""

INT4_FORMATS = ("awq", "gptq")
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
