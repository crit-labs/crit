"""gguf-projections: the projections slot over a GGUF checkpoint's matrices as stored (code/host.py's host form, Core's
decoders as the reference), on the device on crit's kernel gguf-rows.

A model plugin reads a matrix's stored bytes with crit_core.model.gguf_blocks.GgufTensors and loads it here as format
"gguf:<TYPE>" (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, Q1_0, Q2_0) with tensors {"weight": uint8 [N][row bytes]}, or a stack of
experts [E][N][row bytes] (matmul_experts); a GGUF file's dense tensors (F32, F16, BF16) load as "bf16". Decode rows
(prompt=False, at most DECODE_ROWS a call) run gguf-rows' gemv: int8 activations per 32 values against the stored
blocks, each row's bits its own. Prompt rows (prompt=True) take the `prompt` option: dequantize (the matrix decoded to
BF16 a call, cuBLAS's GEMM; fastest today) or exact (gguf-rows' gemm: every prompt row with the bits it has as a
decode row); auto, the default, is dequantize where the engine's configuration asks repeatable prompt rows or
nothing and exact where it asks more (its exactness, crit_plugins.kernels.asks). Where the kernel cannot be built
here, the stored values decoded on the host at load (Core's exact decoders) run as a BF16 matrix through torch, one
row a call for decode rows, and the facts say so.

Dense matrices (bf16, and the fallback's decoded ones) take the same two paths: with prompt dequantize, decode rows
one row a call through torch and prompt rows cuBLAS's GEMM (repeatable); with prompt exact, every row with the bits
it has as a decode row, on crit's kernel mma-rows where it builds and takes the matrix (decode rows its decode tile,
prompt rows its prompt tile with the decode tile's bits: the BF16 pair quantized-projections' prompt_gemm tile runs
for a checkpoint's stored BF16 matrices, both at the K splits mma-rows gives the matrix), else one row a call through
torch for prompt rows too (the decode rows' call, so their bits; slower, and the facts' dense_paths say so)."""
from functools import partial
from pathlib import Path as FilePath

from .gguf.host import GgufWeight, check_rows, dense_rows, encode_q8_0, project_rows

from crit_plugins.arithmetic import Arithmetic, Path, compute, levels, one_row_a_call, row_invariance
from crit_plugins.device import DECODE_ROWS   # the slot's decode rows (Core's contract), one definition
from crit_plugins.exactness import lowest

PROMPTS = ("auto", "dequantize", "exact")


def _mm(x16, w):
    """x16 [M][K] times w [N][K]^T, both BF16, in FP32: cuBLAS's FP32 sums on CUDA; on the CPU the BF16 values (exact in
    FP32) multiplied in FP32."""
    import torch
    if x16.is_cuda:
        return torch.mm(x16, w.t(), out_dtype=torch.float32)
    return torch.mm(x16.float(), w.float().t())


def _torch(x16, matrix, out_dtype):
    """Rows times a dense matrix in one GEMM."""
    import torch
    return _mm(x16, matrix.dense).to(out_dtype or torch.bfloat16)


def _dequantized(kernel, x16, matrix, out_dtype):
    """Rows times a matrix on gguf-rows decoded to BF16 for the call, in one GEMM."""
    import torch
    return _mm(x16, kernel.dequantize(matrix.kernel)).to(out_dtype or torch.bfloat16)


def _stored(product, x16, matrix, out_dtype):
    """Rows through gguf-rows' `product` (gemv, gemm) over the stored blocks."""
    import torch
    return product(x16, matrix.kernel).to(out_dtype or torch.bfloat16)


def _tiled(product, x16, matrix, out_dtype):
    """Rows through mma-rows' BF16 tiles (`product`: mm_rows, mm_prompt) in FP32, at the matrix's splits of K."""
    import torch
    x16 = x16.contiguous()
    if x16.data_ptr() % 16:
        x16 = x16.clone()
    out = torch.empty(x16.shape[0], matrix.rows, dtype=torch.float32, device=x16.device)
    return product(x16, matrix.dense, out, "bf16", splits=matrix.splits).to(out_dtype or torch.bfloat16)


class GgufMatrix:
    """A loaded matrix: format "gguf" with the kernel's matrix (`kernel`) or the host-decoded BF16 values (`dense`,
    the fallback), or format "bf16" with `dense`; the K splits of a dense one on mma-rows' tiles, and the paths its rows
    take (crit_plugins.arithmetic; GgufProjections._paths)."""
    splits = paths = None

    def __init__(self, format, rows, columns, kernel=None, dense=None, type=None):
        self.format, self.rows, self.columns = format, rows, columns
        self.kernel, self.dense, self.type = kernel, dense, type

    @property
    def path(self):
        """A dense matrix's prompt path for the facts (dense_paths): tile, rows or torch; None on gguf-rows."""
        return None if self.kernel is not None else self.paths["prompt"][-1].kernel


class GgufProjections:
    def __init__(self, context, options):
        import torch
        # the context's device, else CUDA where the host has it and the CPU (the fallback) where it does not
        self.device = getattr(context, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")
        self.prompt = options.get("prompt", "auto")
        if self.prompt not in PROMPTS:
            raise ValueError(f"gguf-projections: prompt is one of {', '.join(PROMPTS)}, not {self.prompt!r}")
        from crit_plugins.kernels import asks, load_kernel
        if self.prompt == "auto":
            # The fastest prompt path that keeps the level the engine asks of its prompt rows: cuBLAS's GEMM over the
            # decoded matrix follows the row count (repeatable); gguf-rows' gemm has the decode rows' bits.
            self.prompt = "dequantize" if asks("prompt") in (None, "repeatable") else "exact"
        import torch
        # gguf-rows on a CUDA device; on the CPU the fallback (the host-decoded values through torch)
        cuda = torch.device(self.device).type == "cuda"
        folder = FilePath(__file__).parent
        self.kernel = load_kernel("gguf-rows", folder=folder) if cuda else None
        # Dense matrices' exact rows on CUDA: mma-rows' BF16 decode tile and its prompt tile with the same bits.
        self.tile = load_kernel("mma-rows", folder=folder) if cuda and self.prompt == "exact" else None
        self.formats = set()
        self.levels = {"decode": None, "prompt": None}   # the level the matrices loaded so far keep in each phase
        self.dense_paths = set()
        self.shapes = set()   # (N, K, format) of every matrix loaded, for crit kernels sweep --matrices

    # The host form (code/host.py): Q8_0 blocks of a dense matrix, exact sums over the stored values.
    def prepare(self, rows):
        k = len(rows[0]) if rows and rows[0] else 0
        return GgufWeight(encode_q8_0(rows), 8, k)

    def project(self, weight, activations):
        return project_rows(weight, activations)

    def dense(self, weight):
        return dense_rows(weight)

    # The device form.
    def load(self, tensors, format, role=None, encode=None):
        """A matrix on the device from its stored tensors: "gguf:<TYPE>" with weight uint8 [N][row bytes] (or
        [experts][N][row bytes]), or "bf16" with a 16- or 32-bit weight [out][in]."""
        import numpy as np
        import torch
        from crit_core.model.gguf_blocks import TYPES, stored_values
        if encode is not None:
            raise ValueError("gguf-projections keeps matrices as stored: re-encoding is quantized-projections'")
        weight = tensors["weight"]
        if format == "bf16":
            w = torch.as_tensor(weight).to(device=self.device, dtype=torch.bfloat16).contiguous()
            self.formats.add("bf16")
            return self._routed(GgufMatrix("bf16", w.shape[0], w.shape[1], dense=w))
        name = format.split(":", 1)[1] if format.startswith("gguf:") else None
        if name not in TYPES:
            raise ValueError(f"gguf-projections loads gguf:<TYPE> ({', '.join(TYPES)}) or bf16 matrices, not {format!r}")
        type_id = TYPES[name]
        raw = np.ascontiguousarray(np.asarray(weight.cpu() if torch.is_tensor(weight) else weight, dtype=np.uint8))
        from crit_core.model.gguf_blocks import BLOCKS
        values, size = BLOCKS[type_id]
        if raw.ndim not in (2, 3) or raw.shape[-1] % size or not raw.shape[-1]:
            raise ValueError(f"gguf-projections: {name} rows of {raw.shape[-1:]} bytes are no whole number of the "
                             f"format's {size}-byte blocks")
        k = raw.shape[-1] // size * values
        check_rows(GgufWeight(raw, type_id, k))
        self.formats.add(name)
        n = raw.shape[-2]
        self.shapes.add((n, k, name))
        if self.kernel is not None:
            blocks = torch.from_numpy(raw).to(self.device)
            return self._routed(GgufMatrix("gguf", n, k, kernel=self.kernel.GgufMatrix(blocks, type_id, k),
                                           type=type_id))
        # The fallback: the stored values, decoded exactly on the host, as BF16 on the device.
        flat = raw.reshape(-1, raw.shape[-1])
        values = torch.from_numpy(stored_values(flat, type_id, k)).reshape(*raw.shape[:-1], k)
        return self._routed(GgufMatrix("gguf", n, k, type=type_id,
                                       dense=values.to(device=self.device, dtype=torch.bfloat16).contiguous()))

    def _routed(self, matrix):
        """The matrix with its paths, and what the facts say of them."""
        decode, prompt = self._paths(matrix)
        matrix.paths = {"decode": (decode,), "prompt": (prompt,)}
        self.levels = lowest([self.levels, levels(matrix.paths, self.call_rows(matrix))])
        if matrix.kernel is None:
            self.dense_paths.add(matrix.path)
        return matrix

    def _paths(self, matrix):
        """(decode, prompt): the paths of a matrix's rows. On gguf-rows, its gemv, and with prompt exact its gemm in the
        same declared order, else one GEMM over the decoded values. Dense: with prompt exact mma-rows' decode and prompt
        tiles at one split of K where the kernel is here and takes the shape (K a multiple of its step; an expert stack
        is not tiled), else one row a call; with dequantize one row a call and one GEMM."""
        from crit_plugins.kernels import order
        exact = self.prompt == "exact"
        if matrix.kernel is not None:
            def stored(product):
                return Path(f"gguf-rows {product}", Arithmetic("int8", **order("gguf-rows", product)),
                            partial(_stored, getattr(self.kernel, product)), DECODE_ROWS if product == "gemv" else None)
            return stored("gemv"), stored("gemm") if exact else \
                Path("dequantize", Arithmetic("bf16", weights="bf16"), partial(_dequantized, self.kernel))
        gemm = Path("torch", Arithmetic("bf16"), _torch)
        row = one_row_a_call(gemm, "rows")
        if exact and self.tile is not None and matrix.dense.dim() == 2 and \
                self.tile.eligible(matrix.rows, matrix.columns):
            matrix.splits = self.tile.order_splits(matrix.rows, matrix.columns, "bf16")
            return tuple(Path("tile", Arithmetic("bf16", **order("mma-rows", structure, matrix.splits)),
                              partial(_tiled, product), rows)
                         for structure, product, rows in (("decode-tile", self.tile.mm_rows, self.tile.MAX_ROWS),
                                                          ("prompt-tile", self.tile.mm_prompt, None)))
        return row, row if exact else gemm

    def matmul(self, x, matrix, out_dtype=None, *, prompt):
        """y = x W^T in BF16 (or out_dtype). prompt (required, the rows' phase): False, decode rows, at most
        call_rows(matrix) a call, each row's bits its own; True, a prompt chunk of any length."""
        import torch
        if x.shape[-1] != matrix.columns:
            raise ValueError(f"activations of width {x.shape[-1]} for a matrix of {matrix.columns} columns")
        if not prompt:
            from crit_plugins.device import decode_call
            decode_call(x.shape[0], self.call_rows(matrix), "gguf-projections")
        return compute(matrix.paths["prompt" if prompt else "decode"], x.to(torch.bfloat16), matrix, out_dtype)

    def call_rows(self, matrix):
        """The most rows a decode call of the matrix takes, each row's bits those of the row alone (projections:call-rows):
        the tile's where mma-rows multiplies it, else DECODE_ROWS (gguf-rows' gemv, or one row at a time)."""
        return max(DECODE_ROWS, matrix.paths["decode"][-1].rows)

    def weights(self, matrix):
        """What a decode product of the matrix reads (projections:weights): its stored blocks, or its dense values."""
        return [matrix.dense if matrix.kernel is None else matrix.kernel.blocks]

    def matmul_experts(self, x, matrix, ids, out_dtype=None):
        """Row t times expert ids[t] of a stack loaded from [experts][N][row bytes] (up to DECODE_ROWS rows), each
        row's bits those of the plain call on its expert."""
        import torch
        if x.shape[0] > DECODE_ROWS:
            raise ValueError(f"matmul_experts takes up to {DECODE_ROWS} rows, not {x.shape[0]}")
        dtype = out_dtype or torch.bfloat16
        if matrix.kernel is not None:
            ids32 = ids.to(device=x.device, dtype=torch.int32).contiguous()
            return self.kernel.gemv(x.to(torch.bfloat16), matrix.kernel, ids32).to(dtype)
        x16 = x.to(torch.bfloat16)
        return torch.cat([_mm(x16[t:t + 1], matrix.dense[int(e)]) for t, e in enumerate(ids.tolist())]).to(dtype)

    def exactness(self):
        """The level the loaded matrices' rows keep (crit_plugins.exactness; Core compares it with the level the
        configuration asks): the lowest of theirs, as their paths compute them (crit_plugins.arithmetic.levels). None
        for both phases before a matrix is loaded."""
        return dict(self.levels)

    def facts(self):
        return {"row_invariance": row_invariance(DECODE_ROWS, self.levels["prompt"]),
                "gguf_formats": sorted(self.formats), "prompt": self.prompt if self.kernel is not None else "fallback",
                **({"dense_paths": sorted(self.dense_paths)} if self.dense_paths else {}),
                **({"matrices": [{"N": n, "K": k, "format": f} for n, k, f in sorted(self.shapes)]}
                   if self.shapes else {})}


def create(context, options, parts):
    return GgufProjections(context, options)
