"""The plain projection: a dense matrix, y[t][n] = fsum(W[n][k] * x[t][k]) as the host form; on the device, a BF16
matrix multiplied by torch (cuBLAS). cuBLAS picks its kernel by the row count, so a call of up to DECODE_ROWS rows
(decode rows, verify windows) multiplies one row at a time: each row's bits are those of the row alone, as the
projections slot's device form promises, at the cost of reading the matrix once a row. Prompt rows (option prompt):
gemm, one GEMM of the chunk's rows (the fast path: its sums follow the row count, repeatable); rows, one row a call as
a decode row is (each prompt row the bits of the same row decoded, exact, at a decode row's cost); auto, the default,
rows where the engine's configuration asks exact prompt rows or more (crit_plugins.kernels.asks) and gemm otherwise.
Its matmul does no host work and allocates only through torch, so captured decode rounds run it
(rounds:projections), and so do captured prompt chunks (prompts:projections) on the gemm path. On the rows path a chunk
is a launch a row and matrix, too many to capture: its prompts run eager."""
import math

from crit_plugins.arithmetic import Arithmetic, Path, compute, levels, one_row_a_call, row_invariance
from crit_plugins.device import DECODE_ROWS   # the slot's decode rows (Core's contract), one definition

PROMPTS = ("auto", "gemm", "rows")


def _gemm(x, matrix, out_dtype):
    """BF16 rows x times the matrix in one GEMM, in BF16 or in out_dtype (FP32 for logits) from the same FP32 sums."""
    import torch
    if out_dtype is None or out_dtype == torch.bfloat16:
        return torch.nn.functional.linear(x, matrix)
    if not x.is_cuda:   # torch has no CPU kernel for a BF16 GEMM into FP32: the same BF16 products in FP32
        return (x.float() @ matrix.float().t()).to(out_dtype)
    return torch.mm(x, matrix.t(), out_dtype=out_dtype)


GEMM = Path("gemm", Arithmetic("bf16"), _gemm)   # its order follows the call: cuBLAS picks its kernel by the row count
ROWS = one_row_a_call(GEMM, "rows")


def prompt_path(option):
    """The prompt rows' path an option takes: gemm or rows, auto following the level the engine asks of its prompt
    rows (rows where that is exact or declared: only one row a call has the decode rows' bits)."""
    if option not in PROMPTS:
        raise ValueError(f"projections-dense: prompt is one of {', '.join(PROMPTS)}, not {option!r}")
    if option != "auto":
        return option
    from crit_plugins.exactness import keeps
    from crit_plugins.kernels import asks
    asked = asks("prompt")
    return "rows" if asked is not None and keeps("prompt", asked, "exact") else "gemm"


class DenseProjections:
    def __init__(self, prompt="auto"):
        self.prompt = prompt_path(prompt)
        self.paths = {"decode": (ROWS,), "prompt": (ROWS if self.prompt == "rows" else GEMM,)}   # every matrix's

    def prepare(self, rows):
        rows = [[float(v) for v in row] for row in rows]
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("a nonempty rectangular matrix")
        return rows

    def project(self, weight, activations):
        if any(len(x) != len(weight[0]) for x in activations):
            raise ValueError("activation width differs from the matrix columns")
        return [[math.fsum(w * a for w, a in zip(row, x)) for row in weight] for x in activations]

    def dense(self, weight):
        return [list(row) for row in weight]

    def load(self, tensors, format, role=None, encode=None):
        """The device form: a BF16 matrix [out][in] from a 16- or 32-bit weight (whatever its role). encode (a
        draft-only matrix's re-encoding) other than bf16 is quantized-projections'."""
        import torch
        if format != "bf16":
            raise ValueError(f"projections-dense loads bf16 matrices; {format} is quantized-projections'")
        if encode not in (None, "bf16"):
            raise ValueError(f"projections-dense keeps matrices bf16; re-encoding to {encode} is quantized-projections'")
        return tensors["weight"].to(torch.bfloat16).contiguous()

    def matmul(self, x, matrix, out_dtype=None, *, prompt):
        """y = x W^T in BF16, or in out_dtype (FP32 for logits) from the same FP32 sums. prompt (required, the rows'
        phase): True, a prompt chunk, which multiplies as one GEMM at every length (a short one is not split into
        decode rows) on the gemm path, and one row a call, each row as it is decoded, on the rows path; False, decode
        rows, at most DECODE_ROWS a call, each row's bits its own."""
        import torch
        if not prompt:
            from crit_plugins.device import decode_call
            decode_call(x.shape[0], DECODE_ROWS, "projections-dense")
        return compute(self.paths["prompt" if prompt else "decode"], x.to(torch.bfloat16), matrix, out_dtype)

    def round_problems(self, prompt=False):
        """Why a captured prompt chunk cannot run its products (crit_plugins.captures): the rows path's launches."""
        return ["prompt rows takes a launch a row, too many for a captured chunk"] if prompt and self.prompt == "rows" \
            else []

    def weights(self, matrix):
        """What a product of the matrix reads (projections:weights): the matrix."""
        return [matrix]

    def facts(self):
        """Calls of up to DECODE_ROWS rows keep each row's bits; what its prompt rows keep follows from the paths."""
        return {"row_invariance": row_invariance(DECODE_ROWS, self.exactness()["prompt"])}

    def exactness(self):
        """The level its rows keep (crit_plugins.exactness; Core compares it with the level the configuration asks), as
        their paths compute them (crit_plugins.arithmetic.levels)."""
        return levels(self.paths)


def create(context, options, parts):
    return DenseProjections(options.get("prompt", "auto"))
