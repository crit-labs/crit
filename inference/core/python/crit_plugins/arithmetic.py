"""The paths a projections plugin multiplies a row on, and what follows from them.

A plugin multiplies a matrix's rows on one of several paths, by the rows' phase and their number: a kernel of crit's,
the provider's, a whole chunk in one launch or a row a call. Whether a row keeps its bits in another call, at another
chunk length, or between a prompt and a decode step is no property to state beside the paths. It follows from what
each path computes: the values it multiplies and the order it adds a row's terms in (Arithmetic). So a plugin names a
matrix's paths once, where it loads the matrix ({"decode": (Path, ...), "prompt": (Path, ...)}, the paths of short
calls first), and reads the rest off them: the path a call takes (pick, compute), the rows a decode call may hold
(alike), the level its rows keep (levels, on crit_plugins.exactness's scale) and what its facts say of it
(row_invariance).

An order belongs to the matrix and the kernel, never to the call. A path whose order follows the call (a provider that
picks its kernel by the row count, a split of K by the chunk's length) has none to name: its order is None and its
rows are repeatable, no more. crit's kernels state their structures' orders in kernel.json, which
crit_plugins.kernels.order reads.

A plugin that computes rows another way (attention, experts, norms, a model's block) names what computes them the same
way, by phase, and reads its levels off that: kept(decode, prompt), with ALONE, CALL and DECLARED for the common ones.
No plugin writes a level down.
"""
from typing import Any, Callable, NamedTuple, Optional

from .device import DECODE_ROWS
from .exactness import keeps


class Arithmetic(NamedTuple):
    """What a path computes of a row. Two paths of equal Arithmetic whose order is named give a row the same bits."""
    activations: str         # what the row is multiplied as: bf16, fp16, fp8, mxfp8, nvfp4
    order: Any = None        # the order its terms are added in, a hashable name; None: it follows the call
    weights: str = "exact"   # what the matrix is multiplied as: its stored values, or a format they are rounded to
    sums: str = "fp32"       # the precision the terms are added in
    declared: bool = False   # whether the order is a kernel's declared one (crit_plugins.exactness)


class Path(NamedTuple):
    """One way to compute a call of a matrix's rows."""
    kernel: str                 # its name in the facts
    arithmetic: Arithmetic
    run: Callable               # run(x, matrix, out_dtype) -> the product
    rows: Optional[int] = None  # the most rows a run takes (None: any number); compute() cuts a longer call
    form: Optional[str] = None  # the form it reads the rows in where they carry it (crit_plugins.quantized)
    crit_holds_nothing = True   # names and the plugin's own functions: unobserve and the census never walk it


def pick(paths, rows):
    """The path a call of `rows` rows takes: the first that takes so many, else the last."""
    for path in paths:
        if path.rows is None or rows <= path.rows:
            return path
    return paths[-1]


def compute(paths, x, matrix, out_dtype=None):
    """The product of rows x with `matrix`: on the path a call of so many takes, in runs of the rows that one takes."""
    count = x.shape[0]
    path = pick(paths, count)
    if path.rows is None or count <= path.rows:
        return path.run(x, matrix, out_dtype)
    import torch
    from .quantized import rows
    return torch.cat([path.run(rows(x, at, at + path.rows), matrix, out_dtype) for at in range(0, count, path.rows)])


def one_row_a_call(path, kernel):
    """`path` taken a row at a time, as `kernel` in the facts: a row's order is then its own, the one the path gives a row
    alone where its order follows the call."""
    how = path.arithmetic
    if how.order is None:
        how = how._replace(order=("one row a call", path.kernel))
    return Path(kernel, how, path.run, 1)


SLAB = 64   # the rows a call of in_slabs() holds on a GPU: a decode row costs about what it costs by itself, a long chunk
#             about what one call of it does (RTX 5090, 128 heads of 64 by 512: 27 us against 24, 3.3 ms against 2.9)


def in_slabs(fn, x):
    """fn over rows x, a product of a library, each row with the bits it has alone: decoded, in a chunk of any length or
    beside other requests. On a GPU every call holds SLAB rows, zeros past the last: the library picks its kernel by a
    call's shape, so one shape is one kernel, and a row's sums do not follow its place in it. On the CPU, whose
    libraries split a call's rows among threads, a row a call."""
    import torch
    count, slab = x.shape[0], SLAB if x.is_cuda else 1
    if count % slab:
        x = torch.cat([x, x.new_zeros((slab - count % slab, *x.shape[1:]))])
    found = [fn(rows) for rows in x.split(slab)]
    return (found[0] if len(found) == 1 else torch.cat(found))[:count]


def slabs_a_call(path, kernel):
    """`path` taken in calls of one row count (in_slabs), as `kernel` in the facts: a row's order is then its own."""
    def run(x, matrix, out_dtype):
        return in_slabs(lambda rows: path.run(rows, matrix, out_dtype), x)
    return Path(kernel, path.arithmetic._replace(order=("calls of one row count", path.kernel)), run)


def reached(paths, rows=None):
    """The paths that calls of 1 to `rows` rows take (None: of any number)."""
    found = []
    for path in paths:
        found.append(path)
        if path.rows is None or (rows is not None and rows <= path.rows):
            break
    return tuple(found)


def alike(paths, rows):
    """The most rows of a call, `rows` at most, whose rows each have the bits of the row alone: every call up to there
    takes paths of one Arithmetic. 1 where a path's order follows the call."""
    first, most = paths[0].arithmetic, 0
    for path in paths:
        if path.arithmetic != first or first.order is None:
            break
        most = rows if path is paths[-1] or path.rows is None else min(rows, path.rows)
    return max(most, 1)


ALONE = Arithmetic("the rows'", order="a row alone")   # one computation whose bits are the row's own in any call
CALL = Arithmetic("the rows'")                          # sums that follow the call: its rows, a chunk's length, the tile
DECLARED = Arithmetic("the rows'", order="declared", declared=True)   # crit's integer block order, the CPU tier's


def kept(decode=None, prompt=None):
    """{phase: level} of rows that no matrix's paths describe, for a plugin's exactness(): each phase's Arithmetic, a
    tuple of them where its rows may take any, or None where the plugin computes none of that phase's numbers. A
    prompt row has the bits of the row decoded where both phases name one Arithmetic: a prompt order of its own is
    ALONE with another `order` or other operands."""
    def paths(found):
        found = (found,) if isinstance(found, Arithmetic) else found
        return None if found is None else [Path("", arithmetic, None) for arithmetic in found]
    decode, prompt = paths(decode), paths(prompt)
    return {"decode": None if decode is None else level(decode),
            "prompt": None if prompt is None else level(prompt, decode)}


def level(paths, decoded=None):
    """The level rows keep that may take any of `paths` (crit_plugins.exactness): repeatable where two of them compute
    differently or an order follows the call, else row-exact, or declared for a kernel's declared order. decoded, for
    a prompt chunk's rows: the paths the same matrix's decode rows take. Where those compute the same, a prompt row
    has the bits of the row decoded (exact, or declared); a declared order the decode rows do not have is row-exact."""
    kinds = {path.arithmetic for path in paths}
    kind = next(iter(kinds))
    if len(kinds) > 1 or kind.order is None:
        return "repeatable"
    if decoded is None:
        return "declared" if kind.declared else "row-exact"
    if kinds != {path.arithmetic for path in decoded}:
        return "row-exact"
    return "declared" if kind.declared else "exact"


def levels(paths, rows=DECODE_ROWS):
    """{phase: level} of a matrix with `paths` ({phase: its paths}) whose decode calls hold up to `rows` rows, or
    DECODE_ROWS where that is more: Core makes calls of so many whatever a plugin says of the matrix."""
    decoded = reached(paths["decode"], max(rows, DECODE_ROWS))
    return {"decode": level(decoded), "prompt": level(paths["prompt"], decoded)}


def row_invariance(rows, kept):
    """A projections plugin's facts of its rows' bits (docs/PLUGINS.md, row invariance): the rows a decode call may
    hold, and by the level its prompt rows keep (None: no matrix loaded) whether one keeps its bits at every prompt
    length (prompt_rows) and has those of the row decoded (prompt_exact)."""
    return {"rows": rows, "prompt_rows": kept is not None and keeps("prompt", kept, "row-exact"),
            "prompt_exact": kept is not None and keeps("prompt", kept, "exact")}


__all__ = ["ALONE", "Arithmetic", "CALL", "DECLARED", "Path", "alike", "compute", "in_slabs", "kept", "level", "levels", "one_row_a_call", "pick", "reached",
           "row_invariance", "slabs_a_call"]
