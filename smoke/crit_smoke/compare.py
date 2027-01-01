"""Comparing rows from two paths of one engine, and the tolerances a comparison is judged by.

Prefill against prefill (TOLERANCES): a prompt's rows never depend on how long the prompt is, so a prefix computes
the whole prompt's first rows to within rounding on any engine. An engine whose GEMM kernels change with the row
count (cuBLAS's heuristics, padded buckets) moves them by tenths of a nat on a W4A4 engine and fails: it pins its
prompt kernels instead, since a limit above that floor would also pass a bug that moves a few rows. Decode against
prefill (DECODE): decoding may run other kernels than prefilling (GEMV against GEMM), and `loose`, for an engine
whose prompt rows are not the bits of its decode rows (relaxed levels), allows the rounding floor that leaves, which
NVFP4 activations raise; `strict` keeps one arithmetic on every path, as a strict engine's levels promise. A stale cache, a position offset or a mask a decode step gets wrong moves rows by nats."""
import math

TOLERANCES = {
    # tie: top-1 margin below which a different choice counts as rounding; mean: the rows' mean delta (in nats); big: a delta that counts as large; big_share and disagree_share: the share of rows allowed to have a
    # large delta, or a different top-1 outside a tie, beyond `free` rows of each.
    "loose": {"tie": 0.25, "mean": 0.15, "big": 1.0, "big_share": 0.02, "disagree_share": 0.05, "free": 1},
    "strict": {"tie": 0.02, "mean": 0.02, "big": 0.25, "big_share": 0.0, "disagree_share": 0.0, "free": 0},
}
# Decode against prefill. On a dense 27B NVFP4 engine (W4A4, FP8 KV, RTX 5090) that is right, decoding scored the
# same tokens 0.12 to 0.43 nats apart on average, with no row over 1 nat and at most 1 top-1 disagreement; one bf16
# ulp moved at random in one of its GEMMs moved 4% of its prompt rows over 1 nat. An expert-offload engine whose
# prompt ring overwrote a staged layer measured 0.54 nats with 6 of 48 rows over 1 nat, and a mask leaking into decode
# moves the toy engine's rows (tests/test_smoke.py) by 2.8 to 3.5 nats.
DECODE = {
    "loose": {"tie": 0.25, "mean": 0.5, "big": 1.0, "big_share": 0.06, "disagree_share": 0.06, "free": 1},
    "strict": TOLERANCES["strict"],
}
# A decode gap that is rounding (decoded through the prompt path the rows match prefill), priced by Eval's drift budget
# in exactness relaxed, keeps a looser top-1 limit: 10% of the rows beyond `free`, 5 of smoke's 48. Rounding that is
# right flipped near-tied rows past decode's 3: 4 of 48 on a 35B MoE NVFP4 engine's 4096-token spans, 5 with its
# NVFP4 head (RTX 5090). A broken decode kernel moves more: the expert-offload engine above 6 of 48 rows over 1 nat, a
# decode that flips its top-1 (tests/test_smoke.py) every row.
ROUNDING = {**DECODE["loose"], "disagree_share": 0.10}


def margin(row):
    """The row's top-1 log-probability less its top-2's (inf with one alternative)."""
    alternatives = row[2]
    return alternatives[0][1] - alternatives[1][1] if len(alternatives) > 1 else math.inf


def is_choice(row, token, tie):
    """Whether greedy decoding at this row may pick `token`: its top-1, or within `tie` of it."""
    if not row[2]:
        return False
    best = row[2][0][1]
    return any(t == token and best - p <= tie for t, p in row[2])


# Alternatives less likely than this (in nats) are left out of a row's delta: the tail of the ranking reorders
# under rounding without meaning anything.
LIKELY = -5.0


def delta(x, y):
    """How far apart two rows of one position are: the largest |delta logprob| of the text's token and of every
    likely alternative either row lists. An alternative one row lists and the other does not differs by at least
    its log-probability less the other row's last listed one."""
    largest = abs(x[1] - y[1])
    for a, b in ((x, y), (y, x)):
        listed = dict(b[2])
        floor = b[2][-1][1] if b[2] else None
        for token, logprob in a[2]:
            if logprob < LIKELY:
                continue
            if token in listed:
                largest = max(largest, abs(logprob - listed[token]))
            elif floor is not None and logprob > floor:
                largest = max(largest, logprob - floor)
    return largest


def measure(a, b, tolerance):
    """The rows of the same positions from two paths, measured: {rows, mean, max, big, disagree, first} (the mean and
    largest delta, the rows over the tolerance's large delta, the top-1 disagreements outside its tie, the first row
    with either), or {"problem": why they cannot be compared}."""
    if len(a) != len(b):
        return {"problem": f"{len(a)} rows against {len(b)}"}
    deltas, big, disagree, first = [], 0, 0, None
    for index, (x, y) in enumerate(zip(a, b)):
        if x[0] != y[0]:
            return {"problem": f"row {index} scores token {x[0]} on one path and {y[0]} on the other"}
        apart = delta(x, y)
        deltas.append(apart)
        large = apart > tolerance["big"]
        differs = bool(x[2] and y[2]) and x[2][0][0] != y[2][0][0] and not (
            is_choice(x, y[2][0][0], tolerance["tie"]) or is_choice(y, x[2][0][0], tolerance["tie"]))
        big += large
        disagree += differs
        if first is None and (large or differs):
            first = index
    return {"rows": len(a), "mean": sum(deltas) / len(deltas) if deltas else 0.0, "max": max(deltas, default=0.0),
            "big": big, "disagree": disagree, "first": first}


def within(measured, tolerance, what=("mean", "big", "disagree")):
    """Whether measured rows (measure) keep the tolerance's limits on `what`: the mean delta, the share of large
    rows, the share of top-1 disagreements (each beyond the tolerance's `free` rows)."""
    if "problem" in measured:
        return False
    n, free = measured["rows"], tolerance["free"]
    limits = {"mean": measured["mean"] <= tolerance["mean"],
              "big": measured["big"] <= tolerance["big_share"] * n + free,
              "disagree": measured["disagree"] <= tolerance["disagree_share"] * n + free}
    return all(limits[key] for key in what)


def compare(a, b, tolerance):
    """Compare rows of the same positions from two paths. Returns (ok, summary) with the mean and largest delta
    (`delta`) of the rows, the share of large deltas and of top-1 disagreements outside a tie, and
    the first row outside the tolerance."""
    measured = measure(a, b, tolerance)
    if "problem" in measured:
        return False, measured["problem"]
    if not measured["rows"]:
        return True, "no rows"
    return within(measured, tolerance), summary(measured)


# A prefix that rounds apart from the whole prompt by the prompt's length spreads over its rows and leaves the text's
# own tokens as likely on one path as on the other: on a 35B hybrid MoE NVFP4 engine (RTX 5090), a chunked
# delta-rule prefill against the token-by-token scan moved 254 prompt rows by 0.61 to 0.65 nats on average, 51 to 64
# of them over 1 nat, with a signed mean of -0.03 to +0.02 on the scored tokens. Faults have a shape of their own: a
# mask that shows a row later tokens moves the prefix's last rows (the ones that could see past its end), and a
# position offset or a stale cache makes the text's tokens more or less likely on the faulty path (a lean: a signed
# mean past BIAS_ERRORS standard errors and past BIAS_SHARE of the rows' mean |difference|).
BIAS_ERRORS, BIAS_SHARE = 3.0, 0.25
PARTS_AT_END, LEANS = "the prefix's last rows part most", "the whole prompt leans"   # how fault_shape names them
END_ROWS = 4   # the last rows of a prefix a leaking mask moves (the ones that could see past its end)


def lean(a, b):
    """How the second path's rows lean against the first's on the tokens they score: {rows, signed (mean of b's
    log-probability less a's), error (its standard error), apart (mean |difference|), leans (past BIAS_ERRORS errors
    and BIAS_SHARE of apart)}."""
    diffs = [y[1] - x[1] for x, y in zip(a, b)]
    n = len(diffs)
    if n < 2:
        return {"rows": n, "signed": 0.0, "error": 0.0, "apart": 0.0, "leans": False}
    signed = sum(diffs) / n
    error = math.sqrt(sum((d - signed) ** 2 for d in diffs) / (n - 1) / n)
    apart = sum(abs(d) for d in diffs) / n
    return {"rows": n, "signed": signed, "error": error, "apart": apart,
            "leans": abs(signed) > BIAS_ERRORS * error and abs(signed) > BIAS_SHARE * apart}


def at_end(a, b, tolerance):
    """Whether two paths' rows of a prefix part at its end, as a leaking mask moves them: its last END_ROWS hold more
    of the large deltas than all the rows before them, or, with no large delta, they alone break the tolerance. Rounding
    by the prompt's length spreads over the rows. Returns (at end, the last rows' mean delta, the others')."""
    if len(a) <= 2 * END_ROWS:
        return False, 0.0, 0.0
    last = measure(a[-END_ROWS:], b[-END_ROWS:], tolerance)
    rest = measure(a[:-END_ROWS], b[:-END_ROWS], tolerance)
    if "problem" in last or "problem" in rest:
        return True, 0.0, 0.0
    if last["big"] or rest["big"]:
        ending = last["big"] > rest["big"]
    else:
        ending = within(rest, tolerance) and not within(last, tolerance)
    return ending, last["mean"], rest["mean"]


def fault_shape(a, b, tolerance):
    """The shape of a fault in how a prefix's rows part from the whole prompt's, in words, or "" where they part as
    rounding does: at its end, as a leaking mask moves them (at_end), or leaning, as a wrong position or a stale cache
    does (lean)."""
    ending, last, rest = at_end(a, b, tolerance)
    if ending:
        return (f"; {PARTS_AT_END} (mean delta {last:.4f} against {rest:.4f} before them), as a mask that shows later "
                "tokens would")
    leaning = lean(a, b)
    return f"; {LEANS}: " + lean_summary(leaning) if leaning["leans"] else ""


def lean_summary(found):
    """lean's result in words."""
    return (f"the text's tokens {found['signed']:+.4f} nats on average (standard error {found['error']:.4f}, "
            f"mean |difference| {found['apart']:.4f})")


def summary(measured):
    """measure's rows in words."""
    text = (f"{measured['rows']} rows, mean delta {measured['mean']:.4f}, max {measured['max']:.3f}, "
            f"{measured['big']} large, {measured['disagree']} top-1 disagreements")
    return text + (f", first at row {measured['first']}" if measured["first"] is not None else "")


def same_tokens(first, rows, second, tie):
    """Whether two greedy replies agree: equal, or parting only where the first reply's row is a near-tie (`tie`;
    0 asks for equal tokens). Returns (ok, summary)."""
    for index, (x, y) in enumerate(zip(first, second)):
        if x != y:
            if tie > 0 and index < len(rows) and is_choice(rows[index], y, tie):
                return True, f"parted at token {index} of {len(first)} on a near-tie (margin {margin(rows[index]):.3f})"
            return False, f"parted at token {index} of {len(first)}: {x} against {y}" + (
                f" (margin {margin(rows[index]):.3f})" if index < len(rows) else "")
    if len(first) != len(second):
        return False, f"{len(first)} tokens against {len(second)}"
    return True, f"{len(first)} equal tokens"


def nll(rows):
    """Mean negative log-likelihood of the rows' own tokens, in nats."""
    return -sum(r[1] for r in rows) / len(rows) if rows else math.nan
