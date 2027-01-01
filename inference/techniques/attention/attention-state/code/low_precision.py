"""Low-precision prompt attention: the arithmetic of paged-kv-attention's low-prefill structure, for quality mode speed
only. Its host form (prompt_attention in FP64: the oracle the kernel is tested against) and its torch fallback (the
same function in FP32 on the queries' device, where the kernel does not load) are this one function.

The method is SageAttention2's 8-bit form (Zhang et al., "SageAttention2: Efficient Attention with Thorough Outlier
Smoothing and Per-thread INT4 Quantization", ICML 2025, arXiv 2411.10958: INT8 queries and smoothed INT8 keys for Q K^T,
FP8 probabilities and values for P V with a two-level FP32 accumulation), and for the FP4 form SageAttention3's
direction (Zhang et al., "SageAttention3: Microscaling FP4 Attention for Inference", arXiv 2505.11594: FP4 Q K^T in a
microscaling format) with MX scales (a power of two per 32 values, what Triton's dot_scaled takes) instead of its
NVFP4 ones, and the P V product kept in FP8.

A prompt row (a query token and head at position p) attends the positions 0..p, its keys and values as the pages
decode them (an 8-bit page's code times its scale, a fresh row as the projections gave it). Positions go in groups of
`group` from position 0 (group b: b * group .. (b + 1) * group - 1), read in order in one online softmax (natural
exponents, FP32 row sums in the kernel):

- a group wholly at or below p (every one of its positions seen) in low precision:
  - the row's queries at its own scale: int8, amax / 127 (at least 1e-30), codes rounded half away from zero; fp4,
    per 32 values the power of two 2^ceil(log2(amax / 6)) within 2^-126 .. 2^127 (2^-126 for a zero block: no FP32
    subnormal, which a GPU may flush to zero), codes the nearest E2M1 value,
    ties to the even code;
  - the group's keys smoothed: the group's mean key (per channel, the sum over its positions / group) subtracted,
    then each key row quantized as the queries are. The score is the quantized product plus the row's query (16-bit,
    unquantized) times the mean, both times the softmax scale: the mean's part is a constant of the row within the
    group, which a plain softmax would drop but a group-by-group online softmax must keep;
  - pv "fp8": the probabilities (at most 1: relative to the running maximum) times 448 and the group's values per
    channel at amax / 448 (at least 1e-30), both the nearest E4M3 value, ties to even, multiplied per group with FP32
    sums (the two-level accumulation: an FP8 tensor-core sum stays within one group) and times the channels' scales /
    448; pv "16": probabilities and values in the queries' 16-bit type;
  - the row sum is that of the FP32 probabilities, not of their codes;
- the group holding p: keys, values and probabilities in the queries' 16-bit type, products in FP32, causal.

The fp8 form (qk "fp8", pv "fp8", groups of 64, or of 32 past 128-wide heads: group_of; the
kernel's structure cuda-low-prefill) is for pages that store E4M3
codes and multiplies those codes as they are, with nothing converted or quantized again:
- the row's queries at its own scale amax / 448 as two E4M3 terms, the nearest value and the nearest value of 16 times
  what it leaves; keys as stored, so a score's error is the queries' second rounding (below BF16's own). qk "fp8x1"
  takes the first term alone, an FP8 rounding of the queries beside the keys' own, for a third fewer products;
- every group the same way, the one holding p with the positions past p masked;
- the probabilities relative to the row's largest score of the group (not the running one: a group far below the
  maximum keeps its codes' precision), times each position's value scale over the largest one the row sees in the
  group, times 448, as E4M3, times the stored value codes, with FP32 sums a group.

In every form what a row reads depends on nothing but its own position and the keys at or below it: not on where its chunk starts,
the chunk's length, the prompt's length or the rows beside it (row-exact). The price is the arithmetic's error, which
the contract's variants bound (crit_kernels.contracts, paged-attention: int8-qk, int8-qk-fp8-pv, fp4-qk-fp8-pv, fp8-qk-fp8-pv,
fp8x1-qk-fp8-pv) and an
engine's drift check measures.
"""
import torch

# prompt_precision (the attention plugins' option) -> (qk, pv); "16-bit" is the plain prompt reader's.
FORMS = {"int8": ("int8", "16"), "int8-fp8": ("int8", "fp8"), "fp4-fp8": ("fp4", "fp8"),
         "fp8-fp8": ("fp8", "fp8"), "fp8x1-fp8": ("fp8x1", "fp8")}
PRECISIONS = ("16-bit",) + tuple(FORMS)
GROUPS = (32, 64, 128)   # positions a group (the kernel's key block); its FP8 products need at least 32
GROUP = 64               # the default: SageAttention2's key block
WIDE_GROUP = 32          # the fp8 form's past 128-wide heads: what one of its kernel's warps holds of such keys
PAGES_ONLY = ("fp8", "fp8x1")   # the qk whose kernel reads every position from the pages (no fresh 16-bit rows)
INT8_MAX, E4M3_MAX, E2M1_MAX, MX_BLOCK = 127.0, 448.0, 6.0, 32
TINY = 1e-30


def group_of(qk, head_dim):
    """The positions a group of a form's (qk) over keys of `head_dim`: the arithmetic's own, on every GPU."""
    return WIDE_GROUP if qk == "fp8" and head_dim > 128 else GROUP


def arithmetic(precision):
    """The contract's arithmetic name of a prompt_precision (crit_kernels.contracts, paged-attention's variants)."""
    qk, pv = FORMS[precision]
    return f"{qk}-qk" + ("-fp8-pv" if pv == "fp8" else "")


def _nearest(x, name):
    """x's nearest value of E4M3 or E2M1 (`name`), ties to the even code, the sign kept, as FP64 (crit_plugins.encodings'
    tables: one rounding for every codec)."""
    from crit_plugins.encodings import nearest, tables
    found = tables(x.device)
    x = x.to(torch.float64)
    return torch.copysign(found[name][nearest(x.abs(), found[name], found[name + "_mids"])], x)


def int8_rows(x):
    """Rows x [..., d] at their own scale: (codes as x's dtype, integers in [-127, 127], scale [...])."""
    s = (x.abs().amax(-1) / INT8_MAX).clamp(min=TINY)
    y = x / s[..., None]
    return torch.sign(y) * torch.floor(y.abs() + 0.5), s


def mx_scales(x):
    """Per 32 values of x [..., d] the power of two 2^ceil(log2(amax / 6)), clamped to 2^-126 .. 2^127 (E8M0's range
    without its subnormal 2^-127): [..., d / 32] in x's dtype."""
    y = x.unflatten(-1, (-1, MX_BLOCK)).abs().amax(-1) / E2M1_MAX
    m, e = torch.frexp(y)
    e = torch.where(m == 0.5, e - 1, e)                    # an exact power of two is its own ceiling
    e = torch.where(y > 0, e, torch.full_like(e, -126)).clamp(-126, 127)
    return torch.ldexp(torch.ones_like(y), e)


def fp4_rows(x):
    """Rows x [..., d] as MXFP4 decodes them: each value the nearest E2M1 value of x / its block's mx_scales() times
    that scale (exact in x's dtype)."""
    s = mx_scales(x)
    blocks = x.unflatten(-1, (-1, MX_BLOCK))
    return (_nearest(blocks / s[..., None], "e2m1").to(x.dtype) * s[..., None]).flatten(-2)


def _e4m3(x):
    return _nearest(x, "e4m3").to(x.dtype)


def fp8_rows(x, terms=2):
    """Rows x [..., d] as the fp8 form's two E4M3 terms decode them: at the scale amax / 448 (at least 1e-30), the nearest
    value plus a sixteenth of the nearest value of 16 times the rest (terms 1, the fp8x1 form: the nearest value)."""
    s = (x.abs().amax(-1) / E4M3_MAX).clamp(min=TINY)[..., None]
    y = x / s
    first = _e4m3(y)
    return first * s if terms == 1 else (first + _e4m3((y - first) * 16.0) / 16.0) * s


def _fp8_group(rows, K, V, scales, seen, scale):
    """One group of the fp8 form: (natural-log scores [R][n] with the unseen ones -inf, a function of the rows' running
    maxima giving the group's P V)."""
    s = (rows @ K.T) * scale
    s = torch.where(seen, s, float("-inf"))
    top = s.amax(1)
    p = torch.exp(s - torch.where(top == float("-inf"), torch.zeros_like(top), top)[:, None])
    v = torch.where(seen, scales[None, :], 0.0).amax(1).clamp(min=TINY)
    codes = _e4m3(p * (scales[None, :] / v[:, None]) * E4M3_MAX)
    pv = (codes @ (V / scales.clamp(min=TINY)[:, None])) * (v / E4M3_MAX)[:, None]
    return s, lambda m: pv * torch.where(top == float("-inf"), torch.zeros_like(top), torch.exp(top - m))[:, None]


def prompt_attention(q, keys, values, positions, *, qk="int8", pv="fp8", group=None, scale=None, sinks=None,
                     work=torch.float64, value_scales=None):
    """Prompt rows q [T][hq][d] (16-bit) over keys [n][hkv][d] and values [n][hkv][dv] as the pages decode them, each row
    at positions[t] seeing positions 0..positions[t] (< n) -> (out [T][hq][dv], lse [T][hq]) in `work` (FP64: the
    host form; FP32 on the device: the torch fallback). sinks: FP32 [hq] sink logits (one more position with no
    value). value_scales [n][hkv]: the fp8 form's scale of each stored value row (fp8:row pages; none: one for all).
    The arithmetic is the module's."""
    if qk not in ("int8", "fp4") + PAGES_ONLY or pv not in ("fp8", "16"):
        raise ValueError(f"qk is int8, fp4, fp8 or fp8x1 and pv fp8 or 16, not {qk!r} and {pv!r}")
    group = group_of(qk, q.shape[-1]) if group is None else group
    if group not in GROUPS:
        raise ValueError(f"group is one of {GROUPS}, not {group}")
    if qk in PAGES_ONLY and (pv != "fp8" or group != group_of(qk, q.shape[-1])):
        raise ValueError(f"qk {qk} goes with pv fp8 and groups of {group_of(qk, q.shape[-1])} at this width")
    T, hq, d = q.shape
    n, hkv, dv = values.shape
    if keys.shape[:2] != (n, hkv) or keys.shape[2] != d or hq % hkv or (qk == "fp4" and d % MX_BLOCK):
        raise ValueError("keys [n][kv_heads][d] beside values [n][kv_heads][dv], query heads a multiple of kv_heads, "
                         "and fp4 rows of a multiple of 32")
    g = hq // hkv
    compute = q.dtype
    scale = float(d ** -0.5 if scale is None else scale)
    pos = torch.as_tensor(positions, device=q.device).to(torch.int64).repeat_interleave(g)   # row r: token r // g
    R = T * g
    out = torch.zeros(T, hq, dv, dtype=work, device=q.device)
    found = torch.zeros(T, hq, dtype=work, device=q.device)
    top = int(pos.max()) + 1 if R else 0
    for h in range(hkv):
        rows = q[:, h * g:(h + 1) * g].reshape(R, d).to(work)
        if qk == "int8":
            qc, qs = int8_rows(rows)
        elif qk in PAGES_ONLY:
            qc, qs = fp8_rows(rows, 1 if qk == "fp8x1" else 2), None
        else:
            qc, qs = fp4_rows(rows), torch.ones(R, dtype=work, device=q.device)
        K, V = keys[:, h].to(work), values[:, h].to(work)
        vscale = torch.ones(n, dtype=work, device=q.device) if value_scales is None else value_scales[:, h].to(work)
        m = torch.full((R,), float("-inf"), dtype=work, device=q.device)
        l = torch.zeros(R, dtype=work, device=q.device)
        acc = torch.zeros(R, dv, dtype=work, device=q.device)
        for b0 in range(0, top, group):
            idx = torch.arange(b0, b0 + group, device=q.device)
            live = idx < n
            Kg = torch.zeros(group, d, dtype=work, device=q.device)
            Vg = torch.zeros(group, dv, dtype=work, device=q.device)
            Kg[live], Vg[live] = K[idx[live]], V[idx[live]]
            fp8 = None
            if qk in PAGES_ONLY:
                scales = torch.zeros(group, dtype=work, device=q.device)
                scales[live] = vscale[idx[live]]
                fp8 = _fp8_group(qc, Kg, Vg, scales, idx[None, :] <= pos[:, None], scale)
            low = (pos >= b0 + group - 1) & (qk not in PAGES_ONLY)
            diag = ~low & (pos >= b0) & (qk not in PAGES_ONLY)
            s = torch.full((R, group), float("-inf"), dtype=work, device=q.device) if fp8 is None else fp8[0]
            if bool(low.any()):
                mean = Kg.sum(0) / group
                kc = Kg - mean
                if qk == "int8":
                    kq, ks = int8_rows(kc)
                    sl = (qc @ kq.T) * (qs[:, None] * ks[None, :]) * scale
                else:
                    sl = (qc @ fp4_rows(kc).T) * scale
                sl = sl + (rows @ mean)[:, None] * scale
                s[low] = sl[low]
            if bool(diag.any()):
                s16 = (rows @ Kg.to(compute).to(work).T) * scale
                s16 = torch.where(idx[None, :] <= pos[:, None], s16, float("-inf"))
                s[diag] = s16[diag]
            m_new = torch.maximum(m, s.amax(1))
            m_sub = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
            p = torch.exp(s - m_sub[:, None])
            alpha = torch.exp(m - m_sub)
            l = l * alpha + p.sum(1)
            pv_rows = torch.zeros(R, dv, dtype=work, device=q.device) if fp8 is None else fp8[1](m_sub)
            v16 = Vg.to(compute).to(work)
            if bool(low.any()):
                if pv == "fp8":
                    vs = (Vg.abs().amax(0) / E4M3_MAX).clamp(min=TINY)
                    pl = (_e4m3(p * E4M3_MAX) @ _e4m3(Vg / vs[None, :])) * (vs / E4M3_MAX)[None, :]
                else:
                    pl = p.to(compute).to(work) @ v16
                pv_rows[low] = pl[low]
            if bool(diag.any()):
                pv_rows[diag] = (p.to(compute).to(work) @ v16)[diag]
            acc = acc * alpha[:, None] + pv_rows
            m = m_new
        if sinks is not None:
            sink = sinks[h * g:(h + 1) * g].to(work).repeat(T)
            m_new = torch.maximum(m, sink)
            m_sub = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
            keep = torch.exp(m - m_sub)
            l = l * keep + torch.exp(sink - m_sub)
            acc, m = acc * keep[:, None], m_new
        ok = l != 0
        o = torch.where(ok[:, None], acc / torch.where(ok, l, torch.ones_like(l))[:, None], torch.zeros_like(acc))
        out[:, h * g:(h + 1) * g] = o.view(T, g, dv)
        found[:, h * g:(h + 1) * g] = torch.where(ok, m + torch.log(l), torch.full_like(l, float("-inf"))).view(T, g)
    return out, found
