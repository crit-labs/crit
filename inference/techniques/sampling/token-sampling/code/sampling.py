"""Python mirror of the device token selection and verification (same rules as sampling.cu).

This mirror lets Python tools and the worked example reproduce device tokens. Processing follows Core's steps 2 to 5 (bias,
min_tokens suppression, repetition, frequency and presence over committed plus staged
outputs, then DRY over the sequence's last tokens). Candidates rank by (value descending, index ascending). Greedy (temperature
<= 0) returns the first. Otherwise weights are exp((value - best) / temperature); top_k
(0 = the full vocabulary) keeps a rank prefix, top-p the shortest rank prefix whose
weight reaches top_p of the top-k weight (at least one), min_p the weights >= min_p;
Core's draw u = uniform(seed, position, stream) picks the first kept token whose
cumulative weight exceeds u times the kept weight. The device processes values in FP64
as Core does and computes the full law's weights in FP32, this mirror everything in
FP64, so a draw that lands within rounding of a boundary may differ.

`verify` is the speculative rule of enqueue_verify. Greedy drafts: every column writes the
target's own draw, so a draft is accepted exactly when it equals it (probability p_c(d)) and the
emitted text equals plain sampling. Sampled drafts (draft_laws): draft d at column c is accepted
with u_accept * q_c(d) < p_c(d), otherwise column c draws from max(p_c - q_c, 0) with
u_residual; the last column draws the bonus with u_sample, and a cut column (draft -1) takes the
target's own draw like the bonus.

The race draw (draw="race", the sampler's option beside Core's inverse-CDF walk) picks the kept token with the least
log E_t - log w_t, E_t = -log(1 - race_uniform(seed, position, stream, t)) an exponential per token (Gumbel-max as an
exponential race, keyed by the token as well as the position): the same law, since each kept token wins with
probability w_t / S_kept, and a draw a drafter makes from its own law q with the target's keys equals the target's
draw exactly when the race has the same winner. So under the race a sampled draft is verified as a greedy draft is
(it stands exactly when it equals the target's own draw) and the drafted text is plain race sampling's for the same
seed, while the draft lands more often than an independent draw from q would (at least (1 - TV) / (1 + TV)).
"""
import math

_WORD = 0xFFFFFFFF
SAMPLE, DRAFT, ACCEPT, RESIDUAL, BLOCK, RACE = 0, 1, 2, 3, 4, 5   # crit::core::DrawPurpose
DRAWS = ("inverse", "race")   # the draw rules: Core's inverse-CDF walk (step 12) and the exponential race


def philox4x32(seed, position, stream=0, purpose=SAMPLE):
    """Core's Philox4x32-10 block (crit/sampling.h): key = seed, counter = (position, stream, purpose)."""
    if not (0 <= seed < 1 << 64 and 0 <= position < 1 << 64 and 0 <= stream <= _WORD and 0 <= purpose <= _WORD):
        raise ValueError("seed and position are unsigned 64-bit, stream and purpose unsigned 32-bit")
    c0, c1, c2, c3 = position & _WORD, position >> 32, stream, purpose
    k0, k1 = seed & _WORD, seed >> 32
    for round_ in range(10):
        if round_:
            k0, k1 = (k0 + 0x9E3779B9) & _WORD, (k1 + 0xBB67AE85) & _WORD
        p0, p1 = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (p1 >> 32) ^ c1 ^ k0, p1 & _WORD, (p0 >> 32) ^ c3 ^ k1, p0 & _WORD
    return c0, c1, c2, c3


def uniform(seed, position, stream=0, purpose=SAMPLE):
    """Core's draw in [0, 1) with 53 random bits (bit-identical to crit::core::uniform)."""
    word = philox4x32(seed, position, stream, purpose)
    return ((word[0] << 32 | word[1]) >> 11) * 2.0 ** -53


def race_uniform(seed, position, stream, token):
    """The race's uniform of `token` at `position` (crit::core::race_uniform): Philox4x32-10 with key = seed and
    counter = (position low, position high + token, stream, RACE), 53 bits as uniform()."""
    if not 0 <= token <= _WORD:
        raise ValueError("a token id is unsigned 32-bit")
    high = ((position >> 32) + token) & _WORD
    return uniform(seed, (position & _WORD) | (high << 32), stream, RACE)


def race_score(seed, position, stream, token, weight):
    """log E_t - log w_t of a kept token (weight > 0): the race picks the least, the lower id on a tie."""
    return math.log(-math.log1p(-race_uniform(seed, position, stream, token))) - math.log(weight)


def race(pairs, seed, position, stream=0):
    """The race's pick among kept (token, weight) pairs (weights > 0)."""
    scored = [(race_score(seed, position, stream, t, w), t) for t, w in pairs if w > 0]
    return min(scored)[1] if scored else None


def candidates(logits, k):
    """Indices of the k best logits in rank order."""
    if not logits:
        raise ValueError("empty logits")
    if any(math.isnan(v) for v in logits):
        raise ValueError("NaN logit")
    return sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:k]


def dry_penalty(multiplier, base, excess):
    """DRY's penalty of a match `excess` tokens past the allowed length: the multiplier times `base`, `excess` times,
    left to right (crit::core::dry_penalty's bits); +inf once it overflows."""
    penalty = multiplier
    if base == 1.0:
        return penalty
    for _ in range(excess):
        if penalty == math.inf:
            break
        penalty *= base
    return penalty


def dry_lengths(sequence, allowed=2, last_n=-1, breakers=()):
    """Each token's DRY match length, for the tokens whose length reaches `allowed` (Core's rule,
    inference/core/src/sampling/README.md#dry): over the last `last_n` tokens of `sequence` (-1: all of it, 0: none),
    the longest run of tokens before an occurrence of the token that repeats the end of the sequence, never across
    a breaker. Returns {token: length}."""
    h = list(sequence) if last_n < 0 else list(sequence)[len(sequence) - min(last_n, len(sequence)):]
    breakers = set(breakers)
    n = len(h)
    run = 0
    while run < n and h[n - 1 - run] not in breakers:
        run += 1
    found = {}
    if n < 2 or run < allowed:
        return found
    for e in range(n - 1):
        t = h[e + 1]
        if t in breakers:
            continue
        length = 0
        while length < run and length <= e and h[e - length] == h[n - 1 - length]:
            length += 1
        if length >= allowed and length > found.get(t, 0):
            found[t] = length
    return found


def process(logits, *, bias=None, repetition=1.0, frequency=0.0, presence=0.0, counts=None, prompt=(),
            staged=(), min_tokens=0, suppress=(), outputs=0, yields=False, dry=None, sequence=None):
    """Core's steps 2 to 5: values after bias, suppression and penalties.

    counts maps tokens to committed output counts; `staged` tokens count as outputs too (the drafts
    before a verify column); `outputs` is the committed outputs + column for the min_tokens rule. `yields` skips
    suppression, as Core's rules do for a constraint that allows only suppressed tokens. `dry` holds DRY's rules
    (multiplier, base, allowed_length, last_n, breakers: Core's dry_ fields), applied over `sequence` (the prompt then
    the committed outputs, in order) followed by the staged tokens."""
    n = dict(counts or {})
    for t in staged:
        n[t] = n.get(t, 0) + 1
    seen = set(prompt)
    out = []
    for t, x in enumerate(logits):
        v = float(x) + (bias or {}).get(t, 0.0)
        if v != -math.inf:
            if (n.get(t, 0) > 0 or t in seen) and repetition != 1.0:
                v = min(v / repetition, 1.7976931348623157e308) if v > 0 else max(v * repetition, -1.7976931348623157e308)
            if n.get(t, 0) > 0:
                v -= frequency * n[t] + presence
        out.append(v)
    if dry and dry.get("multiplier", 0.0) > 0 and dry.get("last_n", -1) != 0:
        allowed = dry.get("allowed_length", 2)
        lengths = dry_lengths(list(sequence or ()) + list(staged), allowed, dry.get("last_n", -1), dry.get("breakers", ()))
        for t, length in lengths.items():
            if 0 <= t < len(out) and out[t] != -math.inf:
                penalty = dry_penalty(dry["multiplier"], dry.get("base", 1.75), length - allowed)
                out[t] = max(out[t] - penalty, -1.7976931348623157e308)
    if outputs < min_tokens and not yields:
        for t in suppress:
            if 0 <= t < len(out):
                out[t] = -math.inf
    return out


def law(values, temperature, top_p=1.0, top_k=0, min_p=0.0):
    """Kept (token, weight) pairs in rank order; a greedy law is [(argmax, 1.0)]."""
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if top_k < 0 or not 0 <= min_p <= 1:
        raise ValueError("top_k must be non-negative and min_p in [0, 1]")
    order = [t for t in candidates(values, len(values)) if values[t] != -math.inf]
    if not order:
        raise ValueError("no selectable token")
    if not temperature > 0:
        return [(order[0], 1.0)]
    if 0 < top_k < len(order):
        order = order[:top_k]
    w = [math.exp((values[t] - values[order[0]]) / temperature) for t in order]
    if top_p < 1:
        target, acc = top_p * math.fsum(w), 0.0
        for r, x in enumerate(w):
            acc += x
            if acc >= target:
                order, w = order[:r + 1], w[:r + 1]
                break
    kept = [(t, x) for t, x in zip(order, w) if not (min_p > 0 and x < min_p)]
    return kept


def nucleus(logits, temperature, top_p=1.0, top_k=0, min_p=0.0):
    """(token, probability) pairs the draw chooses from, in rank order."""
    if not temperature > 0:
        raise ValueError("nucleus needs a positive temperature")
    kept = law(logits, temperature, top_p, top_k, min_p)
    total = math.fsum(x for _, x in kept)
    return [(token, x / total) for token, x in kept]


def walk(pairs, target):
    """Core's CDF walk: the first token whose cumulative weight exceeds target, else the last."""
    c = 0.0
    for token, x in pairs:
        c += x
        if target < c:
            return token
    return pairs[-1][0] if pairs else None


def _checked_draw(draw):
    if draw not in DRAWS:
        raise ValueError(f"draws are {', '.join(DRAWS)}, not {draw!r}")
    return draw


def select(logits, temperature=0.0, top_p=1.0, top_k=0, seed=0, position=0, stream=0, min_p=0.0, draw="inverse"):
    """Selected token index for one values row at draw `position` (committed outputs before it), by `draw`."""
    kept = law(logits, temperature, top_p, top_k, min_p)
    if not temperature > 0:
        return kept[0][0]
    if _checked_draw(draw) == "race":
        return race(kept, seed, position, stream)
    return walk(kept, uniform(seed, position, stream) * math.fsum(x for _, x in kept))


def verify(rows, drafts, temperature, top_p=1.0, top_k=0, min_p=0.0, seed=0, position=0, stream=0, draft_laws=None,
           draw="inverse"):
    """enqueue_verify's predictions for K drafts over K + 1 processed rows (column c already counts drafts[:c]).

    Under the race draw every column predicts the target's own race draw (a draft drawn with the target's keys stands
    exactly when it equals it; draft_laws are not read). draft_laws, when given, holds K dicts token -> q probability the drafts were drawn from, or None for a draft drawn
    from no law (a copy); a draft its law gives no mass (q(d) = 0) or no law takes the target's own draw, as a greedy
    draft does."""
    out = []
    if _checked_draw(draw) == "race":
        return [select(values, temperature, top_p, top_k, seed, position + c, stream, min_p, "race")
                for c, values in enumerate(rows)]
    for c, values in enumerate(rows):
        kept = law(values, temperature, top_p, top_k, min_p)
        total = math.fsum(x for _, x in kept)
        at = position + c
        # The bonus column, greedy drafts and a cut column (draft id < 0: the drafter stopped) take the target's own draw.
        if c == len(drafts) or not temperature > 0 or not draft_laws or drafts[c] < 0:
            out.append(kept[0][0] if not temperature > 0 else walk(kept, uniform(seed, at, stream) * total))
            continue
        d = drafts[c]
        p = {t: x / total for t, x in kept}
        q = draft_laws[c]
        if q is None or not q.get(d, 0.0) > 0:   # no law the draft was drawn from: the target's own draw
            out.append(walk(kept, uniform(seed, at, stream) * total))
            continue
        if uniform(seed, at, stream, ACCEPT) * q.get(d, 0.0) < p.get(d, 0.0):
            out.append(d)
            continue
        residual = [(t, max(p[t] - q.get(t, 0.0), 0.0)) for t, _ in kept]
        residual = [(t, x) for t, x in residual if x > 0]
        mass = math.fsum(x for _, x in residual)
        out.append(walk(residual, uniform(seed, at, stream, RESIDUAL) * mass) if residual else d)
    return out


if __name__ == "__main__":
    row = [2.0, 1.0, 2.0, -1.0, 0.5]
    print("greedy", select(row))
    print("nucleus", nucleus(row, 0.7, top_p=0.9))
    print("draws", [select(row, 0.7, 0.9, 0, seed=1, position=c) for c in range(8)])
    print("verify", verify([row, row, row], [0, 3], 0.7, seed=1))
