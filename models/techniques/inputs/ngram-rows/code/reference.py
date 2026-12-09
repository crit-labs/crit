"""ngram-rows' row operations as references (operations.json), which crit's kernel row-ops (structures ngram-hash,
root-gate) is held to: the n-gram hash in torch's integer arithmetic (the block's own torch form: the kernel's rows are
these bit for bit), the root gate in float64 on the inputs as given, its output's rounding left to the caller."""
import torch


def ngram_hash(windows, eos, multipliers, sizes, offsets):
    """int64 [t][heads] table rows of each token's hashed n-grams from its window of ids windows [t][size] (the token's
    own id last, -1 before the sequence): an id below 0 reads as the end token eos; the n-gram of the token and the
    `back` ids before it (back 1 .. size - 1) is the XOR of each id times its multiplier (the token's own first,
    products wrapping in 64 bits), every id from the first end token back from the token on read as eos; its heads
    (sizes, offsets [heads], (size - 1) * per heads, the n-grams' in turn) take it modulo their size plus their
    offset."""
    ids = torch.where(windows < 0, eos, windows)
    size = windows.shape[1]
    per = sizes.numel() // (size - 1)
    mixed = ids[:, -1] * multipliers[0]
    ended = torch.zeros_like(mixed, dtype=torch.bool)
    found = []
    for back in range(1, size):
        earlier = ids[:, -1 - back]
        ended = ended | (earlier == eos)   # an end token from here back: the n-gram stops at it
        mixed = mixed ^ (torch.where(ended, eos, earlier) * multipliers[back])
        heads = slice((back - 1) * per, back * per)
        found.append(torch.remainder(mixed[:, None], sizes[None, heads]) + offsets[None, heads])
    return torch.cat(found, dim=1)


def root_gate(key, query, value, scale):
    """[t][n][H] float64: value [t][H] times sigmoid(g) for each of a token's n rows, g = sign(d) * sqrt(max(|d|,
    1e-6)), d = scale * key . query ([t][n][H] each)."""
    d = (key.double() * query.double()).sum(-1) * scale
    g = d.sign() * d.abs().clamp_min(1e-6).sqrt()
    return value.double()[:, None, :] * torch.sigmoid(g)[..., None]
