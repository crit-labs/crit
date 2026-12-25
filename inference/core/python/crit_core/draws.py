"""Core's random draws in Python: the Philox4x32-10 block of crit/sampling.h, keyed by a request's seed, an output
position, a stream and a purpose, for one draw on the host and for tensors of draws on a device, bit-identical to
crit::core::uniform either way. A draw depends on its key alone, so a request's draws are the same whatever requests
share its steps, and any code that knows the key can make them again."""

WORD = 0xFFFFFFFF
SAMPLE, DRAFT, ACCEPT, RESIDUAL, BLOCK, RACE = 0, 1, 2, 3, 4, 5   # crit::core::DrawPurpose
USER = 16   # the first purpose Core leaves to a caller's own draws


def philox4x32(seed, position, stream=0, purpose=SAMPLE):
    """Core's Philox4x32-10 block (crit/sampling.h): key = seed, counter = (position, stream, purpose)."""
    if not (0 <= seed < 1 << 64 and 0 <= position < 1 << 64 and 0 <= stream <= WORD and 0 <= purpose <= WORD):
        raise ValueError("seed and position are unsigned 64-bit, stream and purpose unsigned 32-bit")
    c0, c1, c2, c3 = position & WORD, position >> 32, stream, purpose
    k0, k1 = seed & WORD, seed >> 32
    for round_ in range(10):
        if round_:
            k0, k1 = (k0 + 0x9E3779B9) & WORD, (k1 + 0xBB67AE85) & WORD
        p0, p1 = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (p1 >> 32) ^ c1 ^ k0, p1 & WORD, (p0 >> 32) ^ c3 ^ k1, p0 & WORD
    return c0, c1, c2, c3


def uniform(seed, position, stream=0, purpose=SAMPLE):
    """Core's draw in [0, 1) with 53 random bits (bit-identical to crit::core::uniform)."""
    word = philox4x32(seed, position, stream, purpose)
    return ((word[0] << 32 | word[1]) >> 11) * 2.0 ** -53


def signed(seed):
    """A 64-bit unsigned seed as the int64 with its bits, which a tensor holds."""
    seed = int(seed) & ((1 << 64) - 1)
    return seed - (1 << 64) if seed >= 1 << 63 else seed


# --- the same draws in torch (int64 arithmetic, exact) ------------------------------------------------------------------

def _mulhilo(a, b):
    """(hi, lo) 32-bit words of the 64-bit product of the constant a and the tensor b (values in [0, 2^32))."""
    ah, al = a >> 16, a & 0xFFFF
    bh, bl = b >> 16, b & 0xFFFF
    mid = ah * bl + al * bh
    low = al * bl + ((mid & 0xFFFF) << 16)
    return ((ah * bh + (mid >> 16) + (low >> 32)) & WORD), low & WORD


def uniform_words(k0, k1, c0, c1, stream, purpose):
    """Core's uniform from the 32-bit words of the seed (k0 low, k1 high) and the position (c0, c1), int64 tensors
    holding values in [0, 2^32), broadcast together with stream; FP64, bit-identical to crit::core::uniform."""
    import torch
    c0 = torch.as_tensor(c0)
    # a stream the host names is written on the position's device (no copy from the host)
    c2 = stream & WORD if isinstance(stream, torch.Tensor) else torch.zeros_like(c0) + (int(stream) & WORD)
    c3 = torch.zeros_like(c0) + (int(purpose) & WORD)
    k0, k1, c0, c1, c2, c3 = torch.broadcast_tensors(torch.as_tensor(k0), torch.as_tensor(k1), c0, torch.as_tensor(c1),
                                                     c2, c3)
    for round_ in range(10):
        if round_:
            k0, k1 = (k0 + 0x9E3779B9) & WORD, (k1 + 0xBB67AE85) & WORD
        hi0, lo0 = _mulhilo(0xD2511F53, c0)
        hi1, lo1 = _mulhilo(0xCD9E8D57, c2)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
    bits = (c0 << 21) | (c1 >> 11)
    return bits.double() * 2.0 ** -53


def uniforms(seed, position, stream, purpose):
    """Core's uniform(seed, position, stream, purpose) for tensors of int64 seeds (any 64-bit pattern), positions and
    streams (broadcast together), FP64; bit-identical to crit::core::uniform and uniform()."""
    import torch
    seed, position = torch.as_tensor(seed), torch.as_tensor(position)
    return uniform_words(seed & WORD, (seed >> 32) & WORD, position & WORD, (position >> 32) & WORD, stream, purpose)
