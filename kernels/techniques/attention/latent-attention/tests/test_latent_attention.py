"""latent-attention against attention-state's float64 reference (latent_attention.py) over the cached rows: decode
tokens and verify windows over shuffled pages, ranks and heads of the models that use it, sinks and log-sum-exps; a
token's bits the same alone, in a verify window and beside other rows; CUDA graph replay at other lengths; what it
refuses."""
import importlib.util
from pathlib import Path

import pytest
import torch
import triton

from crit_kernels.build import load

la = load("latent-attention")
dev = torch.device("cuda")
_spec = importlib.util.spec_from_file_location(
    "latent_reference", Path(__file__).resolve().parents[5] / "inference" / "techniques" / "attention" / "attention-state" / "code" /
    "latent_attention.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


class Cache:
    """Sequences of compressed rows (latent R, rotary key P) over shuffled pages."""

    def __init__(self, rank, rope, page, lengths, seed=0, dtype=torch.bfloat16):
        g = torch.Generator().manual_seed(seed)
        self.rank, self.rope, self.page = rank, rope, page
        width = max(-(-n // page) for n in lengths) + 1
        n_pages = width * len(lengths) + 2
        self.cache = torch.zeros(n_pages, page, rank + rope, dtype=dtype, device=dev)
        order = torch.randperm(n_pages, generator=g)
        self.tables = order[:width * len(lengths)].view(len(lengths), width).to(torch.int32).to(dev)
        for s, n in enumerate(lengths):
            latent = torch.randn(n, rank, generator=g).to(dev)
            rope_k = torch.randn(n, rope, generator=g).to(dev)
            la.write(latent, rope_k, self.slots(s, torch.arange(n, device=dev)), self.cache)

    def slots(self, s, positions):
        return self.tables[s][positions // self.page].long() * self.page + positions % self.page

    def rows(self, s, n):
        found = self.cache.view(-1, self.rank + self.rope)[self.slots(s, torch.arange(n, device=dev))].double()
        return found[:, :self.rank], found[:, self.rank:]

    def attend(self, q, rows, starts, firsts, columns, **kw):
        return la.attend(q, self.cache, self.tables, torch.tensor(rows, dtype=torch.int32, device=dev),
                         torch.tensor(starts, dtype=torch.int32, device=dev),
                         torch.tensor(firsts, dtype=torch.int64, device=dev), columns, self.page, rank=self.rank, **kw)


def _q(tokens, heads, width, seed, dtype=torch.bfloat16):
    return (torch.randn(tokens, heads, width, generator=torch.Generator().manual_seed(seed)) * 0.5).to(dev, dtype)


@pytest.mark.parametrize("rank,rope,heads,page", [(512, 64, 16, 64), (512, 64, 128, 16), (256, 64, 8, 32),
                                                 (128, 32, 20, 16)])
def test_windows_match_float64_latent_attention(rank, rope, heads, page):
    cache = Cache(rank, rope, page, [130, 64, 1, 517])
    rows, starts, firsts, counts = [0, 1, 2, 3], [0, 5, 10, 15], [125, 59, 0, 400], [5, 5, 1, 3]
    q = _q(20, heads, rank + rope, 3)
    scale = 192 ** -0.5
    sinks = torch.randn(heads, generator=torch.Generator().manual_seed(9)).to(dev)
    sinks[0] = float("-inf")
    for with_sinks in (False, True):
        lse = torch.empty(20, heads, device=dev)
        out = cache.attend(q, rows, starts, firsts, 5, scale=scale, lse=lse,
                           counts=torch.tensor(counts, dtype=torch.int32, device=dev),
                           sinks=sinks if with_sinks else None)
        for s, start, first, count in zip(rows, starts, firsts, counts):
            latent, rope_k = cache.rows(s, first + count)
            seen = torch.arange(first + count, device=dev)[None, :] <= first + torch.arange(count, device=dev)[:, None]
            span = slice(start, start + count)
            want, want_lse = ref.latent_attention(q[span, :, :rank], q[span, :, rank:], latent, rope_k, seen, scale,
                                                  sinks if with_sinks else None)
            torch.testing.assert_close(out[span].double(), want, atol=8e-3, rtol=2e-2)
            torch.testing.assert_close(lse[span].double(), want_lse, atol=1e-3, rtol=1e-4)


def test_a_tokens_bits_are_its_own_alone_in_a_window_and_beside_other_rows():
    cache = Cache(512, 64, 64, [700, 300, 2100], seed=2)
    q = _q(24, 16, 576, 5)
    together = cache.attend(q, [0, 1, 2], [0, 8, 16], [690, 290, 2090], 8)
    for r, (start, first) in enumerate(zip([0, 8, 16], [690, 290, 2090])):
        for c in range(8):
            alone = cache.attend(q[start + c:start + c + 1], [r], [0], [first + c], 1)
            assert torch.equal(alone[0], together[start + c]), (r, c)
        window = cache.attend(q[start:start + 8], [r], [0], [first], 8)
        assert torch.equal(window, together[start:start + 8]), r


def test_the_speed_knobs_keep_every_bit():
    global la
    default = la
    cache = Cache(512, 64, 64, [3000], seed=4)
    q = _q(4, 16, 576, 6)
    base = cache.attend(q, [0], [0], [2996], 4)
    ran = 0
    try:
        for knobs in ({"BLOCK_M": 32}, {"BLOCK_M": 32, "VSPLIT": 1}, {"STAGES": 2}, {"WARPS": 8}, {"VSPLIT": 4},
                      {"WARPS": 2}, {"PIECE": 32, "BLOCK_M": 32, "STAGES": 2, "VSPLIT": 1}):
            la = load("latent-attention", knobs={"window": knobs})
            try:
                got = cache.attend(q, [0], [0], [2996], 4)
            except triton.runtime.errors.OutOfResources:   # tiles this GPU's shared memory cannot hold
                continue
            ran += 1
            assert torch.equal(got, base) or "PIECE" in knobs, knobs
            torch.testing.assert_close(got.float(), base.float(), atol=8e-3, rtol=2e-2)
        assert ran >= 4
    finally:
        la = default


def test_the_default_knobs_fit_the_devices_shared_memory_at_a_wide_rotary_key():
    # Rank 512 with a 128-wide rotary key (a K = V full-attention layer read as latent rows): the window tiles at the
    # defaults (64 rows, three stages) take 110,784 bytes, past the 101,376 an sm_120 block opts into. The launch
    # steps the knobs down (a stage, then rows a program) to the first that fits, which keeps a token's bits.
    global la
    rank, rope, heads, page = 512, 128, 8, 64
    cache = Cache(rank, rope, page, [700, 2100], seed=21)
    q = _q(16, heads, rank + rope, 22)   # windows of 8 columns: 64 query rows a program at the defaults
    scale = (rank + rope) ** -0.5
    for fused in (False, True):
        out = cache.attend(q, [0, 1], [0, 8], [692, 2092], 8, scale=scale, fused=fused)
        for s, start, first in ((0, 0, 692), (1, 8, 2092)):
            latent, rope_k = cache.rows(s, first + 8)
            seen = torch.arange(first + 8, device=dev)[None, :] <= first + torch.arange(8, device=dev)[:, None]
            want, _ = ref.latent_attention(q[start:start + 8, :, :rank], q[start:start + 8, :, rank:], latent, rope_k,
                                           seen, scale)
            torch.testing.assert_close(out[start:start + 8].double(), want, atol=8e-3, rtol=2e-2)
        # the bits of the knobs it fell back to, launched as given
        fitted = next(k for (at, _), k in la.FITTED.items() if at[0] == ("fused" if fused else "window")
                      and at[1:4] == (rank, rope, heads))
        default = la
        try:
            la = load("latent-attention", knobs={"window": fitted})
            assert torch.equal(cache.attend(q, [0, 1], [0, 8], [692, 2092], 8, scale=scale, fused=fused), out)
        finally:
            la = default
    chunk = _q(70, heads, rank + rope, 23)
    got = la.prefill(chunk, cache.cache, cache.tables[1], 2000, page, rank=rank, scale=scale)
    latent, rope_k = cache.rows(1, 2070)
    seen = torch.arange(2070, device=dev)[None, :] <= 2000 + torch.arange(70, device=dev)[:, None]
    want, _ = ref.latent_attention(chunk[:, :, :rank], chunk[:, :, rank:], latent, rope_k, seen, scale)
    torch.testing.assert_close(got.double(), want, atol=8e-3, rtol=2e-2)


def test_one_cuda_graph_replays_at_every_length():
    cache = Cache(512, 64, 64, [4000], seed=3)
    q = _q(1, 16, 576, 7)
    first = torch.tensor([10], dtype=torch.int64, device=dev)
    args = (cache.cache, cache.tables, torch.zeros(1, dtype=torch.int32, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev), first, 1, 64)
    out = torch.empty(1, 16, 512, dtype=torch.bfloat16, device=dev)
    la.attend(q, *args, rank=512, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        la.attend(q, *args, rank=512, out=out)
    for at in (0, 63, 64, 1000, 3999):
        first.fill_(at)
        graph.replay()
        assert torch.equal(out, cache.attend(q, [0], [0], [at], 1)), at


def test_what_it_cannot_read_is_refused():
    cache = Cache(512, 64, 64, [10])
    q = _q(1, 16, 576, 1)
    with pytest.raises(ValueError, match="BF16 or FP16 in the cache's dtype"):
        cache.attend(q.float(), [0], [0], [5], 1)
    with pytest.raises(ValueError, match="powers of two"):
        la.attend(q, cache.cache, cache.tables, *(torch.zeros(1, dtype=t, device=dev) for t in
                                                 (torch.int32, torch.int32, torch.int64)), 1, 64, rank=500)
    with pytest.raises(ValueError, match="columns a row"):
        cache.attend(q, [0], [0], [5], 65)
    with pytest.raises(ValueError, match="sinks are contiguous FP32"):
        cache.attend(q, [0], [0], [5], 1, sinks=torch.zeros(3, device=dev))


class Fp8Cache(Cache):
    """The same sequences in an E4M3 cache with its scales (write()'s rule)."""

    def __init__(self, rank, rope, page, lengths, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.rank, self.rope, self.page = rank, rope, page
        width = max(-(-n // page) for n in lengths) + 1
        n_pages = width * len(lengths) + 2
        self.cache = torch.zeros(n_pages, page, rank + rope, dtype=torch.float8_e4m3fn, device=dev)
        self.scales = torch.zeros(n_pages, page, 2, device=dev)
        order = torch.randperm(n_pages, generator=g)
        self.tables = order[:width * len(lengths)].view(len(lengths), width).to(torch.int32).to(dev)
        for s, n in enumerate(lengths):
            latent = torch.randn(n, rank, generator=g).to(dev)
            rope_k = torch.randn(n, rope, generator=g).to(dev) * 3
            la.write(latent, rope_k, self.slots(s, torch.arange(n, device=dev)), self.cache, self.scales)

    def rows(self, s, n):
        slots = self.slots(s, torch.arange(n, device=dev))
        codes = self.cache.view(-1, self.rank + self.rope)[slots].double()
        sc = self.scales.view(-1, 2)[slots].double()
        return codes[:, :self.rank] * sc[:, :1], codes[:, self.rank:] * sc[:, 1:]

    def attend(self, q, rows, starts, firsts, columns, **kw):
        return super().attend(q, rows, starts, firsts, columns, scales=self.scales, **kw)


def test_an_e4m3_cache_matches_float64_over_its_stored_values_and_keeps_a_tokens_bits():
    cache = Fp8Cache(512, 64, 64, [130, 517], seed=6)
    q = _q(8, 16, 576, 8)
    lse = torch.empty(8, 16, device=dev)
    out = cache.attend(q, [0, 1], [0, 4], [126, 513], 4, scale=192 ** -0.5, lse=lse)
    for s, start, first in ((0, 0, 126), (1, 4, 513)):
        latent, rope_k = cache.rows(s, first + 4)
        seen = torch.arange(first + 4, device=dev)[None, :] <= first + torch.arange(4, device=dev)[:, None]
        span = slice(start, start + 4)
        want, want_lse = ref.latent_attention(q[span, :, :512], q[span, :, 512:], latent, rope_k, seen, 192 ** -0.5)
        torch.testing.assert_close(out[span].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[span].double(), want_lse, atol=1e-3, rtol=1e-4)
        for c in range(4):
            alone = cache.attend(q[start + c:start + c + 1], [s], [0], [first + c], 1, scale=192 ** -0.5)
            assert torch.equal(alone[0], out[start + c]), (s, c)
    with pytest.raises(ValueError, match="E4M3 cache takes its scales"):
        la.attend(q, cache.cache, cache.tables, *(torch.zeros(1, dtype=t, device=dev) for t in
                                                 (torch.int32, torch.int32, torch.int64)), 1, 64, rank=512)


@pytest.mark.parametrize("rank,rope,heads,page,fp8", [(512, 64, 16, 64, False), (512, 64, 128, 16, False),
                                                     (128, 32, 20, 16, False), (512, 64, 16, 64, True)])
def test_a_fused_launch_has_the_split_launchs_bits(rank, rope, heads, page, fp8):
    """attend(fused=True) folds a tile's partitions in the reading program: every token's output and log-sum-exp are
    the split launch's bit for bit (rows of several lengths, sinks), and a prompt chunk read as windows of 64 columns
    has the bits of its tokens decoded one by one."""
    cache = (Fp8Cache if fp8 else Cache)(rank, rope, page, [700, 300, 2100], seed=4)
    width = rank + rope
    q = _q(24, heads, width, 6)
    sinks = torch.randn(heads, generator=torch.Generator().manual_seed(7)).to(dev)
    found = {}
    for fused in (False, True):
        lse = torch.empty(24, heads, device=dev)
        out = cache.attend(q, [0, 1, 2], [0, 8, 16], [690, 290, 2090], 8, lse=lse, sinks=sinks, fused=fused)
        found[fused] = (out, lse)
    assert torch.equal(found[True][0], found[False][0])
    assert torch.equal(found[True][1].view(torch.int32), found[False][1].view(torch.int32))
    chunk = _q(150, heads, width, 9)
    counts = torch.tensor([64, 64, 22], dtype=torch.int32, device=dev)
    windows = cache.attend(chunk, [2, 2, 2], [0, 64, 128], [1900, 1964, 2028], 64, counts=counts, fused=True)
    for t in (0, 1, 63, 64, 100, 127, 128, 149):
        alone = cache.attend(chunk[t:t + 1], [2], [0], [1900 + t], 1, fused=False)
        assert torch.equal(alone[0], windows[t]), t
    # None: the split launch for a decode row, the fused one where the partials would not fit PARTIAL_BYTES.
    limit = la.PARTIAL_BYTES
    try:
        la.PARTIAL_BYTES = 0
        auto = cache.attend(q, [0, 1, 2], [0, 8, 16], [690, 290, 2090], 8, sinks=sinks)
    finally:
        la.PARTIAL_BYTES = limit
    assert torch.equal(auto, found[False][0])


@pytest.mark.parametrize("rank,rope,heads,page", [(512, 64, 16, 64), (512, 64, 128, 16), (128, 32, 20, 16)])
def test_prompt_chunks_match_float64_latent_attention(rank, rope, heads, page):
    cache = Cache(rank, rope, page, [900], seed=11)
    sinks = torch.randn(heads, generator=torch.Generator().manual_seed(12)).to(dev)
    for position, T in ((0, 70), (400, 133), (899 - 37, 38)):
        q = _q(T, heads, rank + rope, position + 1)
        for s in (None, sinks):
            lse = torch.empty(T, heads, device=dev)
            out = la.prefill(q, cache.cache, cache.tables[0], position, page, rank=rank, scale=192 ** -0.5, lse=lse,
                             sinks=s)
            latent, rope_k = cache.rows(0, position + T)
            seen = torch.arange(position + T, device=dev)[None, :] <= position + torch.arange(T, device=dev)[:, None]
            want, want_lse = ref.latent_attention(q[:, :, :rank], q[:, :, rank:], latent, rope_k, seen, 192 ** -0.5, s)
            torch.testing.assert_close(out.double(), want, atol=8e-3, rtol=2e-2)
            # BF16 probabilities summed on the tensor cores: over a chunk's first tokens' few positions their rounding
            # does not average out (up to about 2^-9 of the sum).
            torch.testing.assert_close(lse.double(), want_lse, atol=2e-3, rtol=1e-4)


def test_a_prompt_tokens_bits_do_not_follow_its_chunks_length_and_a_graph_replays_at_device_positions():
    cache = Cache(512, 64, 64, [3000], seed=13)
    q = _q(200, 16, 576, 14)
    full = la.prefill(q, cache.cache, cache.tables[0], 2000, 64, rank=512)
    for T in (1, 37, 64, 129):
        assert torch.equal(la.prefill(q[:T], cache.cache, cache.tables[0], 2000, 64, rank=512), full[:T]), T
    position = torch.tensor([0], dtype=torch.int64, device=dev)
    out = torch.empty(200, 16, 512, dtype=torch.bfloat16, device=dev)
    la.prefill(q, cache.cache, cache.tables[0], position, 64, rank=512, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        la.prefill(q, cache.cache, cache.tables[0], position, 64, rank=512, out=out)
    for at in (0, 700, 2799):
        position.fill_(at)
        graph.replay()
        assert torch.equal(out, la.prefill(q, cache.cache, cache.tables[0], at, 64, rank=512)), at


def test_prompt_rows_of_several_sequences_have_each_rows_own_bits():
    """prefill_rows: several sequences' chunks in one launch (lengths that leave tiles part-filled, one token, a
    sequence's chunk at another position), each token with the bits prefill() gives its row alone, lse and sinks too."""
    cache = Cache(512, 64, 64, [900, 300, 1200, 70], seed=21)
    sinks = torch.randn(16, generator=torch.Generator().manual_seed(22)).to(dev)
    rows = [(0, 133, 400), (1, 1, 299), (2, 64, 0), (3, 37, 33)]   # (sequence, tokens, first position)
    counts = [n for _, n, _ in rows]
    starts = [sum(counts[:i]) for i in range(len(rows))]
    q = _q(sum(counts), 16, 576, 23)
    tables = cache.tables[[s for s, _, _ in rows]].contiguous()
    for s in (None, sinks):
        lse = torch.empty(sum(counts), 16, device=dev)
        out = la.prefill_rows(q, cache.cache, tables, starts, counts, [p for _, _, p in rows], 64, rank=512,
                              lse=lse, sinks=s)
        for (seq, n, position), first in zip(rows, starts):
            alone_lse = torch.empty(n, 16, device=dev)
            alone = la.prefill(q[first:first + n], cache.cache, cache.tables[seq], position, 64, rank=512,
                               lse=alone_lse, sinks=s)
            assert torch.equal(out[first:first + n], alone), (seq, n)
            assert torch.equal(lse[first:first + n], alone_lse), (seq, n)


def test_a_prompt_chunk_over_an_e4m3_cache_matches_float64_over_its_stored_values():
    cache = Fp8Cache(512, 64, 64, [600], seed=15)
    q = _q(90, 16, 576, 16)
    out = la.prefill(q, cache.cache, cache.tables[0], 500, 64, rank=512, scale=192 ** -0.5, scales=cache.scales)
    latent, rope_k = cache.rows(0, 590)
    seen = torch.arange(590, device=dev)[None, :] <= 500 + torch.arange(90, device=dev)[:, None]
    want, _ = ref.latent_attention(q[:, :, :512], q[:, :, 512:], latent, rope_k, seen, 192 ** -0.5)
    torch.testing.assert_close(out.double(), want, atol=8e-3, rtol=2e-2)


def test_the_partitions_rule_counts_the_orders_multiprocessors_never_the_devices(monkeypatch):
    found = [la.partitions(torch.device("cuda"), heads, 512, 64, 64) for heads in (16, 64, 128)]
    monkeypatch.setattr(la, "_multiprocessors", lambda device: 46)   # a smaller GPU
    assert [la.partitions(torch.device("cuda"), heads, 512, 64, 64) for heads in (16, 64, 128)] == found
    assert la.ORDER_MULTIPROCESSORS == 170


def _lists(ends, k, block, seed):
    """A list a token over the positions before `ends` [T] (its last position + 1): up to k - 1 blocks ascending, then
    -1, then the block of its own position, as a sparse indexer gives them."""
    g, found = torch.Generator().manual_seed(seed), torch.full((len(ends), k), -1, dtype=torch.int32)
    for t, end in enumerate(ends):
        own = (end - 1) // block
        picks = torch.randperm(own, generator=g)[:k - 1].sort().values if own else torch.empty(0, dtype=torch.int64)
        found[t, :len(picks)], found[t, -1] = picks.to(torch.int32), own
    return found.to(dev)


def _wanted(cache, s, q, first, scale, sinks=None, sliding=0, blocks=None, block=1):
    """The float64 reference of tokens at first, first + 1, ... of sequence s under a window or their lists."""
    n = first + q.shape[0]
    latent, rope_k = cache.rows(s, n)
    at, lim = torch.arange(n, device=dev), first + torch.arange(q.shape[0], device=dev)[:, None]
    seen = at[None, :] <= lim
    if sliding:
        seen &= at[None, :] > lim - sliding
    if blocks is not None:
        seen &= (blocks[:, :, None].long() == (at // block)[None, None, :]).any(1)
    return ref.latent_attention(q[:, :, :cache.rank], q[:, :, cache.rank:], latent, rope_k, seen, scale, sinks)


GEOMETRIES = [(512, 64, 64, 64, False), (512, 64, 16, 16, True), (128, 32, 20, 16, False)]


@pytest.mark.parametrize("rank,rope,heads,page,fp8", GEOMETRIES)
@pytest.mark.parametrize("block,k", [(1, 200), (4, 33)])
def test_block_lists_match_float64_and_a_token_has_one_result_split_fused_alone_and_in_a_window(
        rank, rope, heads, page, fp8, block, k):
    cache = (Fp8Cache if fp8 else Cache)(rank, rope, page, [700, 40, 2100], seed=31)
    scale, columns, firsts = 192 ** -0.5, 8, [692, 0, 2090]   # the second row's lists: a few blocks, then -1
    q = _q(24, heads, rank + rope, 32)
    blocks = _lists([first + c + 1 for first in firsts for c in range(columns)], k, block, 33)
    sinks = torch.randn(heads, generator=torch.Generator().manual_seed(34)).to(dev)
    given = dict(scale=scale, sinks=sinks, block_size=block)
    lse = torch.empty(24, heads, device=dev)
    split = cache.attend(q, [0, 1, 2], [0, 8, 16], firsts, columns, lse=lse, blocks=blocks, fused=False, **given)
    for s, first in enumerate(firsts):
        span = slice(s * columns, (s + 1) * columns)
        want, want_lse = _wanted(cache, s, q[span], first, scale, sinks, blocks=blocks[span], block=block)
        torch.testing.assert_close(split[span].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[span].double(), want_lse, atol=2e-3, rtol=1e-4)
        for c in range(columns):
            t = s * columns + c
            alone = cache.attend(q[t:t + 1], [s], [0], [first + c], 1, blocks=blocks[t:t + 1], **given)
            assert torch.equal(alone[0], split[t]), (s, c)
    fused_lse = torch.empty(24, heads, device=dev)
    fused = cache.attend(q, [0, 1, 2], [0, 8, 16], firsts, columns, lse=fused_lse, blocks=blocks, fused=True, **given)
    assert torch.equal(fused, split) and torch.equal(fused_lse, lse)
    for s, first in enumerate(firsts):   # the prompt reader: one softmax over the list
        span = slice(s * columns, (s + 1) * columns)
        got = la.prefill(q[span], cache.cache, cache.tables[s], first, page, rank=rank, blocks=blocks[span],
                         scales=getattr(cache, "scales", None), **given)
        want, _ = _wanted(cache, s, q[span], first, scale, sinks, blocks=blocks[span], block=block)
        torch.testing.assert_close(got.double(), want, atol=8e-3, rtol=2e-2)


@pytest.mark.parametrize("rank,rope,heads,page,fp8", GEOMETRIES)
@pytest.mark.parametrize("sliding", [1, 37, 128])
def test_a_sliding_window_matches_float64_and_a_token_has_one_result(rank, rope, heads, page, fp8, sliding):
    cache = (Fp8Cache if fp8 else Cache)(rank, rope, page, [700, 40, 2100], seed=41)
    scale, columns, firsts = 192 ** -0.5, 8, [692, 0, 2090]
    q = _q(24, heads, rank + rope, 42)
    lse, fused_lse = torch.empty(24, heads, device=dev), torch.empty(24, heads, device=dev)
    given = dict(scale=scale, sliding=sliding)
    split = cache.attend(q, [0, 1, 2], [0, 8, 16], firsts, columns, lse=lse, fused=False, **given)
    fused = cache.attend(q, [0, 1, 2], [0, 8, 16], firsts, columns, lse=fused_lse, fused=True, **given)
    assert torch.equal(fused, split) and torch.equal(fused_lse, lse)
    for s, first in enumerate(firsts):
        span = slice(s * columns, (s + 1) * columns)
        want, want_lse = _wanted(cache, s, q[span], first, scale, sliding=sliding)
        torch.testing.assert_close(split[span].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[span].double(), want_lse, atol=2e-3, rtol=1e-4)
        for c in range(columns):
            alone = cache.attend(q[s * columns + c:s * columns + c + 1], [s], [0], [first + c], 1, **given)
            assert torch.equal(alone[0], split[s * columns + c]), (s, c)
    scales = getattr(cache, "scales", None)
    chunk = _q(200, heads, rank + rope, 43)
    got = la.prefill(chunk, cache.cache, cache.tables[2], 1800, page, rank=rank, scales=scales, **given)
    torch.testing.assert_close(got.double(), _wanted(cache, 2, chunk, 1800, scale, sliding=sliding)[0], atol=8e-3,
                               rtol=2e-2)
    several = la.prefill_rows(chunk, cache.cache, cache.tables[[0, 2]].contiguous(), [0, 90], [90, 110], [500, 1800],
                              page, rank=rank, scales=scales, **given)
    for s, at, n, position in ((0, 0, 90, 500), (2, 90, 110, 1800)):
        assert torch.equal(several[at:at + n], la.prefill(chunk[at:at + n], cache.cache, cache.tables[s], position,
                                                          page, rank=rank, scales=scales, **given))


def test_a_window_past_every_position_and_a_list_of_every_block_read_what_the_dense_launch_reads():
    cache = Cache(512, 64, 64, [300], seed=51)
    q = _q(1, 64, 576, 52)
    dense = cache.attend(q, [0], [0], [299], 1)
    torch.testing.assert_close(cache.attend(q, [0], [0], [299], 1, sliding=4096), dense, atol=8e-3, rtol=2e-2)
    every = torch.arange(300, dtype=torch.int32, device=dev)[None]
    torch.testing.assert_close(cache.attend(q, [0], [0], [299], 1, blocks=every, block_size=1), dense, atol=8e-3,
                               rtol=2e-2)
    with pytest.raises(ValueError, match="without block lists"):
        cache.attend(q, [0], [0], [299], 1, blocks=every, block_size=1, sliding=8)
    with pytest.raises(ValueError, match="block_size"):
        cache.attend(q, [0], [0], [299], 1, blocks=every)
    with pytest.raises(ValueError, match="blocks are int32"):
        cache.attend(q, [0], [0], [299], 1, blocks=every.long(), block_size=1)


def test_one_cuda_graph_replays_lists_at_device_positions():
    cache = Cache(512, 64, 64, [3000], seed=61)
    T, q = 40, _q(40, 64, 576, 62)
    position = torch.tensor([100], dtype=torch.int64, device=dev)
    blocks = _lists([100 + t + 1 for t in range(T)], 129, 1, 63)
    out = torch.empty(T, 64, 512, dtype=torch.bfloat16, device=dev)
    given = dict(rank=512, block_size=1)
    la.prefill(q, cache.cache, cache.tables[0], position, 64, blocks=blocks, out=out, **given)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        la.prefill(q, cache.cache, cache.tables[0], position, 64, blocks=blocks, out=out, **given)
    for at in (0, 1000, 2900):
        position.fill_(at)
        blocks.copy_(_lists([at + t + 1 for t in range(T)], 129, 1, at + 1))
        graph.replay()
        assert torch.equal(out, la.prefill(q, cache.cache, cache.tables[0], at, 64, blocks=blocks, **given)), at


def test_block_lists_compile_one_kernel_for_every_chunk_table_and_list_length():
    kernel = la._kernels._listed_fused_kernel

    def compiled():
        return sum(len(cache[0]) for cache in kernel.device_caches.values())
    found = []
    for pages, T, k in ((1, 16, 16), (7, 5, 9), (16, 1, 32), (3, 23, 7)):
        cache = Cache(128, 64, 64, [pages * 64])
        first = pages * 64 - T
        q = _q(T, 8, 192, 70)
        la.prefill(q, cache.cache, cache.tables[0][:pages], first, 64, rank=128, scale=192 ** -0.5,
                   blocks=_lists([first + t + 1 for t in range(T)], k, 1, 71), block_size=1)
        found.append(compiled())
    assert found == found[:1] * 4
