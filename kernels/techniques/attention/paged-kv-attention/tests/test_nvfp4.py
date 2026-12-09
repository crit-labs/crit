"""nvfp4 pages against the NVFP4 host codec (crit_plugins.encodings.nvfp4_kv_rows, the oracle) and a float64 reference:
writes code for code the codec's, decode and verify windows (split, fused, trees, block lists, fresh rows), prompt
chunks (one sequence and several in a launch, fresh rows) within the tolerance of the other page kinds against float64
attention over the decoded rows, the CUDA tile's window, fused and prompt structures at d 64, 128 and 256 within the
same tolerance and invariant bit for bit as their kernel.json says, the Triton flash structures refused, and every
structure that reads nvfp4 compiled offline for GPUs from sm_80 on (no FP4 instruction is needed: the products run
in BF16)."""
import inspect
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_paged_kv_attention import _q, dev, pk, reference  # noqa: E402

encodings = pytest.importorskip("crit_plugins.encodings")
WIDTH = {64: 36, 128: 72, 256: 144}   # a row's bytes: dim / 2 + dim / 16


class Cache:
    """One layer's nvfp4 pages for several sequences over shuffled pages, written by pk.write."""

    def __init__(self, hkv, d, dv, page, lengths, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.hkv, self.d, self.dv, self.page = hkv, d, dv, page
        self.multipliers = (1.0, 1.0)
        width = max(math.ceil(n / page) for n in lengths) + 1
        n_pages = width * len(lengths) + 3
        self.k = torch.zeros(n_pages, page, hkv, WIDTH[d], dtype=torch.uint8, device=dev)
        self.v = torch.zeros(n_pages, page, hkv, WIDTH[dv], dtype=torch.uint8, device=dev)
        self.ks = torch.zeros(n_pages, page, hkv, dtype=torch.float32, device=dev)
        self.vs = torch.zeros_like(self.ks)
        order = torch.randperm(n_pages, generator=g)
        self.tables = order[:width * len(lengths)].view(len(lengths), width).to(torch.int32).to(dev)
        for s, n in enumerate(lengths):
            self.write(s, 0, torch.randn(n, hkv, d, generator=g).to(dev), torch.randn(n, hkv, dv, generator=g).to(dev))

    def slots(self, s, positions):
        positions = torch.as_tensor(positions, device=dev)
        return self.tables[s][positions // self.page].long() * self.page + positions % self.page

    def write(self, s, start, keys, values):
        slots = self.slots(s, torch.arange(start, start + keys.shape[0], device=dev))
        pk.write(keys, values, slots, self.k, self.v, "nvfp4", self.ks, self.vs)

    def rows(self, s, n):
        """The stored keys and values of positions 0..n-1 of sequence s, decoded by the host codec to float64."""
        slots = self.slots(s, torch.arange(n, device=dev))
        k = encodings.nvfp4_kv_values(self.k.view(-1, self.hkv, WIDTH[self.d])[slots], self.d).double()
        v = encodings.nvfp4_kv_values(self.v.view(-1, self.hkv, WIDTH[self.dv])[slots], self.dv).double()
        k = k * self.ks.view(-1, self.hkv)[slots].double()[..., None]
        v = v * self.vs.view(-1, self.hkv)[slots].double()[..., None]
        return k, v

    def attend(self, q, rows, starts, firsts, columns, **kw):
        return pk.attend(q.to(torch.bfloat16), self.k, self.v, "nvfp4", self.tables,
                         torch.tensor(rows, dtype=torch.int32, device=dev),
                         torch.tensor(starts, dtype=torch.int32, device=dev),
                         torch.tensor(firsts, dtype=torch.int64, device=dev), columns, self.page,
                         key_scales=self.ks, value_scales=self.vs, **kw)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("d,dv", [(128, 128), (64, 128), (256, 256)])
def test_writes_are_the_host_codecs_code_for_code_and_skip_negative_slots(d, dv):
    g = torch.Generator().manual_seed(1)
    keys, values = torch.randn(40, 3, d, generator=g).to(dev) * 3, torch.randn(40, 3, dv, generator=g).to(dev)
    keys[5] = 0.0                                   # a row of zeros: g = 1, every code 0
    keys[6, 0, :16] = 1e-3                          # a block far below its row's maximum (small E4M3 scales)
    values[9] *= 1e-20                              # a tiny row, whose g is still finite
    keys, values = keys.to(torch.bfloat16), values.to(torch.bfloat16)
    k = torch.zeros(64, 3, WIDTH[d], dtype=torch.uint8, device=dev)
    v = torch.zeros(64, 3, WIDTH[dv], dtype=torch.uint8, device=dev)
    ks, vs = torch.zeros(64, 3, device=dev), torch.zeros(64, 3, device=dev)
    slots = torch.randperm(64, device=dev)[:40]
    slots[7] = -1
    pk.write(keys, values, slots, k, v, "nvfp4", ks, vs)
    keep = slots >= 0
    for x, store, scales in ((keys, k, ks), (values, v, vs)):
        want, want_scale = encodings.nvfp4_kv_rows(x[keep])
        assert torch.equal(store[slots[keep]], want)
        assert torch.equal(scales[slots[keep]], want_scale)
        untouched = torch.ones(64, dtype=torch.bool, device=dev)
        untouched[slots[keep]] = False
        assert not bool(store[untouched].float().abs().sum())


SHAPES = [(8, 2, 128, 128), (24, 4, 256, 256), (12, 2, 64, 128)]


@pytest.mark.kernels_ci
@pytest.mark.parametrize("hq,hkv,d,dv", SHAPES)
@pytest.mark.parametrize("fused", [False, True])
def test_windows_match_float64_attention_over_the_decoded_rows(hq, hkv, d, dv, fused):
    cache = Cache(hkv, d, dv, 16, [130, 64, 1, 517])
    rows, starts, firsts, counts = [0, 1, 2, 3], [0, 5, 10, 15], [125, 59, 0, 400], [5, 5, 1, 3]
    q = _q(20, hq, d, 3)
    lse = torch.empty(20, hq, device=dev)
    out = cache.attend(q, rows, starts, firsts, 5, lse=lse, fused=fused,
                       counts=torch.tensor(counts, dtype=torch.int32, device=dev))
    qd = q.to(torch.bfloat16).double()
    for s, start, first, count in zip(rows, starts, firsts, counts):
        keys, values = cache.rows(s, first + count)
        for c in range(count):
            seen = torch.arange(first + count, device=dev) <= first + c
            want, want_lse = reference(qd[start + c], keys, values, seen, d ** -0.5)
            torch.testing.assert_close(out[start + c].double(), want, atol=8e-3, rtol=2e-2)
            torch.testing.assert_close(lse[start + c].double(), want_lse, atol=1e-3, rtol=1e-4)


@pytest.mark.kernels_ci
def test_rows_and_columns_are_invariant_bit_for_bit():
    cache = Cache(4, 256, 256, 16, [700, 300])
    q = _q(16, 24, 256, 5)
    together = cache.attend(q, [0, 1], [0, 8], [690, 290], 8)
    for s, start, first in zip([0, 1], [0, 8], [690, 290]):
        assert torch.equal(cache.attend(q[start:start + 8], [s], [0], [first], 8), together[start:start + 8])
        for c in range(8):
            assert torch.equal(cache.attend(q[start + c:start + c + 1], [s], [0], [first + c], 1)[0],
                               together[start + c])


@pytest.mark.kernels_ci
def test_a_tree_sees_its_ancestors():
    cache = Cache(2, 128, 128, 16, [400])
    parents = torch.tensor([-1, 0, 0, 1, 1, 2, 5, 3], dtype=torch.int64, device=dev)
    q = _q(8, 8, 128, 6)
    out = cache.attend(q, [0], [0], [392], 8, parents=parents)
    keys, values = cache.rows(0, 400)
    qd = q.to(torch.bfloat16).double()
    for c in range(8):
        found, p = {c}, int(parents[c])
        while p >= 0:
            found.add(p)
            p = int(parents[p])
        seen = torch.tensor([n < 392 or (n - 392) in found for n in range(400)], device=dev)
        torch.testing.assert_close(out[c].double(), reference(qd[c], keys, values, seen, 128 ** -0.5)[0],
                                   atol=8e-3, rtol=2e-2)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("block_size", [4, 80])
def test_block_lists_see_only_their_blocks(block_size):
    cache = Cache(2, 128, 128, 16, [1000])
    g = torch.Generator().manual_seed(9)
    q = _q(4, 8, 128, 7)
    nblk = math.ceil(1000 / block_size)
    blocks = torch.full((4, 12), -1, dtype=torch.int32)
    for t in range(4):
        chosen = torch.randperm(nblk, generator=g)[:10 - t].sort().values
        blocks[t, :len(chosen)] = chosen.to(torch.int32)
    blocks = blocks.to(dev)
    out = cache.attend(q, [0], [0], [996], 4, blocks=blocks, block_size=block_size)
    keys, values = cache.rows(0, 1000)
    qd = q.to(torch.bfloat16).double()
    n = torch.arange(1000, device=dev)
    for t in range(4):
        listed = blocks[t][blocks[t] >= 0].long()
        seen = (n // block_size)[:, None].eq(listed[None, :]).any(1) & (n <= 996 + t)
        torch.testing.assert_close(out[t].double(), reference(qd[t], keys, values, seen, 128 ** -0.5)[0],
                                   atol=8e-3, rtol=2e-2)


@pytest.mark.kernels_ci
def test_a_fused_chunk_reads_its_own_keys_and_values_fresh():
    cache = Cache(2, 128, 128, 16, [700])
    g = torch.Generator().manual_seed(21)
    T = 100
    q = _q(T, 8, 128, 22).to(torch.bfloat16)
    fk = torch.randn(T, 2, 128, generator=g).to(dev).to(torch.bfloat16)
    fv = torch.randn(T, 2, 128, generator=g).to(dev).to(torch.bfloat16)
    at, split = 200, 37
    frontier = torch.full((1,), at, dtype=torch.int64, device=dev)
    first = torch.full((1,), at + split, dtype=torch.int64, device=dev)
    starts = torch.tensor([0, 64], dtype=torch.int32, device=dev)
    counts = torch.tensor([64, T - 64], dtype=torch.int32, device=dev)
    firsts = torch.tensor([at, at + 64], dtype=torch.int64, device=dev)
    out, lse = torch.empty_like(q), torch.empty(T, 8, device=dev)
    pk.attend(q, cache.k, cache.v, "nvfp4", cache.tables, torch.zeros(2, dtype=torch.int32, device=dev), starts,
              firsts, 64, 16, counts=counts, key_scales=cache.ks, value_scales=cache.vs, out=out, lse=lse,
              fused=True, fresh=(fk, fv, frontier, first))
    keys, values = cache.rows(0, at + split)
    keys, values = torch.cat([keys, fk[split:].double()]), torch.cat([values, fv[split:].double()])
    for t in (0, 41, 99):
        seen = torch.arange(at + T, device=dev) <= at + t
        want, want_lse = reference(q.double()[t], keys, values, seen, 128 ** -0.5)
        torch.testing.assert_close(out[t].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[t].double(), want_lse, atol=1e-3, rtol=1e-4)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("fresh", [False, True])
def test_prompt_chunks_match_float64_attention(fresh):
    cache = Cache(2, 128, 128, 16, [300])
    g = torch.Generator().manual_seed(4)
    q = _q(100, 8, 128, 4).to(torch.bfloat16)
    fk = torch.randn(100, 2, 128, generator=g).to(dev).to(torch.bfloat16)
    fv = torch.randn(100, 2, 128, generator=g).to(dev).to(torch.bfloat16)
    lse = torch.empty(100, 8, device=dev)
    out = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], 200, 16, key_scales=cache.ks,
                     value_scales=cache.vs, lse=lse, fresh=(fk, fv) if fresh else None)
    keys, values = cache.rows(0, 200 if fresh else 300)
    if fresh:
        keys, values = torch.cat([keys, fk.double()]), torch.cat([values, fv.double()])
    for t in (0, 37, 99):
        seen = torch.arange(300, device=dev) <= 200 + t
        want, want_lse = reference(q.double()[t], keys, values, seen, 128 ** -0.5)
        torch.testing.assert_close(out[t].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[t].double(), want_lse, atol=1e-3, rtol=1e-4)
    if not fresh:   # several sequences' chunks in one launch: each token the bits prefill() gives it
        both = pk.prefill_rows(torch.cat([q, q[:40]]), cache.k, cache.v, "nvfp4", cache.tables[:1].repeat(2, 1),
                               [0, 100], [100, 40], [200, 10], 16, key_scales=cache.ks, value_scales=cache.vs)
        assert torch.equal(both[:100], out)
        alone = pk.prefill(q[:40], cache.k, cache.v, "nvfp4", cache.tables[0], 10, 16, key_scales=cache.ks,
                           value_scales=cache.vs)
        assert torch.equal(both[100:], alone)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("hq,hkv,d", [(8, 2, 128), (24, 4, 256), (8, 8, 64)])
@pytest.mark.parametrize("fused", [False, True])
def test_the_cuda_tile_matches_float64_attention_over_the_decoded_rows(hq, hkv, d, fused):
    # The tile stages packed rows (72 bytes at d 128: 8-byte copies; 144 at d 256: 16; 36 at d 64: 4) and converts them
    # a block at a time to the queries' 16-bit type, exactly: within the split reader's tolerance of float64 attention.
    cache = Cache(hkv, d, d, 16, [130, 64, 1, 517])
    rows, starts, firsts, counts = [0, 1, 2, 3], [0, 5, 10, 15], [125, 59, 0, 400], [5, 5, 1, 3]
    q = _q(20, hq, d, 3)
    lse = torch.empty(20, hq, device=dev)
    out = cache.attend(q, rows, starts, firsts, 5, lse=lse, fused=fused, flash="cuda",
                       counts=torch.tensor(counts, dtype=torch.int32, device=dev))
    split = cache.attend(q, rows, starts, firsts, 5, counts=torch.tensor(counts, dtype=torch.int32, device=dev))
    qd = q.to(torch.bfloat16).double()
    for s, start, first, count in zip(rows, starts, firsts, counts):
        keys, values = cache.rows(s, first + count)
        for c in range(count):
            seen = torch.arange(first + count, device=dev) <= first + c
            want, want_lse = reference(qd[start + c], keys, values, seen, d ** -0.5)
            torch.testing.assert_close(out[start + c].double(), want, atol=8e-3, rtol=2e-2)
            torch.testing.assert_close(lse[start + c].double(), want_lse, atol=1e-3, rtol=1e-4)
            torch.testing.assert_close(out[start + c].double(), split[start + c].double(), atol=8e-3, rtol=2e-2)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("d", [128, 256])
def test_the_cuda_tiles_rows_and_columns_are_invariant_bit_for_bit(d):
    # cuda-window's kernel.json says row-exact: a column's bits follow its own query, keys and values only (item 8's
    # lesson: hold it at d 256 too, not at d 128 alone), and cuda-fused the window's bits (exact, bits_of).
    cache = Cache(4, d, d, 16, [700, 300])
    q = _q(16, 24, d, 5)
    together = cache.attend(q, [0, 1], [0, 8], [690, 290], 8, flash="cuda")
    assert torch.equal(cache.attend(q, [0, 1], [0, 8], [690, 290], 8, flash="cuda", fused=True), together)
    for s, start, first in zip([0, 1], [0, 8], [690, 290]):
        alone = cache.attend(q[start:start + 8], [s], [0], [first], 8, flash="cuda")
        assert torch.equal(alone, together[start:start + 8])
        for c in range(8):
            assert torch.equal(cache.attend(q[start + c:start + c + 1], [s], [0], [first + c], 1, flash="cuda")[0],
                               together[start + c])


@pytest.mark.kernels_ci
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("fresh", [False, True])
def test_cuda_prompt_chunks_match_float64_attention(d, fresh):
    assert pk.cuda_prompt(d, d, torch.bfloat16, "nvfp4", dev)
    cache = Cache(2, d, d, 16, [300])
    g = torch.Generator().manual_seed(4)
    q = _q(100, 8, d, 4).to(torch.bfloat16)
    fk = torch.randn(100, 2, d, generator=g).to(dev).to(torch.bfloat16)
    fv = torch.randn(100, 2, d, generator=g).to(dev).to(torch.bfloat16)
    lse = torch.empty(100, 8, device=dev)
    out = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], 200, 16, key_scales=cache.ks,
                     value_scales=cache.vs, lse=lse, fresh=(fk, fv) if fresh else None, flash="cuda", splits=1)
    keys, values = cache.rows(0, 200 if fresh else 300)
    if fresh:
        keys, values = torch.cat([keys, fk.double()]), torch.cat([values, fv.double()])
    for t in (0, 37, 99):
        seen = torch.arange(300, device=dev) <= 200 + t
        want, want_lse = reference(q.double()[t], keys, values, seen, d ** -0.5)
        torch.testing.assert_close(out[t].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[t].double(), want_lse, atol=1e-3, rtol=1e-4)
    if not fresh:   # one range a token: a token's bits do not follow the chunk's length (cuda_prompt's promise)
        part = pk.prefill(q[:37], cache.k, cache.v, "nvfp4", cache.tables[0], 200, 16, key_scales=cache.ks,
                          value_scales=cache.vs, flash="cuda", splits=1)
        assert torch.equal(part, out[:37])


@pytest.mark.kernels_ci
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("length,tokens", [(300, 100), (37, 37), (529, 16), (1000, 257)])
@pytest.mark.parametrize("fresh", [False, True])
def test_decoded_prompt_chunks_have_the_nvfp4_tiles_bits(d, length, tokens, fresh):
    # A prompt chunk over nvfp4 pages decodes the rows it reads once (decode_nvfp4: e2m1 x e4m3 in the queries' type,
    # the scales as stored) and runs the tile over them as kind "nvfp4:decoded": the operands and factors the tile's
    # nvfp4 form builds block by block, so the same bits, at page boundaries and past them, with fresh rows and without.
    cache = Cache(2, d, d, 16, [length])
    g = torch.Generator().manual_seed(length + tokens)
    q = torch.randn(tokens, 8, d, generator=g).to(dev).to(torch.bfloat16)
    start = length - tokens
    kw = dict(key_scales=cache.ks, value_scales=cache.vs, flash="cuda", splits=1)
    if fresh:
        fk = torch.randn(tokens, 2, d, generator=g).to(dev).to(torch.bfloat16)
        fv = torch.randn(tokens, 2, d, generator=g).to(dev).to(torch.bfloat16)
        kw["fresh"] = (fk, fv)
    lse_a, lse_b = torch.empty(tokens, 8, device=dev), torch.empty(tokens, 8, device=dev)
    tile = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], start, 16, decoded=False, lse=lse_a, **kw)
    decoded = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], start, 16, lse=lse_b, **kw)
    assert torch.equal(decoded, tile) and torch.equal(lse_b, lse_a)
    buffer = pk.DecodeBuffer(1 << 30)   # reused across calls: the same bits
    for _ in range(2):
        again = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], start, 16, decoded=buffer, **kw)
        assert torch.equal(again, tile)


@pytest.mark.kernels_ci
def test_a_decode_that_does_not_fit_its_buffer_reads_through_the_nvfp4_tile():
    cache = Cache(2, 128, 128, 16, [300])
    q = _q(100, 8, 128, 4).to(torch.bfloat16)
    small = pk.DecodeBuffer(1024)   # far below the 300 positions' 16-bit rows
    assert pk.decode_nvfp4(cache.k, cache.v, cache.ks, cache.vs, cache.tables[0], 16, 300, 128, torch.bfloat16,
                           small) is None
    kw = dict(key_scales=cache.ks, value_scales=cache.vs, flash="cuda", splits=1)
    out = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], 200, 16, decoded=small, **kw)
    assert small.held is None   # nothing allocated
    assert torch.equal(out, pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], 200, 16, decoded=False, **kw))
    keys, values, ks, vs, table = pk.decode_nvfp4(cache.k, cache.v, cache.ks, cache.vs, cache.tables[0], 16, 300, 128,
                                                  torch.bfloat16)
    want_k, want_v = cache.rows(0, 300)   # the host codec's decode times the scales: the same values
    got_k = keys.view(-1, 2, 128)[:300].double() * ks.view(-1, 2)[:300].double()[..., None]
    got_v = values.view(-1, 2, 128)[:300].double() * vs.view(-1, 2)[:300].double()[..., None]
    assert torch.equal(got_k, want_k) and torch.equal(got_v, want_v)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("fresh", [False, True])
def test_a_range_past_the_buffer_reads_in_segments_with_the_nvfp4_forms_bits(d, fresh):
    # Segments of whole blocks (the buffer holds 64 positions here: 5 segments of a 300-position range, the last one
    # partial), each decoded in turn into the one buffer and read as a pass over one range continuing the state the
    # pass before it left: the nvfp4 form's bits, and within float64's tolerance.
    cache = Cache(2, d, d, 16, [300])
    g = torch.Generator().manual_seed(5)
    q = torch.randn(100, 8, d, generator=g).to(dev).to(torch.bfloat16)
    buffer = pk.DecodeBuffer(64 * (2 * 2 * d * 2 + 2 * 2 * 4) + 4096)
    assert buffer.positions(2, d, d, torch.bfloat16, 16) == 64
    kw = dict(key_scales=cache.ks, value_scales=cache.vs, flash="cuda", splits=1, decoded=buffer)
    if fresh:
        fk = torch.randn(100, 2, d, generator=g).to(dev).to(torch.bfloat16)
        fv = torch.randn(100, 2, d, generator=g).to(dev).to(torch.bfloat16)
        kw["fresh"] = (fk, fv)
    lse = torch.empty(100, 8, device=dev)
    out = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], 200, 16, lse=lse, **kw)
    keys, values = cache.rows(0, 200 if fresh else 300)
    if fresh:
        keys, values = torch.cat([keys, fk.double()]), torch.cat([values, fv.double()])
    for t in (0, 37, 99):
        seen = torch.arange(300, device=dev) <= 200 + t
        want, want_lse = reference(q.double()[t], keys, values, seen, d ** -0.5)
        torch.testing.assert_close(out[t].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[t].double(), want_lse, atol=1e-3, rtol=1e-4)
    tile_lse = torch.empty(100, 8, device=dev)
    tile = pk.prefill(q, cache.k, cache.v, "nvfp4", cache.tables[0], 200, 16, lse=tile_lse,
                      **{**kw, "decoded": False})
    assert torch.equal(out, tile) and torch.equal(lse, tile_lse)


@pytest.mark.kernels_ci
def test_the_triton_flash_structures_refuse_nvfp4_pages():
    cache = Cache(2, 128, 128, 16, [64])
    q = _q(1, 8, 128, 1)
    with pytest.raises(ValueError, match="nvfp4"):
        cache.attend(q, [0], [0], [60], 1, flash=True)
    with pytest.raises(ValueError, match="nvfp4"):
        pk.prefill(q.to(torch.bfloat16), cache.k, cache.v, "nvfp4", cache.tables[0], 10, 16,
                   key_scales=cache.ks, value_scales=cache.vs, flash=True)
    with pytest.raises(ValueError, match="int8_qk"):
        pk.prefill(q.to(torch.bfloat16), cache.k, cache.v, "nvfp4", cache.tables[0], 10, 16, key_scales=cache.ks,
                   value_scales=cache.vs, int8_qk=True)


# -- offline compiles: every structure that reads nvfp4, on GPUs without FP4 or FP8 instructions too ------------------
def _compile(kernel, signature, constants, arch, warps=4, stages=2):
    import triton
    from triton.backends.compiler import GPUTarget
    names = kernel.arg_names
    full = {n: signature.get(n, "constexpr") for n in names}
    # A constexpr the test leaves out takes the kernel's own default (PDL 0: no griddepcontrol, which needs sm_90),
    # as a launch that does not name it does.
    defaults = {n: p.default for n, p in inspect.signature(kernel.fn).parameters.items()
                if p.default is not inspect.Parameter.empty and full.get(n) == "constexpr"}
    constants = {**defaults, **{n: v for n, v in constants.items() if n in names}}
    attrs = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(names) if full[n].startswith("*")}
    source = triton.compiler.ASTSource(fn=kernel, signature=full, constexprs=constants, attrs=attrs)
    return triton.compile(source, target=GPUTarget("cuda", arch, 32), options={"num_warps": warps,
                                                                               "num_stages": stages})


POINTERS = {"q_ptr": "*bf16", "k_ptr": "*u8", "v_ptr": "*u8", "kp_ptr": "*u8", "vp_ptr": "*u8", "ks_ptr": "*fp32",
            "vs_ptr": "*fp32", "out_ptr": "*bf16", "fk_ptr": "*bf16", "fv_ptr": "*bf16", "sink_ptr": "*fp32",
            "lse_ptr": "*fp32", "bias_ptr": "*fp32", "po_ptr": "*fp32", "pm_ptr": "*fp32", "pl_ptr": "*fp32",
            "tab_ptr": "*i32", "trow_ptr": "*i32", "start_ptr": "*i32", "count_ptr": "*i32", "first_ptr": "*i64",
            "par_ptr": "*i64", "off_ptr": "*i32", "fshift_ptr": "*i64", "ffirst_ptr": "*i64", "blk_ptr": "*i32",
            "pos_ptr": "*i64", "slot_ptr": "*i64", "map_ptr": "*i32", "meta_ptr": "*i64"}
SCALARS = {"stride_qt", "stride_qh", "stride_ot", "stride_oh", "stride_fk", "stride_fv", "stride_fr", "tab_stride",
           "tab_width", "n_parts", "count_all", "win", "extent", "blk_stride", "n_blocks", "block_size", "T", "pos0",
           "first0", "stride_kt", "stride_kh", "stride_vt", "stride_vh"}
FLOATS = {"sm_scale", "k_mult", "v_mult", "k_div", "v_div"}


def _signature(kernel):
    found = {}
    for n in kernel.arg_names:
        if n in POINTERS:
            found[n] = POINTERS[n]
        elif n in SCALARS:
            found[n] = "i32"
        elif n in FLOATS:
            found[n] = "fp32"
    return found


@pytest.mark.parametrize("arch", [80, 86, 89, 90, 120])
@pytest.mark.parametrize("variant", ["split", "fused-fresh", "tree", "derive", "sparse", "prefill", "prefill-fresh",
                                     "write"])
def test_every_nvfp4_structure_compiles_offline(arch, variant):
    common = {"HQ": 16, "HKV": 2, "G": 8, "D": 128, "DV": 128, "PAGE": 16, "KIND": 4, "HW_FP8": arch >= 89,
              "DC": 64, "COUNTS": True, "OFFSETS": True}
    k = pk._kernels
    if variant == "write":
        _compile(k._write_kernel, _signature(k._write_kernel), {"HKV": 2, "D": 128, "DV": 64, "BD": 128, "KIND": 4},
                 arch, warps=1, stages=1)
        return
    if variant in ("prefill", "prefill-fresh"):
        constants = {**common, "BLOCK_M": 64, "BLOCK_N": 32, "INT8_QK": False, "LSE": True, "POS_T": True,
                     "FRESH": variant == "prefill-fresh", "FIRST_T": True, "SINKS": False, "DERIVE": False,
                     "DW": False, "ROT": 0, "RAGGED": False}
        _compile(k._prefill_kernel, _signature(k._prefill_kernel), constants, arch)
        return
    if variant == "sparse":
        constants = {**common, "COLS": 4, "BLOCK_M": 16, "PIECE": 64, "TREE": False}
        _compile(k._sparse_kernel, _signature(k._sparse_kernel), constants, arch)
        return
    constants = {**common, "COLS": 8, "CPT": 4, "BLOCK_M": 32, "PIECE": pk.piece_size(128, 128, "nvfp4"),
                 "TREE": variant == "tree", "FUSED": variant == "fused-fresh", "LSE": variant == "fused-fresh",
                 "FRESH": variant == "fused-fresh", "DVP": 128, "SINKS": False, "BIAS": False,
                 "DERIVE": variant == "derive", "DW": variant == "derive", "ROT": 64 if variant == "derive" else 0}
    _compile(k._window_kernel, _signature(k._window_kernel), constants, arch, warps=2, stages=1)
