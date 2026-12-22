"""prefill_blocks: a prompt chunk whose tokens each see their listed KV blocks, read through the union of a tile's lists
(cuda_window.cu's L variant, crit_cw_union), against a float64 reference, the same bits at every call and in a CUDA
graph replayed at another position, padding that reads nothing, and the merged lists themselves."""
import math

import pytest
import torch

from crit_kernels.build import load, select  # noqa: F401 - the build's package loader
from test_paged_kv_attention import Cache, _q, dev, reference

pk = load("paged-kv-attention")
LAYOUTS = [(8, 2, 128), (16, 2, 256), (8, 8, 64)]   # 4, 8 and 1 query heads a KV head: 16, 8 and 64 tokens a tile


def _lists(tokens, first, block_size, k, seed, spread=6):
    """Each token's blocks as an indexer picks them: up to k - 1 of the complete ones before it, mostly the ones its
    neighbours pick, and its own; ascending, then -1."""
    g = torch.Generator().manual_seed(seed)
    score = torch.rand((first + tokens) // block_size + 1, generator=g)
    out = torch.full((tokens, k), -1, dtype=torch.int32)
    for t in range(tokens):
        own = (first + t) // block_size
        near = score[:own] + torch.rand(own, generator=g) / spread
        chosen = torch.cat([near.topk(min(k - 1, own)).indices.sort().values, torch.tensor([own])])
        out[t, :chosen.numel()] = chosen.to(torch.int32)
    return out.to(dev)


def _call(cache, q, first, blocks, block_size, **kw):
    q = q.to(torch.float16 if cache.kind == "fp16" else torch.bfloat16)
    return pk.prefill_blocks(q, cache.k, cache.v, cache.kind, cache.tables[0], first, cache.page, blocks, block_size,
                             key_scales=cache.ks, value_scales=cache.vs, multipliers=cache.multipliers, **kw)


def _check(cache, q, first, blocks, block_size, out, lse, tokens):
    keys, values = cache.rows(0, first + q.shape[0])
    qd = q.to(torch.float16 if cache.kind == "fp16" else torch.bfloat16).double()
    n = torch.arange(first + q.shape[0], device=dev)
    for t in tokens:
        listed = blocks[t][blocks[t] >= 0].long()
        seen = (n // block_size)[:, None].eq(listed[None, :]).any(1) & (n <= first + t)
        want, want_lse = reference(qd[t], keys, values, seen, q.shape[-1] ** -0.5)
        torch.testing.assert_close(out[t].double(), want, atol=8e-3, rtol=2e-2)
        torch.testing.assert_close(lse[t].double(), want_lse, atol=1e-3, rtol=1e-4)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("kind", ["bf16", "fp16", "fp8", "fp8:row", "int8"])
@pytest.mark.parametrize("hq,hkv,d", LAYOUTS)
@pytest.mark.parametrize("block_size", [4, 48])
def test_a_token_sees_its_own_blocks_through_the_tiles_union(kind, hq, hkv, d, block_size):
    T, first = 75, 1210
    cache = Cache(kind, hkv, d, d, 16, [first + T])
    blocks = _lists(T, first, block_size, 1 + (first // block_size) // 3, 5)
    q, lse = _q(T, hq, d, 7), torch.empty(T, hq, device=dev)
    out = _call(cache, q, first, blocks, block_size, lse=lse)
    _check(cache, q, first, blocks, block_size, out, lse, (0, 1, 7, 8, 40, 63, 64, 74))
    again = _call(cache, q, first, blocks, block_size)
    assert torch.equal(out, again)


@pytest.mark.kernels_ci
def test_the_merged_lists_are_every_columns_blocks_once_in_order():
    # Lists far apart (several spans of ids, empty ones between), equal ones, one without a block.
    columns, k, tokens = 8, 100, 21
    lib = pk._blocks_plan("fp8:row", 256, 16, 2, 16, torch.bfloat16, dev)[0]
    g = torch.Generator().manual_seed(3)
    lists = [sorted(torch.randperm(60000, generator=g)[:n].tolist()) for n in range(80, 80 + tokens)]
    lists[3], lists[4] = [], lists[5]
    lists[6] = list(range(4000, 4000 + k))
    blocks = torch.full((tokens, k), -1, dtype=torch.int32)
    for t, found in enumerate(lists):
        blocks[t, :len(found)] = torch.tensor(found, dtype=torch.int32)
    blocks = blocks.to(dev)
    tiles, cap, need = pk.blocks_workspace(tokens, k, columns, 1 << 18, 4)
    assert (tiles, cap, need) == (3, 800, 3 * (12 * 800 + 8))
    n = torch.zeros(tiles, dtype=torch.int32, device=dev)
    ids = torch.zeros(tiles, cap, dtype=torch.int32, device=dev)
    members = torch.zeros(tiles, cap, dtype=torch.int64, device=dev)
    for live in (tokens, 13):
        count = torch.tensor([live], dtype=torch.int64, device=dev)
        assert lib.crit_cw_union(blocks.data_ptr(), k, count.data_ptr(), n.data_ptr(), ids.data_ptr(),
                                 members.data_ptr(), tokens, k, columns, cap,
                                 torch.cuda.current_stream().cuda_stream) == 0
        for tile in range(tiles):
            own = {c: set(lists[tile * columns + c]) for c in range(columns) if tile * columns + c < live}
            want = sorted(set().union(*own.values()) if own else set())
            assert ids[tile, :int(n[tile])].tolist() == want
            for block, found in zip(want, members[tile].tolist()):
                assert found == sum(1 << c for c, blocks_of in own.items() if block in blocks_of)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("kind", ["bf16", "fp8:row"])
def test_a_captured_padded_chunk_replays_at_any_position(kind):
    hq, hkv, d, bucket, block_size = 16, 2, 256, 64, 4
    cache = Cache(kind, hkv, d, d, 16, [3000])
    position = torch.tensor([500], dtype=torch.int64, device=dev)
    live = torch.tensor([bucket], dtype=torch.int64, device=dev)
    q, blocks = _q(bucket, hq, d, 2).to(torch.bfloat16), _lists(bucket, 500, block_size, 65, 1)
    out, lse = torch.empty_like(q), torch.empty(bucket, hq, device=dev)
    need = pk.prefill_blocks_bytes(bucket, 65, hq, hkv, kind, d, 16, torch.bfloat16, dev, cache.tables.shape[1] * 16,
                                   block_size)
    workspace = torch.empty(need, dtype=torch.uint8, device=dev)
    kw = dict(out=out, lse=lse, live=live, workspace=workspace)
    _call(cache, q, position, blocks, block_size, **kw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(cache, q, position, blocks, block_size, **kw)
    for first, count, seed in ((2900, 64, 4), (1700, 41, 5), (12, 9, 6)):
        q.copy_(_q(bucket, hq, d, seed))
        blocks.copy_(_lists(bucket, first, block_size, 65, seed))
        position.fill_(first), live.fill_(count)
        out.fill_(float("nan"))
        graph.replay()
        _check(cache, q[:count], first, blocks, block_size, out, lse, range(0, count, 5))
        assert bool((out[count:] == 0).all())   # the padding reads nothing
        alone = _call(cache, q[:count], first, blocks[:count], block_size)
        assert torch.equal(out[:count], alone)


@pytest.mark.kernels_ci
def test_a_tokens_bits_do_not_follow_the_chunks_length_under_a_tuning_by_rows(monkeypatch):
    # An engine's tuning picks a structure's knobs by the call's rows: a short chunk in blocks of 16 positions, longer ones
    # in 32, would sum a token's scores otherwise as its prompt grows.
    real, asked = pk._cuda_plan, []

    def tuned(lib, structure, hq, hkv, page, rows, *a, **kw):
        asked.append(rows)
        entry, warps, stages, block, *rest = real(lib, structure, hq, hkv, page, rows, *a, **kw)
        return (entry, warps, stages, 16 if rows <= 256 else block, *rest)
    monkeypatch.setattr(pk, "_cuda_plan", tuned)
    T, first = 600, 40
    cache = Cache("fp8:row", 2, 256, 256, 16, [first + T])
    q, blocks = _q(T, 16, 256, 3), _lists(T, first, 4, 65, 9)
    whole = _call(cache, q, first, blocks, 4)
    for tokens in (1, 8, 60, 127, 128, 300):
        assert torch.equal(_call(cache, q[:tokens], first, blocks[:tokens], 4)[:tokens // 8 * 8], whole[:tokens // 8 * 8]), tokens
    assert set(asked) == {pk.BLOCKS_ROWS}


@pytest.mark.kernels_ci
def test_what_it_does_not_take_is_refused():
    assert pk.shares_blocks("fp8:row", 256, 256, 16, 2, 16, torch.bfloat16, dev)
    assert not pk.shares_blocks("fp8:row", 256, 128, 16, 2, 16, torch.bfloat16, dev)   # another value width
    assert not pk.shares_blocks("bf16", 32, 32, 8, 2, 16, torch.bfloat16, dev)
    assert not pk.shares_blocks("bf16", 128, 128, 24, 2, 16, torch.bfloat16, dev)       # 12 heads: no whole columns
    cache = Cache("bf16", 2, 128, 128, 16, [100])
    q = _q(4, 8, 128, 1)
    blocks = _lists(4, 90, 4, 8, 1)
    with pytest.raises(ValueError, match="int32"):
        _call(cache, q, 90, blocks.long(), 4)
    with pytest.raises(ValueError, match="bytes"):
        _call(cache, q, 90, blocks, 4, workspace=torch.empty(8, dtype=torch.uint8, device=dev))
    assert math.isclose(float(_call(cache, q, 90, torch.full_like(blocks, -1), 4).abs().sum()), 0.0)
