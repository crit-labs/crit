"""Heads wider than 256: a 512-wide head (DeepSeek-V4's single K=V head) through the split launch and merge, the fused
launch, block lists and the Triton prompt chunk (prefill, prefill_rows), every page kind the split launch reads, against
a float64 reference, with sliding windows, sinks and log-sum-exps; a fused launch keeps its split launch's bits; the
widths head_chunk takes, and the CUDA and flash structures still refusing them."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_paged_kv_attention import Cache, _q, dev, pk  # noqa: E402
from test_sinks import reference, sinks_for  # noqa: E402

D = 512


def test_head_chunk_takes_powers_of_two_to_512_within_four_chunks():
    assert pk.MAX_WIDTH == 512
    assert [pk.head_chunk(d, d) for d in (16, 32, 64, 128, 256, 512)] == [16, 32, 64, 64, 64, 128]
    assert pk.head_chunk(64, 256) == 64 and pk.head_chunk(128, 512) == 128 and pk.head_chunk(256, 512) == 128
    for d, dv in ((1024, 1024), (96, 96), (8, 8), (16, 256), (64, 512), (512, 64)):
        assert pk.head_chunk(d, dv) == 0, (d, dv)


def seen(n, position, window):
    at = torch.arange(n, device=dev)
    return (at <= position) & ((at > position - window) if window else True)


@pytest.mark.parametrize("kind", ["bf16", "fp8", "fp8:row", "int8"])
@pytest.mark.parametrize("fused", [False, True])
def test_windows_of_512_wide_heads_match_float64_attention(kind, fused):
    hq, hkv = 16, 1
    cache = Cache(kind, hkv, D, D, 16, [300, 70, 1, 2100])
    rows, starts, firsts, counts = [0, 1, 2, 3], [0, 5, 10, 15], [295, 60, 0, 2000], [5, 5, 1, 4]
    q = _q(20, hq, D, 3)
    qd = q.to(torch.bfloat16).double()
    sinks = sinks_for(hq)
    for window, s in ((0, None), (128, sinks), (7, None)):
        lse = torch.empty(20, hq, device=dev)
        out = cache.attend(q, rows, starts, firsts, 5, lse=lse, sliding=window, sinks=s, fused=fused,
                           counts=torch.tensor(counts, dtype=torch.int32, device=dev))
        for r, start, first, count in zip(rows, starts, firsts, counts):
            keys, values = cache.rows(r, first + count)
            for c in range(count):
                mask = seen(first + count, first + c, window)
                sink = s if s is not None else torch.full((hq,), float("-inf"), device=dev)
                want, want_lse = reference(qd[start + c], keys, values, mask, D ** -0.5, sink)
                torch.testing.assert_close(out[start + c].double(), want, atol=8e-3, rtol=2e-2)
                torch.testing.assert_close(lse[start + c].double(), want_lse, atol=2e-3, rtol=1e-4)


def test_a_fused_launch_keeps_the_split_launchs_bits_at_512():
    hq, hkv = 64, 1     # DeepSeek-V4's attention: 64 query heads over one K=V head of 512
    cache = Cache("bf16", hkv, D, D, 16, [1200], seed=2)
    q = _q(64, hq, D, 5)
    args = ([0], [0], [1100], 64)
    for window in (0, 128):
        lse_split, lse_fused = torch.empty(64, hq, device=dev), torch.empty(64, hq, device=dev)
        split = cache.attend(q, *args, lse=lse_split, sliding=window)
        fused = cache.attend(q, *args, lse=lse_fused, sliding=window, fused=True)
        assert torch.equal(split, fused) and torch.equal(lse_split, lse_fused), window
        for vsplit in (1, 2):   # fewer programs over the value columns: the same bits
            assert torch.equal(cache.attend(q, *args, sliding=window, fused=True, vsplit=vsplit), fused)


def test_block_lists_read_512_wide_heads():
    hq, hkv, bs = 8, 1, 16
    cache = Cache("bf16", hkv, D, D, 16, [400])
    q = _q(3, hq, D, 6)
    # the third token lists only a block past its own position: it sees nothing (a zero row)
    blocks = torch.tensor([[0, 5, 12, -1], [1, 2, 3, 24], [24, -1, -1, -1]], dtype=torch.int32, device=dev)
    out = cache.attend(q, [0], [0], [380], 3, blocks=blocks, block_size=bs)
    keys, values = cache.rows(0, 383)
    qd = q.to(torch.bfloat16).double()
    assert bool((out[2] == 0).all())
    for c in range(2):
        at = torch.arange(383, device=dev)
        listed = torch.zeros(383, dtype=torch.bool, device=dev)
        for b in blocks[c].tolist():
            if b >= 0:
                listed |= (at // bs) == b
        want, _ = reference(qd[c], keys, values, listed & (at <= 380 + c), D ** -0.5,
                            torch.full((hq,), float("-inf"), device=dev))
        torch.testing.assert_close(out[c].double(), want, atol=8e-3, rtol=2e-2)


@pytest.mark.parametrize("kind", ["bf16", "fp8:row", "int8"])
def test_prompt_chunks_of_512_wide_heads_match_float64_attention(kind):
    hq, hkv = 16, 1
    cache = Cache(kind, hkv, D, D, 16, [300, 260])
    q = _q(100, hq, D, 4)
    qd = q.to(torch.bfloat16).double()
    sinks = sinks_for(hq)
    for window, s in ((0, None), (128, sinks)):
        lse = torch.empty(100, hq, device=dev)
        out = pk.prefill(q.to(torch.bfloat16), cache.k, cache.v, kind, cache.tables[0], 200, 16, key_scales=cache.ks,
                         value_scales=cache.vs, multipliers=cache.multipliers, lse=lse, sliding=window, sinks=s)
        keys, values = cache.rows(0, 300)
        sink = s if s is not None else torch.full((hq,), float("-inf"), device=dev)
        for t in (0, 37, 99):
            want, want_lse = reference(qd[t], keys, values, seen(300, 200 + t, window), D ** -0.5, sink)
            torch.testing.assert_close(out[t].double(), want, atol=8e-3, rtol=2e-2)
            torch.testing.assert_close(lse[t].double(), want_lse, atol=1e-3, rtol=1e-4)
        # several sequences' chunks in one launch: each token the bits prefill gives it alone
        rows = torch.cat([q[:40], q[:60]]).to(torch.bfloat16)
        both = pk.prefill_rows(rows, cache.k, cache.v, kind, cache.tables, [0, 40], [40, 60], [200, 200], 16,
                               key_scales=cache.ks, value_scales=cache.vs, multipliers=cache.multipliers,
                               sliding=window, sinks=s)
        for table, start, count in ((cache.tables[0], 0, 40), (cache.tables[1], 40, 60)):
            alone = pk.prefill(q[:count].to(torch.bfloat16), cache.k, cache.v, kind, table, 200, 16,
                               key_scales=cache.ks, value_scales=cache.vs, multipliers=cache.multipliers,
                               sliding=window, sinks=s)
            assert torch.equal(both[start:start + count], alone), (window, start)


@pytest.mark.parametrize("kind", ["bf16", "fp8:row", "int8"])
@pytest.mark.parametrize("d,flash", [(512, False), (128, False), (128, "cuda")])
def test_a_visible_prompt_chunk_sees_itself_whole_and_a_window_before_it(kind, d, flash):
    """prefill(..., visible=True): every token of the chunk sees the whole chunk (its rows fresh) and the positions
    before it, the last window - 1 of them under a sliding window."""
    hq, hkv, T, at = 8, 2, 100, 200
    cache = Cache(kind, hkv, d, d, 16, [300])
    q = _q(T, hq, d, 4).to(torch.bfloat16)
    g = torch.Generator().manual_seed(9)
    fk, fv = (torch.randn(T, hkv, d, generator=g).to(dev).to(torch.bfloat16) for _ in range(2))
    keys, values = cache.rows(0, at + T)
    keys, values = torch.cat([keys[:at], fk.double()]), torch.cat([values[:at], fv.double()])
    for window in (0, 64):
        out = pk.prefill(q, cache.k, cache.v, kind, cache.tables[0], at, 16, key_scales=cache.ks, value_scales=cache.vs,
                         multipliers=cache.multipliers, sliding=window, fresh=(fk, fv), visible=True, flash=flash,
                         **({"splits": 1} if flash else {}))
        before = torch.arange(at + T, device=dev) >= (at - window + 1 if window else 0)
        for t in (0, 37, T - 1):
            want, _ = reference(q[t].double(), keys, values, before, d ** -0.5,
                                torch.full((hq,), float("-inf"), device=dev))
            torch.testing.assert_close(out[t].double(), want, atol=8e-3, rtol=2e-2)
    with pytest.raises(ValueError, match="visible"):
        pk.prefill(q, cache.k, cache.v, kind, cache.tables[0], at, 16, key_scales=cache.ks, value_scales=cache.vs,
                   multipliers=cache.multipliers, visible=True)


def test_the_cuda_and_flash_structures_still_refuse_512():
    cache = Cache("bf16", 1, D, D, 16, [40])
    q = _q(2, 8, D, 1)
    assert not pk.cuda_prompt(D, D, torch.bfloat16, "bf16", torch.device(dev))
    for flash in (True, "cuda"):
        with pytest.raises(ValueError):
            cache.attend(q, [0], [0], [30], 2, flash=flash)
