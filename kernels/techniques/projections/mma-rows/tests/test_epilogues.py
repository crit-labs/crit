"""mm_rows' epilogues: a function of the products (silu_gates, stream_sum) finished in the products' launch has the bits of
fused-norms' kernel after the plain call, for every weight format and instruction, row count, split of K and
configuration of the tile, for rows the caller quantized, on every BF16 product, and in a captured graph."""
import pytest
import torch

from crit_kernels import build as kbuild
from test_mma_rows import (CODES, KINDS, activations, call, configurations, configured, dev, matrix, mr, quantized_rows,
                           same, scratch, steps_of)

fused_norms = kbuild.load("fused-norms")
ROWS = (1, 2, 5, 8, 9, 16, 17, 40, 64)


def splits_of(kind, k):
    return sorted({min(s, steps_of(kind[0], kind[1], k)) for s in (1, 3, 8)})


def silu_gates(x, stored, kind, rank, divisor, scale, **how):
    m, n = x.shape[0], stored[0].shape[0]
    gates = torch.empty(m, n - rank, device=dev) if rank < n else None
    out = torch.empty(m, rank, dtype=torch.bfloat16, device=dev)
    return call(x, stored, *kind, out=out, epilogue=("silu_gates", rank, divisor, scale, gates), **how), gates


def stream_sum(x, stored, kind, streams, act, scale, **how):
    out = torch.empty(x.shape[0], streams.shape[2], dtype=torch.bfloat16, device=dev)
    return call(x, stored, *kind, out=out, epilogue=("stream_sum", streams, fused_norms.STREAM_GATES[act], scale), **how)


@pytest.mark.parametrize("kind", KINDS)
def test_silu_gates_have_the_separate_kernels_bits(kind):
    for n, k in ((272, 1024), (65, 1152), (96, 2048)):
        stored, _ = matrix(kind[0], n, k, kind[2])
        rows = activations(64, k)
        for index in configurations(kind[1]):
            with configured(kind[1], index) as module:
                for m in ROWS:
                    for splits in splits_of(kind, k):
                        how = {"splits": splits, "module": module}
                        plain = call(rows[:m], stored, *kind, dtype=torch.bfloat16, **how)
                        for rank, divisor, scale in ((n - 16, 64.0, 1.0), (n, 3.0, 2.0), (1, 0.37, 1.7)):
                            want = fused_norms.silu_gates(plain, rank, divisor, scale)
                            got = silu_gates(rows[:m], stored, kind, rank, divisor, scale, **how)
                            assert same(got[0], want[0]), (n, k, index, m, splits, rank)
                            assert got[1] is None and want[1] is None or same(got[1], want[1]), (n, k, index, m, splits, rank)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("parts", mr.STREAM_PARTS)
def test_stream_sums_have_the_separate_kernels_bits(kind, parts):
    for width, k in ((256, 1024), (72, 1152), (512, 512)):
        stored, _ = matrix(kind[0], width * parts, k, kind[2])
        rows = activations(64, k)
        streams = torch.randn(64, parts, width, device=dev, generator=torch.Generator(dev).manual_seed(3)).to(torch.bfloat16)
        apart = torch.zeros(64, parts + 1, width + 8, dtype=torch.bfloat16, device=dev)   # rows with room between them
        apart[:, :parts, :width] = streams
        for index in configurations(kind[1]):
            with configured(kind[1], index) as module:
                for m in ROWS:
                    for splits in splits_of(kind, k):
                        how = {"splits": splits, "module": module}
                        plain = call(rows[:m], stored, *kind, dtype=torch.bfloat16, **how).view(m, parts, width)
                        for source, act, scale in ((streams[:m], "sigmoid", 1.0 / parts),
                                                   (apart[:m, :parts, :width], "silu", 1.0)):
                            want = fused_norms.stream_sum(source, plain, act, scale)
                            got = stream_sum(rows[:m], stored, kind, source, act, scale, **how)
                            assert same(got, want), (width, k, index, m, splits, act)


def every_value(tokens=16, rows=4096):
    """A BF16 matrix and rows whose products are every one of the 65,536 BF16 values, each once: row t takes one column
    of the matrix, one hot."""
    values = torch.arange(1 << 16, device=dev, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    k = 256
    w = torch.zeros(rows, k, dtype=torch.bfloat16, device=dev)
    w[:, :tokens] = torch.nan_to_num(values, 0.0, 0.0, 0.0).view(tokens, rows).t()
    x = torch.zeros(tokens, k, dtype=torch.bfloat16, device=dev)
    x[torch.arange(tokens), torch.arange(tokens)] = 1.0
    return x, (w, None, None)


def test_the_functions_have_the_separate_kernels_bits_on_every_bf16_product():
    x, stored = every_value()
    kind = ("bf16", "bf16", False)
    plain = call(x, stored, *kind, dtype=torch.bfloat16)
    finite = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    assert torch.equal(plain.float().sort(dim=1).values.flatten().sort().values.cpu(),
                       torch.nan_to_num(finite, 0.0, 0.0, 0.0).float().sort().values)
    for divisor in (1.0, 64.0, 0.3, 7.7, 1e-3, 1e4):
        for rank in (4096, 1):
            want = fused_norms.silu_gates(plain, rank, divisor, 1.3)
            got = silu_gates(x, stored, kind, rank, divisor, 1.3)
            assert same(got[0], want[0]) and (want[1] is None or same(got[1], want[1])), (divisor, rank)
    streams = torch.randn(16, 4, 1024, device=dev, generator=torch.Generator(dev).manual_seed(5)).to(torch.bfloat16)
    for act in fused_norms.STREAM_GATES:
        want = fused_norms.stream_sum(streams, plain.view(16, 4, 1024), act, 0.25)
        assert same(stream_sum(x, stored, kind, streams, act, 0.25), want), act


@pytest.mark.parametrize("kind", [("bf16", "bf16", False), ("fp8", "fp8_rows", False)] + CODES)
def test_captured_epilogues_replay_the_eager_bits(kind):
    parts, width, k = 2, 128, 1024
    stored, _ = matrix(kind[0], parts * width, k, kind[2])
    streams = torch.randn(9, parts, width, device=dev).to(torch.bfloat16)
    for index in configurations(kind[1]):
        with configured(kind[1], index) as module:
            for m, splits in ((1, 1), (3, 2), (8, 1), (9, 2)):
                static, space = activations(m, k), scratch(m, k, kind[1])
                summed = torch.empty(m, width, dtype=torch.bfloat16, device=dev)
                silu, gates = torch.empty(m, 200, dtype=torch.bfloat16, device=dev), torch.empty(m, 56, device=dev)

                def both(x):
                    for out, epilogue in ((summed, ("stream_sum", streams[:m], 3, 0.5)),
                                          (silu, ("silu_gates", 200, 64.0, 1.0, gates))):
                        call(x, stored, *kind, splits=splits, out=out, space=space, module=module, epilogue=epilogue)
                both(static)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    both(static)
                for seed in (31, 32):
                    fresh = activations(m, k, seed=seed)
                    static.copy_(fresh)
                    graph.replay()
                    torch.cuda.synchronize()
                    got = [t.clone() for t in (summed, silu, gates)]
                    both(fresh)
                    assert all(same(a, b) for a, b in zip(got, (summed, silu, gates))), (index, m, splits)


@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind[1] in mr.QUANTIZED])
def test_quantized_rows_and_their_scales_take_the_epilogues(kind):
    stored, _ = matrix("fp8", 256, 1024)
    x = activations(5, 1024) * 2
    rows, scale = quantized_rows(x, kind[1])
    want = silu_gates(x, stored, kind, 240, 64.0, 1.0)
    got = silu_gates(rows, stored, kind, 240, 64.0, 1.0, act_scale=scale)
    assert same(got[0], want[0]) and same(got[1], want[1])


def test_an_epilogue_refuses_what_it_cannot_finish():
    stored, _ = matrix("bf16", 96, 256)
    x, kind = activations(2, 256), ("bf16", "bf16", False)
    out = torch.empty(2, 48, dtype=torch.bfloat16, device=dev)
    streams = torch.zeros(2, 2, 48, dtype=torch.bfloat16, device=dev)
    for refusal, out, epilogue in (
            ("2 or 4 streams", out, ("stream_sum", streams[:, :1].expand(2, 3, 48), 3, 1.0)),
            ("streams are BF16", out, ("stream_sum", streams[:, :, :40], 3, 1.0)),
            ("BF16 rows", out.float(), ("stream_sum", streams, 3, 1.0)),
            ("gates", out, ("silu_gates", 48, 1.0, 1.0, None))):
        with pytest.raises(RuntimeError, match=refusal):
            call(x, stored, *kind, out=out, epilogue=epilogue)
    with pytest.raises(ValueError, match="silu_gates, stream_sum"):
        call(x, stored, *kind, out=out, epilogue=("softplus_decay",))
