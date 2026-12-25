"""mma-rows' INT4 weights with a zero point a group (int4_zp: AWQ and GPTQ in crit's rows) against an FP64 reference
of their values (code - zero) * scale, with and without splits of K; each row's bits the same alone, among up to 63
others and in every configuration of mm_rows; the prompt tile (mm_prompt) the row tile's bits; graph capture. The
two-part decode (hi + lo, one MMA each) makes every product exact, so the bound is the other formats' FP32 accumulation
bound."""
import pytest
import torch

from crit_kernels import build as kbuild
from test_mma_rows import activations, configurations, configured, dev, mr, same, steps_of, sums


def int4_matrix(n, k, group, seed=5):
    """(codes [N][K / 2], FP16 scales, uint8 zeros 0..16 [N][K / group]) and the values in FP64 [N][K]."""
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    scales = ((torch.rand(n, k // group, generator=g) + 0.5) / 64).half()
    zeros = torch.randint(0, 17, (n, k // group), generator=g, dtype=torch.uint8)
    q = torch.stack(((codes & 15).long(), (codes >> 4).long()), -1).reshape(n, k).double()
    values = (q - zeros.double().repeat_interleave(group, 1)) * scales.double().repeat_interleave(group, 1)
    return (codes.to(dev), scales.to(dev), zeros.to(dev)), values


def rows_of(module, x, stored, group, splits=1, dtype=torch.float32, out=None):
    codes, scales, zeros = stored
    out = torch.empty(x.shape[0], codes.shape[0], dtype=dtype, device=dev) if out is None else out
    return module.mm_rows(x, codes, out, "int4_zp", scales, splits=splits, zeros=zeros, group=group,
                          **sums(*out.shape, splits))


def prompt(module, x, stored, group, splits, **parts):
    codes, scales, zeros = stored
    out = torch.empty(x.shape[0], codes.shape[0], dtype=torch.float32, device=dev)
    return module.mm_prompt(x, codes, out, "int4_zp", scales, splits=splits, zeros=zeros, group=group, **parts)


def in_parts():
    return {"partial": torch.empty(1 << 22, dtype=torch.float32, device=dev),
            "counters": torch.zeros(1 << 14, dtype=torch.int32, device=dev)}


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("shape", [(96, 256), (1000, 5120), (130, 2048), (300, 1152)])
def test_int4_rows_multiply_by_the_exact_values_and_keep_their_bits(shape, group):
    n, k = shape
    stored, values = int4_matrix(n, k, group)
    x = activations(64, k)
    exact = x.double().cpu() @ values.t()
    magnitude = x.double().cpu().abs() @ values.abs().t()
    for splits in sorted({1, min(3, steps_of("int4_zp", "bf16", k)), mr.order_splits(n, k, "int4_zp")}):
        full = rows_of(mr, x, stored, group, splits)
        assert bool(((full.double().cpu() - exact).abs() <= magnitude * 2e-5).all()), splits
        for index in configurations("bf16"):
            with configured("bf16", index) as module:
                for rows in (1, 2, 5, 8, 9, 16, 33, 63):
                    assert same(rows_of(module, x[:rows].clone(), stored, group, splits), full[:rows]), (splits, index, rows)
        assert same(prompt(mr, x, stored, group, splits), full), splits
        assert same(prompt(mr, x, stored, group, splits, **in_parts()), full), splits   # a tile's splits in several CTAs


def test_the_prompt_tiles_row_groups_give_the_row_tiles_bits():
    # PR 1 and 2 (16-row groups a warp: two read each B fragment once for both, loading weights at the step), in
    # one build; the hi and lo MMAs of each group in the row tile's order.
    built = kbuild.load("mma-rows", configs={"prompt-tile": [{"PR": 1}, {"PR": 2}, {"PR": 2, "PW": 4}]})
    n, k, group = 520, 2048, 128
    stored, _ = int4_matrix(n, k, group, seed=11)
    x = activations(200, k, seed=12)
    for splits in (1, 3):
        want = torch.cat([rows_of(mr, x[i:i + 16], stored, group, splits) for i in range(0, 200, 16)])
        for index in range(1, 4):
            kbuild.select(built, "prompt-tile", index)
            assert same(prompt(built, x, stored, group, splits, **in_parts()), want), (index, splits)
    kbuild.select(built, "prompt-tile", -1)


def test_int4_calls_capture_and_refuse_what_they_cannot_read():
    n, k, group = 512, 1024, 128
    stored, _ = int4_matrix(n, k, group, seed=3)
    x = activations(4, k)
    out = torch.empty(4, n, dtype=torch.bfloat16, device=dev)
    want = rows_of(mr, x, stored, group, 2, out=out).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows_of(mr, x, stored, group, 2, out=out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert same(out, want)
    for bad, zeros in ((96, stored[2]), (0, stored[2]), (group, None)):
        with pytest.raises(RuntimeError):
            rows_of(mr, x, (*stored[:2], zeros), bad)
