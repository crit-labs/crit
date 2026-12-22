"""quantize="fp8_rows": the row functions' rows also as the projections' FP8 row quantizer gives them (mma-rows
quantize_fp8_rows), written by the launch that makes the rows: the values and scales bit for bit, and the rows
themselves the bits of the call without quantize, for norms (rows, a token's streams or heads as one row, with a
residual, a gate, the streams' add), gated products and stream sums, at row counts across a program's rows. Built for
this GPU by crit_kernels.build; the quantizer's kernel too."""
import pytest
import torch

from crit_kernels.build import load

fn = load("fused-norms")
dev = torch.device("cuda")
BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def mma():
    try:
        return load("mma-rows")
    except Exception as error:  # noqa: BLE001 - no toolkit or an architecture it does not cover
        pytest.skip(f"mma-rows does not build here: {error}")


def rand(seed, *shape, scale=1.0, dtype=BF16):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(dev, dtype)


def bits(t):
    return t.view(torch.int32) if t.dtype == torch.float32 else t.view(torch.int16)


def check(mma, plain, found, carries=True, form="fp8_rows"):
    """found (the call with quantize) has plain's bits and carries its token rows as the quantizer gives them; or
    nothing (carries False: a token's rows over several programs of the rows kernel are left to the pre-pass)."""
    assert torch.equal(bits(found), bits(plain))
    if not carries:
        assert getattr(found, "quantized", None) is None
        return
    rows = plain.reshape(plain.shape[0], -1).contiguous()
    codes = torch.empty(rows.shape, dtype=torch.uint8, device=dev)
    scale = torch.empty(rows.shape[0], dtype=torch.float32, device=dev)
    mma.quantize_fp8_rows(rows, codes, scale)
    values, got = found.quantized[form]
    if form == "fp8_codes":
        assert values.dtype == torch.uint8
        values = values.view(torch.float8_e4m3fn).to(BF16)
    assert values.dtype == BF16 and values.shape == rows.shape and got.shape == scale.shape
    assert torch.equal(bits(got), bits(scale))
    finite = ~torch.isnan(scale)   # a row with a NaN: a NaN scale, whatever its values
    assert torch.equal(bits(values[finite]), bits(codes.view(torch.float8_e4m3fn).to(BF16)[finite]))


def specials(x):
    x = x.clone()
    if x.shape[0] > 1:
        x[1].zero_()
    if x.shape[0] > 2:
        x[2].view(-1)[5] = float("nan")
    return x


@pytest.mark.parametrize("m", [1, 2, 3, 8, 17])
@pytest.mark.parametrize("k", [256, 2048, 5120])
@pytest.mark.parametrize("res", [False, True])
def test_a_norms_rows(mma, m, k, res):
    x, w = specials(rand(m * 7 + k, m, k)), rand(k, k, scale=0.1)
    r1, r2 = (rand(5, m, k), rand(5, m, k)) if res else (None, None)
    plain = fn.rms_norm(x, w, 1e-6, 1.0, residual=r1, out_dtype=BF16)
    found = fn.rms_norm(x, w, 1e-6, 1.0, residual=r2, out_dtype=BF16, quantize="fp8_rows")
    if res:
        assert torch.equal(bits(r1), bits(r2))
        plain, found = plain[0], found[0]
    check(mma, plain, found)


@pytest.mark.parametrize("tokens", [1, 3, 8, 9])
@pytest.mark.parametrize("shape", [(4, 2048), (2, 2048), (3, 1024), (4, 1024), (8, 512), (32, 128), (2, 4096),
                                   (5, 208)])
def test_a_tokens_streams_or_heads_are_one_quantized_row(mma, tokens, shape):
    groups, width = shape
    x, w = specials(rand(tokens + width, tokens, groups, width)), rand(width, groups, width, scale=0.1)
    carries = fn._one_launch(width, groups, tokens)
    assert carries == (shape in ((2, 2048), (4, 1024), (8, 512), (32, 128)))
    plain = fn.rms_norm(x, w, 1e-6, 1.0)
    check(mma, plain, fn.rms_norm(x, w, 1e-6, 1.0, quantize="fp8_rows"), carries)
    z = rand(3, tokens, groups, width)
    plain = fn.gated_rms_norm(x, z, w[0].float().contiguous(), 1e-6, out_dtype=BF16)
    check(mma, plain, fn.gated_rms_norm(x, z, w[0].float().contiguous(), 1e-6, out_dtype=BF16, quantize="fp8_rows"),
          carries)


@pytest.mark.parametrize("tokens", [1, 3, 8])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("width", [1024, 2048])
def test_the_streams_add_and_norm(mma, tokens, weighted, width):
    count = 4
    s1, x, w = rand(tokens, tokens, count, width), rand(9, tokens, width), rand(2, count, width, scale=0.1)
    s2 = s1.clone()
    weights = rand(4, tokens, count, dtype=torch.float32) if weighted else None
    plain, _ = fn.stream_add_norm(s1, x, weights, w, 1e-6, 1.0)
    found, _ = fn.stream_add_norm(s2, x, weights, w, 1e-6, 1.0, quantize="fp8_rows")
    assert torch.equal(bits(s1), bits(s2))
    check(mma, plain, found, width == 1024)


def test_a_prompt_chunks_wide_rows_are_quantized_in_their_launch(mma):
    # 4 streams of 2,048 take two programs: a token's own from MANY_TOKENS tokens on, the pre-pass below.
    count, width, w = 4, 2048, rand(2, 4, 2048, scale=0.1)
    for tokens in (fn.MANY_TOKENS - 1, fn.MANY_TOKENS + 3):
        x = specials(rand(1, tokens, count, width))
        for form in fn.QUANTIZE:
            check(mma, fn.rms_norm(x, w, 1e-6, 1.0), fn.rms_norm(x, w, 1e-6, 1.0, quantize=form),
                  tokens >= fn.MANY_TOKENS, form)
        s1, s2 = x.clone(), x.clone()
        row, weights = rand(9, tokens, width), rand(4, tokens, count, dtype=torch.float32)
        plain, _ = fn.stream_add_norm(s1, row, weights, w, 1e-6, 1.0)
        found, _ = fn.stream_add_norm(s2, row, weights, w, 1e-6, 1.0, quantize="fp8_codes")
        assert torch.equal(bits(s1), bits(s2))
        check(mma, plain, found, tokens >= fn.MANY_TOKENS, "fp8_codes")


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("shape", [(fn.MANY_TOKENS + 3, 4, 2048), (17, 4, 1024), (fn.MANY_TOKENS, 6, 1360)])
def test_rows_left_unwritten_give_the_same_codes_and_sums(weighted, shape):
    tokens, count, width = shape
    s1 = specials(rand(1, *shape))
    s2, row = s1.clone(), rand(9, tokens, width)
    weights = rand(4, tokens, count, dtype=torch.float32) if weighted else None
    w = rand(2, count, width, scale=0.1) if weighted else None
    plain, _ = fn.stream_add_norm(s1, row, weights, w, 1e-6, 1.0, quantize="fp8_codes")
    found, _ = fn.stream_add_norm(s2, row, weights, w, 1e-6, 1.0, quantize="fp8_codes", rows=False)
    assert torch.equal(bits(s1), bits(s2)) and found.shape == plain.shape
    assert found[:, 0, 0].isnan().all() and found.untyped_storage().nbytes() == 2   # any other read of them shows
    (codes, scale), (want, by) = found.quantized["fp8_codes"], plain.quantized["fp8_codes"]
    kept = ~torch.isnan(by)
    assert torch.equal(bits(scale), bits(by)) and torch.equal(codes[kept], want[kept]) and int((~kept).sum()) == 1
    # and the factors bit for bit (a rounded row hides most of a sum taken in another order): an FP32 row shows its own
    # where the stream holds a one
    ones, unit = s1.clone(), torch.zeros_like(row)
    ones[..., 7] = 1.0
    factors = fn.stream_add_norm(ones.clone(), unit, None, None, 1e-6, out_dtype=torch.float32)[0][..., 7]
    lean, _ = fn.stream_add_norm(ones, unit, None, None, 1e-6, quantize="fp8_codes", rows=False)
    assert torch.equal(bits(lean.normed[1].view(tokens, count)[kept]), bits(factors[kept]))
    gates = rand(11, *shape)
    for form in (None, "fp8_codes"):
        sums = [fn.stream_sum(y, gate=gates, activation="sigmoid", scale=0.25, quantize=form) for y in (plain, found)]
        assert torch.equal(bits(sums[0][kept]), bits(sums[1][kept]))
        if form:
            assert torch.equal(sums[0].quantized[form][0][kept], sums[1].quantized[form][0][kept])
    # without a form the rows are written as ever
    few, _ = fn.stream_add_norm(s2[:3].clone(), row[:3], None, None, 1e-6, rows=False)
    assert not hasattr(few, "normed") and not few[0].isnan().any()


@pytest.mark.parametrize("m", [1, 9, 700])
def test_every_producers_rows_as_codes(mma, m):
    k, form = 2048, dict(quantize="fp8_codes")
    x, up, w = specials(rand(m, m, k)), rand(7, m, k), rand(k, k, scale=0.1)
    check(mma, fn.rms_norm(x, w, 1e-6, 1.0), fn.rms_norm(x, w, 1e-6, 1.0, **form), form="fp8_codes")
    check(mma, fn.sigmoid_mul(up, x), fn.sigmoid_mul(up, x, **form), form="fp8_codes")
    streams, gates = specials(rand(m, m, 4, k)), rand(11, m, 4, k)
    sums = dict(gate=gates, activation="sigmoid", scale=0.25)
    check(mma, fn.stream_sum(streams, **sums), fn.stream_sum(streams, **sums, **form), form="fp8_codes")
    low = specials(rand(m, m, 272, scale=6.0))
    check(mma, fn.silu_gates(low, 256, 4.0, 2.0)[0], fn.silu_gates(low, 256, 4.0, 2.0, **form)[0], form="fp8_codes")


@pytest.mark.parametrize("m", [1, 3, 8, 17])
@pytest.mark.parametrize("width", [256, 512, 2048, 4096])
def test_gated_products_and_stream_sums(mma, m, width):
    gate, up = specials(rand(m + width, m, width, scale=3.0)), rand(7, m, width)
    check(mma, fn.sigmoid_mul(up, gate), fn.sigmoid_mul(up, gate, quantize="fp8_rows"))
    check(mma, fn.silu_mul(gate, up), fn.silu_mul(gate, up, quantize="fp8_rows"))
    both = rand(8, m, 2 * width, scale=2.0)
    for layout in ("halves", "interleaved"):
        check(mma, fn.silu_mul(both, layout=layout), fn.silu_mul(both, layout=layout, quantize="fp8_rows"))
    check(mma, fn.gelu_mul(both, approximate="tanh"), fn.gelu_mul(both, approximate="tanh", quantize="fp8_rows"))
    streams, gates = specials(rand(m, m, 4, width)), rand(11, m, 4, width)
    plain = fn.stream_sum(streams, gate=gates, activation="sigmoid", scale=0.25)
    check(mma, plain, fn.stream_sum(streams, gate=gates, activation="sigmoid", scale=0.25, quantize="fp8_rows"))
    check(mma, fn.stream_sum(streams), fn.stream_sum(streams, quantize="fp8_rows"))


@pytest.mark.parametrize("m", [1, 3, 9, 17])
@pytest.mark.parametrize("shape", [(272, 256), (256, 256), (2080, 2048)])
def test_a_low_rank_mixs_activation(mma, m, shape):
    n, rank = shape
    x = specials(rand(m + n, m, n, scale=6.0))
    plain, weights = fn.silu_gates(x, rank, 4.0, 2.0)
    found, same = fn.silu_gates(x, rank, 4.0, 2.0, quantize="fp8_rows")
    assert (weights is None and same is None) or torch.equal(bits(weights), bits(same))
    check(mma, plain, found)


def test_rows_it_does_not_quantize_carry_nothing():
    assert fn.QUANTIZE == ("fp8_rows", "fp8_codes")
    x = rand(1, 4, 2048)
    assert not hasattr(fn.rms_norm(x, None, 1e-6), "quantized")
    assert not hasattr(fn.rms_norm(x, None, 1e-6, out_dtype=torch.float32, quantize="fp8_rows"), "quantized")   # FP32 rows
    assert not hasattr(fn.rms_norm(rand(2, 4, 200), None, 1e-6, quantize="fp8_rows"), "quantized")   # 200 % 16
    heads = rand(3, 4, 8, 256)
    assert not hasattr(fn.silu_mul(heads, heads, quantize="fp8_rows"), "quantized")   # a product's rows of rows
    with pytest.raises(ValueError, match="quantize"):
        fn.rms_norm(x, None, 1e-6, quantize="nvfp4")


def test_a_captured_call_replays_the_quantized_rows(mma):
    x, w = rand(1, 8, 2, 2048), rand(2, 2, 2048, scale=0.1)
    want = fn.rms_norm(x, w, 1e-6, 1.0, quantize="fp8_rows")
    values, scale = (t.clone() for t in want.quantized["fp8_rows"])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            found = fn.rms_norm(x, w, 1e-6, 1.0, quantize="fp8_rows")
        x.copy_(rand(5, 8, 2, 2048))
        x.copy_(rand(1, 8, 2, 2048))
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(found.quantized["fp8_rows"][0]), bits(values))
    assert torch.equal(bits(found.quantized["fp8_rows"][1]), bits(scale))
