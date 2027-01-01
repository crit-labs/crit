"""row-ops against the operations' FP64 references (crit_kernels.contracts): every function within its tolerance, a
row's bits the same alone and beside other rows and at any row count, strided rows as their copies, a CUDA graph
replaying to the eager bits, and a build with other knobs within the same bounds. The kernel is built for this GPU by
crit_kernels.build (default knobs, or a build holding other knobs, selected)."""
import pytest
import torch

from crit_kernels import contracts
from crit_kernels.build import load

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="row-ops runs on CUDA")
BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def ops():
    return load("row-ops")


def randn(seed, *shape, dtype=None, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(*shape, generator=g) * scale).cuda()
    return x if dtype is None else x.to(dtype)


def ok(operation, got, want, arithmetic=None):
    problem = contracts.check(operation, got.float(), want.float(), arithmetic=arithmetic)
    assert problem is None, problem


def alone(f, *rows):
    """f over all the rows, then over rows 3..5 alone and over the rows four times: those rows' bits alike."""
    whole = f(*rows)
    assert torch.equal(whole[3:5], f(*(r[3:5].contiguous() for r in rows)))
    assert torch.equal(whole, f(*(torch.cat([r] * 4) for r in rows))[:rows[0].shape[0]])
    return whole


def test_head_clip(ops):
    x, scale, tau = randn(1, 6, 24, 128, scale=3.0), randn(2, 24, 128).abs() + 0.5, randn(3, 6).abs() + 1
    reference = contracts.reference("head-clip")
    ok("head-clip", ops.head_clip(x, 22.6, scale), reference(x, 22.6, scale), "fp32-output")
    ok("head-clip", ops.head_clip(x, 22.6, scale, tau, round_bf16=True), reference(x, 22.6, scale, tau, True),
       "fp32-output")
    ok("head-clip", ops.head_clip(x.to(BF16), 1.0, out_dtype=BF16), reference(x.to(BF16), 1.0))
    alone(lambda r: ops.head_clip(r, 22.6, scale), x)
    wide = randn(4, 6, 24, 3 * 128)[:, :, :128]           # tokens at a stride: the same bits as their copy
    assert torch.equal(ops.head_clip(wide, 2.0), ops.head_clip(wide.contiguous(), 2.0))


def test_small_product(ops):
    r, proj = randn(5, 5, 24, 16), randn(6, 16, 1024)
    ok("small-product", ops.small_product(r, proj), contracts.reference("small-product")(r, proj))
    alone(lambda x: ops.small_product(x, proj), r)


def test_sink_gate(ops):
    a, lse = randn(7, 6, 24, 128, dtype=BF16), randn(8, 6, 24)
    rows = randn(9, 6, 24 * 128 * 2 + 24, dtype=BF16)
    sink, gate = rows[:, -24:], rows[:, :24 * 128]           # strided views of one product's rows
    ok("sink-gate", ops.sink_gate(a, lse, sink, gate), contracts.reference("sink-gate")(a, lse, sink, gate))
    alone(ops.sink_gate, a, lse, sink.contiguous(), gate.contiguous())


def test_scaled_add(ops):
    y, x = randn(10, 6, 2304), randn(11, 6, 2304, dtype=BF16)
    want = ((y + x.float()) * 0.5).to(BF16)
    assert torch.equal(ops.scaled_add(y, x, 0.5, BF16), want)       # one FP32 add and product, one rounding
    assert torch.equal(ops.scaled_add(y, x, 1.0, torch.float32), y + x.float())
    ok("scaled-add", ops.scaled_add(y, x, 0.5), contracts.reference("scaled-add")(y, x, 0.5))


def test_ngram_hash_gives_torchs_rows(ops):
    reference = contracts.reference("ngram-hash")       # the technique's torch form: integer arithmetic
    g = torch.Generator(device="cpu").manual_seed(50)
    for size, per in ((3, 8), (2, 1), (4, 3)):
        windows = torch.randint(-1, 50, (37, size), generator=g)
        windows[3, 0] = windows[5, size - 2] = 7          # end tokens inside a window
        windows[:4, :2] = -1                                # ids before the sequence
        windows = windows.cuda()
        heads = (size - 1) * per
        multipliers = torch.tensor([2 * int(torch.randint(1, 2 ** 40, (1,), generator=g)) + 1
                                    for _ in range(size)], device="cuda")
        multipliers[0] = (1 << 62) + 1                       # products past 64 bits wrap
        sizes = torch.tensor([10007 + 2 * i for i in range(heads)], device="cuda")
        offsets = torch.cumsum(sizes, 0) - sizes
        got = ops.ngram_hash(windows, 7, multipliers, sizes, offsets)
        assert contracts.check("ngram-hash", got, reference(windows, 7, multipliers, sizes, offsets)) is None
        alone(lambda w: ops.ngram_hash(w, 7, multipliers, sizes, offsets), windows)
        wide = torch.cat([windows, windows], dim=1)[:, size:]                    # windows at a stride
        assert torch.equal(ops.ngram_hash(wide, 7, multipliers, sizes, offsets), got)


def _row_sum(x):
    """model-template's row_sum (blocks.py): adjacent pairs added, then the pairs' sums, an odd value joining the next
    level."""
    while x.shape[-1] > 1:
        n = x.shape[-1]
        pairs = x[..., 0:n - n % 2:2] + x[..., 1:n:2]
        x = torch.cat([pairs, x[..., n - 1:]], dim=-1) if n % 2 else pairs
    return x[..., 0]


def test_root_gate_gives_the_torch_forms_bits(ops):
    norms = load("fused-norms")
    for hidden in (2048, 2000, 7):
        key, query = randn(51, 6, 4, hidden, dtype=BF16), randn(52, 6, 4, hidden, dtype=BF16)
        value = randn(53, 6, 2 * hidden, dtype=BF16)[:, hidden:]         # a product's columns, at a stride
        scale = hidden ** -0.5
        got = ops.root_gate(key, query, value, scale)
        gate = _row_sum(key.float() * query.float()) * scale
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        want = norms.sigmoid_mul(value[:, None].expand(6, 4, hidden).contiguous(),
                                 gate[:, :, None].expand(6, 4, hidden).contiguous(), out_dtype=BF16)
        assert torch.equal(got, want)        # torch's casts, product, row_sum and root, and sigmoid_mul's product
        ok("root-gate", got, contracts.reference("root-gate")(key, query, value, scale))
        alone(lambda k, q, v: ops.root_gate(k, q, v, scale), key, query, value)
    zero = torch.zeros(6, 4, 64, device="cuda", dtype=BF16)               # d = 0: sign 0, a gate of 0
    v = randn(54, 6, 64, dtype=BF16)
    assert torch.equal(ops.root_gate(zero, zero, v, 1.0), (v.float() * 0.5).to(BF16)[:, None].expand(6, 4, 64))


def test_summary_mix(ops):
    for n, q in ((0, 1), (3, 1), (5, 3), (2, 4)):
        blocks, h, query = randn(12 + n, 7, n, 2304, dtype=BF16), randn(13, 7, 2304), randn(14 + q, q, 2304)
        found = ops.summary_mix(blocks, h, query)
        ok("summary-mix", found, contracts.reference("summary-mix")(blocks, h, query))
        alone(lambda b, x: ops.summary_mix(b, x, query), blocks, h)


def test_pair_norm_and_gated_join(ops):
    x, m = randn(15, 6, 2304), randn(16, 6, 2304)
    ok("pair-norm", ops.pair_norm(x, m), contracts.reference("pair-norm")(x, m))
    alone(ops.pair_norm, x, m)
    fa = randn(17, 6, 2 * 2304)
    f, a = fa[:, :2304], fa[:, 2304:]                         # two halves of one product's rows
    ok("gated-join", ops.gated_join(x, m, f, a), contracts.reference("gated-join")(x, m, f, a))


def test_low_rank_gates(ops):
    t, g, h, r = 6, 3, 2304, 64
    x, m = randn(18, t, g, h), randn(19, t, g, h)
    down = randn(20, g, r, 2 * h, dtype=BF16, scale=0.02)
    up = randn(21, g, 2 * h, r, dtype=BF16, scale=0.1)
    found = ops.low_rank_gates(x, m, down, up)
    ok("gated-join", found, contracts.reference("gated-join")(x, m, down=down, up=up), "low-rank")
    shared = ops.low_rank_gates(x[:, :1].expand(t, g, h), m, down, up)   # one input for every gate
    assert torch.equal(shared[:, 0], found[:, 0])
    alone(lambda a, b: ops.low_rank_gates(a, b, down, up), x, m)


def test_span_attention(ops):
    rows, kvh, g, d, t = 3, 2, 32, 128, 1500
    q = randn(22, rows, kvh, g, d, dtype=BF16)
    k, v = randn(23, rows, kvh, t, d, dtype=BF16), randn(24, rows, kvh, t, d, dtype=BF16)
    first = torch.tensor([0, 300, 1000], device="cuda")
    last = torch.tensor([7, 1331, 1499], device="cuda")
    found = ops.span_attention(q, k, v, first, last)
    ok("span-attention", found, contracts.reference("span-attention")(q, k, v, first, last))
    assert torch.equal(found[1:2], ops.span_attention(q[1:2], k[1:2], v[1:2], first[1:2], last[1:2]))


def test_dynamic_conv(ops):
    rows, block, hidden, group, taps = 6, 16, 2304, 16, 3
    h, base = randn(35, rows, block, hidden), randn(36, taps, hidden)
    both = randn(37, rows, block, 2 * taps * (hidden // group)).view(rows, block, 2, taps, hidden // group)
    reference = contracts.reference("dynamic-conv")
    for half in (0, 1):                                      # the two convolutions of one product's rows, as views
        found = ops.dynamic_conv(h, both[:, :, half], base, group)
        ok("dynamic-conv", found, reference(h, both[:, :, half], base, group))
        assert torch.equal(found, ops.dynamic_conv(h, both[:, :, half].contiguous(), base, group))
    alone(lambda x, d: ops.dynamic_conv(x, d, base, group), h, both[:, :, 0])
    # the torch form a technique falls back to adds the same FP32 terms in the same order
    blocks, terms = h.view(rows, block, hidden // group, group), torch.zeros(rows, block, hidden // group, group).cuda()
    for o in range(taps):
        shifted = blocks if o == 0 else torch.nn.functional.pad(blocks[:, :-o], (0, 0, 0, 0, o, 0))
        terms = terms + (base[o].view(1, 1, -1, group) + both[:, :, 0, o, :, None]) * shifted
    ok("dynamic-conv", ops.dynamic_conv(h, both[:, :, 0], base, group), terms.view(rows, block, hidden))
    one = ops.dynamic_conv(h[:, :1], both[:, :1, 0], base, group)       # a block of one position: its own tap alone
    assert torch.equal(one, ops.dynamic_conv(h, both[:, :, 0], base, group)[:, :1])
    narrow = ops.dynamic_conv(h[..., :100], both[:, :, 0, :, :25], base[:, :100], 4)   # a width that is no block's
    ok("dynamic-conv", narrow, reference(h[..., :100], both[:, :, 0, :, :25], base[:, :100], 4))
    bf16 = ops.dynamic_conv(h.to(BF16), both[:, :, 0], base.to(BF16), group)
    ok("dynamic-conv", bf16, reference(h.to(BF16), both[:, :, 0], base.to(BF16), group))
    with pytest.raises(ValueError):
        ops.dynamic_conv(h, both[:, :, 0], base, 32)


def test_span_attention_reads_only_its_span(ops):
    """A long cache's splits outside the span are neither written nor merged: the bits of the same span in a cache that
    ends behind it, wherever the span lies."""
    q = randn(60, 2, 2, 16, 128, dtype=BF16)
    k, v = randn(61, 2, 2, 9000, 128, dtype=BF16), randn(62, 2, 2, 9000, 128, dtype=BF16)
    first, last = torch.tensor([0, 1500], device="cuda"), torch.tensor([600, 2559], device="cuda")
    found = ops.span_attention(q, k, v, first, last)
    ok("span-attention", found, contracts.reference("span-attention")(q, k, v, first, last))
    short = ops.span_attention(q, k[:, :, :2560].contiguous(), v[:, :, :2560].contiguous(), first, last)
    assert torch.equal(found, short)


def test_tap_join(ops):
    t, heads, d, taps = 6, 8, 96, 3
    rows, back = randn(63, t, heads * d + heads * taps, dtype=BF16), randn(64, t, taps * heads * d)
    x, own, static = rows[:, :heads * d], rows[:, heads * d:], randn(65, taps, heads * d)   # views of one product's rows
    reference = contracts.reference("tap-join")
    found = ops.tap_join(back, own, static, x, 0.4)
    assert found.dtype == BF16
    ok("tap-join", found, reference(back, own, static, x, 0.4))
    ok("tap-join", ops.tap_join(back.to(BF16), own, static, x, 0.4, torch.float32),
       reference(back.to(BF16), own, static, x, 0.4), "fp32-output")
    assert torch.equal(found, ops.tap_join(back, own.contiguous(), static, x.contiguous(), 0.4))
    alone(lambda b, o, r: ops.tap_join(b, o, static, r, 0.4), back, own, x)
    with pytest.raises(ValueError):
        ops.tap_join(back, own[:, :-1], static, x, 0.4)


def test_gated_step(ops):
    t, r = 6, 200                                            # a width that is no block's
    rows, w, table = randn(66, t, 3 * r), randn(67, 3 * r, 2 * r, scale=0.07), randn(68, 50, r, dtype=BF16)
    states, ids = randn(69, t, 3, r).tanh(), torch.tensor([4, 49, 0, 7, 7, 21], device="cuda")
    want = contracts.reference("gated-step")(rows, states[:, 0], table, ids, w)
    state, low = ops.gated_step(rows, states[:, 0], table, ids, w)
    ok("gated-step", state, want[0], "state")
    ok("gated-step", low, want[1])
    kept, out = states[:, 0].clone(), states[:, 1]
    again = ops.gated_step(rows, states[:, 0], table, ids, w, state_out=out)   # into the next step's rows
    assert torch.equal(states[:, 1], state) and torch.equal(again[1], low) and torch.equal(states[:, 0], kept)
    for part in (0, 1):
        alone(lambda a, s, i: ops.gated_step(a, s, table, i, w)[part], rows, kept, ids)
    with pytest.raises(ValueError):
        ops.gated_step(rows, kept, table, ids, w, state_out=kept)


def test_capped_add(ops):
    a, b, bias = randn(70, 6, 2, 5000, scale=20.0), randn(71, 6, 5000, dtype=BF16), randn(72, 5000)
    for cap in (0.0, 30.0):
        ok("capped-add", ops.capped_add(a[:, 0], b, bias, cap), contracts.reference("capped-add")(a[:, 0], b, bias, cap))
    alone(lambda x, y: ops.capped_add(x, y, bias, 30.0), a[:, 1], b)


def test_a_graph_replays_the_eager_bits(ops):
    x, scale = randn(25, 6, 24, 128), randn(26, 24, 128).abs() + 0.5
    eager = ops.head_clip(x, 2.0, scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ops.head_clip(x, 2.0, scale)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    h, dynamic, base = randn(38, 4, 8, 512), randn(39, 4, 8, 2, 32), randn(40, 2, 512)
    eager = ops.dynamic_conv(h, dynamic, base, 16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ops.dynamic_conv(h, dynamic, base, 16)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_other_knobs_keep_the_bounds():
    other = load("row-ops", knobs={"summary-mix": {"CHUNK": 128, "WARPS": 8}, "span-attention": {"CHUNK": 256,
                                                                                                "BN": 32},
                                   "small-product": {"BLOCK": 128, "WARPS": 2},
                                   "dynamic-conv": {"BLOCK": 256, "WARPS": 2}})
    blocks, h, query = randn(27, 5, 3, 2304, dtype=BF16), randn(28, 5, 2304), randn(29, 3, 2304)
    ok("summary-mix", other.summary_mix(blocks, h, query), contracts.reference("summary-mix")(blocks, h, query))
    r, proj = randn(30, 5, 24, 16), randn(31, 16, 1024)
    ok("small-product", other.small_product(r, proj), contracts.reference("small-product")(r, proj))
    q = randn(32, 2, 2, 16, 64, dtype=BF16)
    k, v = randn(33, 2, 2, 700, 64, dtype=BF16), randn(34, 2, 2, 700, 64, dtype=BF16)
    first, last = torch.tensor([0, 100], device="cuda"), torch.tensor([699, 400], device="cuda")
    ok("span-attention", other.span_attention(q, k, v, first, last),
       contracts.reference("span-attention")(q, k, v, first, last))
    h, dynamic, base = randn(41, 5, 8, 2304), randn(42, 5, 8, 2, 144), randn(43, 2, 2304)
    assert torch.equal(other.dynamic_conv(h, dynamic, base, 16), load("row-ops").dynamic_conv(h, dynamic, base, 16))
    warps = load("row-ops", knobs={"root-gate": {"WARPS": 1}})        # the tree's order is written out: same bits
    key, query, value = randn(55, 5, 4, 2304, dtype=BF16), randn(56, 5, 4, 2304, dtype=BF16), randn(57, 5, 2304)
    assert torch.equal(warps.root_gate(key, query, value, 0.02), load("row-ops").root_gate(key, query, value, 0.02))
