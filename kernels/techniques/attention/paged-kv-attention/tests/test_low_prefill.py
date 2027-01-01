"""prefill_low (the low-prefill structure: low-precision prompt chunks for quality mode speed) against attention-state's
host form (code/low_precision.py, prompt_attention in FP64) within its rounding, and against the FP64 attention of
the 16-bit inputs within the contract's variant (crit_kernels.contracts: int8-qk, int8-qk-fp8-pv, fp4-qk-fp8-pv,
fp8-qk-fp8-pv and fp8x1-qk-fp8-pv: cuda-low-prefill, over FP8 pages);
a row's bits the same in any chunk, at a position read on the device and in another tile; fresh rows, sinks,
log-sum-exps; and the feature checks. Each arithmetic runs where low_prompt() says the GPU takes it, and is skipped
naming why elsewhere."""
import importlib.util
from pathlib import Path

import pytest
import torch

from crit_kernels import contracts
from test_paged_kv_attention import Cache, _q, dev, pk

_spec = importlib.util.spec_from_file_location("low_precision", Path(__file__).resolve().parents[5] / "inference" /
                                               "techniques" / "attention" / "attention-state" / "code" /
                                               "low_precision.py")
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)

FORMS = [("int8", "16"), ("int8", "fp8"), ("fp4", "fp8"), ("fp8", "fp8"), ("fp8x1", "fp8")]
CODES = ["fp8", "fp8x1"]   # the queries' forms over the codes as stored (cuda-low-prefill)
HOST = {"int8": 2e-2, "fp4": 6e-2, "fp8": 1e-2, "fp8x1": 1e-2}   # |kernel - host form|: FP32 against FP64, a code's rounding flipped at a tie
# Log-sum-exps likewise: a query code flipped at a tie, which only a second term takes back
LSE = {"fp8": 5e-3, "fp8x1": 2e-2}


def _arithmetic(qk, pv):
    return f"{qk}-qk" + ("-fp8-pv" if pv == "fp8" else "")


def _takes(d, kind, qk, pv, group=None):
    dtype = torch.float16 if kind == "fp16" else torch.bfloat16
    why = pk.low_prompt(d, d, dtype, kind, qk, pv, dev, group)
    if why:
        pytest.skip(why)
    return dtype


def _scales(cache, n):
    """The stored value rows' scales by position [n][kv heads] (fp8:row pages), or None."""
    if cache.kind != "fp8:row":
        return None
    at = torch.arange(n, device=dev)
    return cache.vs.reshape(-1, cache.vs.shape[-1])[cache.tables[0][at // cache.page].long() * cache.page + at % cache.page]


def _run(cache, q, position, qk, pv, group=None, **kw):
    out = torch.empty_like(q)
    pk.prefill_low(q, cache.k, cache.v, cache.kind, cache.tables[0], position, cache.page, qk=qk, pv=pv, group=group,
                   key_scales=cache.ks, value_scales=cache.vs, multipliers=cache.multipliers, out=out, **kw)
    return out


@pytest.mark.kernels_ci
@pytest.mark.parametrize("kind", ["bf16", "fp8:row", "int8", "fp8"])
@pytest.mark.parametrize("qk,pv", FORMS)
@pytest.mark.parametrize("hq,hkv,d,group", [(8, 2, 128, 64), (24, 4, 256, 64), (24, 4, 256, 32), (16, 4, 64, 32), (8, 2, 128, 128)])
def test_a_chunk_is_the_host_forms_and_within_its_tolerance_of_exact_attention(kind, qk, pv, hq, hkv, d, group):
    dtype = _takes(d, kind, qk, pv, group)
    n, T = 1500, 400
    cache = Cache(kind, hkv, d, d, 16, [n], seed=2)
    q = _q(T, hq, d, 3).to(dtype)
    got = _run(cache, q, n - T, qk, pv, group).double()
    keys, values = cache.rows(0, n)
    positions = torch.arange(n - T, n, device=dev)
    want, _ = lp.prompt_attention(q, keys, values, positions, qk=qk, pv=pv, group=group,
                                  value_scales=_scales(cache, n))
    assert (got - want).abs().max().item() <= HOST[qk], (kind, qk, pv, d)
    seen = torch.arange(n, device=dev)[None, :] <= positions[:, None]
    exact = contracts.attention(q.double(), keys, values, seen, d ** -0.5)[0]
    assert contracts.check("paged-attention", got, exact, arithmetic=_arithmetic(qk, pv)) is None


@pytest.mark.kernels_ci
@pytest.mark.parametrize("qk,pv", FORMS)
def test_a_rows_bits_follow_its_own_position_only(qk, pv):
    # One chunk, two chunks split elsewhere, a shorter chunk (the prompt's length), another tile, a position read on
    # the device and a captured graph replayed: the same bits for every row
    dtype = _takes(128, "fp8:row", qk, pv)
    n, T = 2000, 700
    cache = Cache("fp8:row", 2, 128, 128, 16, [n], seed=4)
    q = _q(T, 8, 128, 5).to(dtype)
    p0 = n - T
    one = _run(cache, q, p0, qk, pv)
    for a in (1, 63, 333):
        two = torch.cat([_run(cache, q[:a].contiguous(), p0, qk, pv), _run(cache, q[a:].contiguous(), p0 + a, qk, pv)])
        assert torch.equal(one, two), a
    assert torch.equal(one[:250], _run(cache, q[:250].contiguous(), p0, qk, pv))
    position = torch.tensor([p0], dtype=torch.int64, device=dev)
    assert torch.equal(one, _run(cache, q, position, qk, pv))
    out = torch.empty_like(q)
    staged = q[:100].clone()   # the graph's queries: each replay's rows copied in, as a captured chunk takes them
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pk.prefill_low(staged, cache.k, cache.v, "fp8:row", cache.tables[0], position, 16, qk=qk, pv=pv,
                       key_scales=cache.ks, value_scales=cache.vs, out=out[:100])
    for at in (p0, p0 + 300):
        position.fill_(at)
        staged.copy_(q[at - p0:at - p0 + 100])
        graph.replay()
        want = _run(cache, q[at - p0:at - p0 + 100].contiguous(), at, qk, pv)
        assert torch.equal(out[:100], one[at - p0:at - p0 + 100]) and torch.equal(out[:100], want), at


@pytest.mark.kernels_ci
def test_a_rows_bits_do_not_follow_the_tile():
    _takes(128, "bf16", "int8", "fp8")
    from crit_kernels.build import load
    n, T = 1200, 300
    cache = Cache("bf16", 2, 128, 128, 16, [n], seed=6)
    q = _q(T, 8, 128, 7).to(torch.bfloat16)
    base = _run(cache, q, n - T, "int8", "fp8")
    for block, warps in ((32, 4), (128, 8)):
        module = load("paged-kv-attention", configs={"low-prefill": [{"BLOCK_M": block, "WARPS": warps, "STAGES": 3}]})
        out = torch.empty_like(q)
        module.prefill_low(q, cache.k, cache.v, "bf16", cache.tables[0], n - T, 16, qk="int8", pv="fp8", out=out)
        assert torch.equal(base, out), block


@pytest.mark.kernels_ci
@pytest.mark.parametrize("qk,pv", [f for f in FORMS if f[0] not in CODES])
def test_fresh_rows_sinks_and_log_sum_exps_are_the_host_forms(qk, pv):
    dtype = _takes(128, "fp8:row", qk, pv)
    n, T, hq, hkv = 1000, 300, 8, 2
    cache = Cache("fp8:row", hkv, 128, 128, 16, [n], seed=8)
    g = torch.Generator().manual_seed(9)
    q = _q(T, hq, 128, 10).to(dtype)
    fk = torch.randn(T, hkv, 128, generator=g).to(dev).to(dtype)
    fv = torch.randn(T, hkv, 128, generator=g).to(dev).to(dtype)
    sinks = torch.randn(hq, generator=g).to(dev)
    p0, first = n - T, n - T + 50
    lse = torch.empty(T, hq, device=dev)
    got = _run(cache, q, p0, qk, pv, fresh=(fk, fv, first), sinks=sinks, lse=lse).double()
    keys, values = cache.rows(0, n)
    keys[first:], values[first:] = fk[first - p0:].double(), fv[first - p0:].double()
    want, want_lse = lp.prompt_attention(q, keys, values, torch.arange(p0, n, device=dev), qk=qk, pv=pv, sinks=sinks)
    assert (got - want).abs().max().item() <= HOST[qk]
    assert (lse.double() - want_lse).abs().max().item() <= 5e-3


@pytest.mark.kernels_ci
@pytest.mark.parametrize("qk", CODES)
def test_fp8_codes_as_stored_take_sinks_and_log_sum_exps_and_no_fresh_rows(qk):
    dtype = _takes(128, "fp8:row", qk, "fp8")
    n, T, hq, hkv = 1000, 300, 8, 2
    cache = Cache("fp8:row", hkv, 128, 128, 16, [n], seed=8)
    q = _q(T, hq, 128, 10).to(dtype)
    sinks = torch.randn(hq, generator=torch.Generator().manual_seed(9)).to(dev)
    lse = torch.empty(T, hq, device=dev)
    got = _run(cache, q, n - T, qk, "fp8", sinks=sinks, lse=lse).double()
    keys, values = cache.rows(0, n)
    want, want_lse = lp.prompt_attention(q, keys, values, torch.arange(n - T, n, device=dev), qk=qk, pv="fp8",
                                         sinks=sinks, value_scales=_scales(cache, n))
    assert (got - want).abs().max().item() <= HOST[qk]
    assert (lse.double() - want_lse).abs().max().item() <= LSE[qk]
    with pytest.raises(ValueError, match="no fresh rows"):
        _run(cache, q, n - T, qk, "fp8", fresh=(q[:, :hkv], q[:, :hkv]))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("qk", CODES)
def test_fp8_codes_as_stored_read_the_same_from_pages_of_any_size(qk):
    # cuda_low.cu compiles a tile for power-of-two pages (addresses by shifts) and one for the rest
    _takes(128, "fp8:row", qk, "fp8")
    n, T = 1000, 300
    q = _q(T, 8, 128, 12).to(torch.bfloat16)
    keys, values = _q(n, 2, 128, 13), _q(n, 2, 128, 14)
    outs = []
    for page in (16, 12):
        cache = Cache("fp8:row", 2, 128, 128, page, [n])
        cache.write(0, 0, keys, values)   # (what Cache draws itself depends on its page count)
        outs.append(_run(cache, q, n - T, qk, "fp8"))
    assert torch.equal(*outs)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("qk", CODES)
@pytest.mark.parametrize("d", [128, 256])   # (the queries in registers, and in shared memory)
def test_fp8_codes_as_stored_keep_a_rows_bits_in_any_tile(d, qk):
    _takes(d, "fp8:row", qk, "fp8")
    from crit_kernels.build import load
    n, T = 1200, 300
    cache = Cache("fp8:row", 2, d, d, 16, [n], seed=6)
    q = _q(T, 8, d, 7).to(torch.bfloat16)
    base = _run(cache, q, n - T, qk, "fp8")
    module = load("paged-kv-attention", configs={"cuda-low-prefill": [{"WARPS": 2, "STAGES": 3}]})
    out = torch.empty_like(q)
    module.prefill_low(q, cache.k, cache.v, "fp8:row", cache.tables[0], n - T, 16, qk=qk, pv="fp8",
                       key_scales=cache.ks, value_scales=cache.vs, out=out)
    assert torch.equal(base, out)


@pytest.mark.kernels_ci
def test_the_feature_checks_name_what_the_gpu_lacks():
    major, minor = torch.cuda.get_device_capability(dev)
    assert pk.low_prompt(128, 128, torch.bfloat16, "bf16", "int8", "16", dev) is None
    fp8 = pk.low_prompt(128, 128, torch.bfloat16, "bf16", "int8", "fp8", dev)
    assert (fp8 is None) == ((major, minor) >= (8, 9)), fp8
    fp4 = pk.low_prompt(128, 128, torch.bfloat16, "bf16", "fp4", "fp8", dev)
    assert (fp4 is None) == (major >= 10 and fp8 is None), fp4
    assert "one width" in pk.low_prompt(128, 64, torch.bfloat16, "bf16", "int8", "16", dev)
    assert "16-bit" in pk.low_prompt(128, 128, torch.float32, "bf16", "int8", "16", dev)
    assert "group" in pk.low_prompt(128, 128, torch.bfloat16, "bf16", "int8", "16", dev, group=16)
    codes = pk.low_prompt(128, 128, torch.bfloat16, "fp8:row", "fp8", "fp8", dev)
    assert (codes is None) == ((major, minor) >= (8, 9)), codes
    assert "codes of fp8" in pk.low_prompt(128, 128, torch.bfloat16, "bf16", "fp8", "fp8", dev)
    assert (pk.low_prompt(256, 256, torch.bfloat16, "fp8", "fp8", "fp8", dev) is None) == ((major, minor) >= (8, 9))
    assert "256-wide" in pk.low_prompt(32, 32, torch.bfloat16, "fp8", "fp8", "fp8", dev)
    assert "CUDA" in pk.low_prompt(128, 128, torch.bfloat16, "bf16", "int8", "16", "cpu")
    cache = Cache("bf16", 2, 128, 128, 16, [64])
    with pytest.raises(ValueError, match="prefill_low: qk is"):
        _run(cache, _q(4, 8, 128, 1).to(torch.bfloat16), 60, "int4", "16")


@pytest.mark.kernels_ci
@pytest.mark.parametrize("qk", CODES)
@pytest.mark.parametrize("d", [128, 256])
def test_fp8_codes_as_stored_past_one_range_are_the_host_form_whatever_the_launch(d, qk):
    # Positions past LOW_RANGE: a program a range, their states folded. Rows on both sides of the first range's end, sinks
    # and log-sum-exps; the same bits from a position read on the device, another chunk and a workspace of a few tokens
    _takes(d, "fp8:row", qk, "fp8")
    n, T, hq, hkv = 2 * pk.LOW_RANGE + 90, 200, 4, 2
    cache = Cache("fp8:row", hkv, d, d, 16, [n], seed=11)
    keys, values = cache.rows(0, n)
    scales = _scales(cache, n)
    sinks = torch.randn(hq, generator=torch.Generator().manual_seed(9)).to(dev)
    for end in (pk.LOW_RANGE + 90, n):
        q, p0 = _q(T, hq, d, 12).to(torch.bfloat16), end - T
        lse = torch.empty(T, hq, device=dev)
        got = _run(cache, q, p0, qk, "fp8", sinks=sinks, lse=lse)
        rows = torch.tensor([0, T - 91, T - 90, T - 1])   # (first: T - 90 is the range's first position)
        want, want_lse = lp.prompt_attention(q[rows], keys[:end], values[:end], p0 + rows.to(dev), qk=qk, pv="fp8",
                                             sinks=sinks, value_scales=scales[:end])
        assert (got[rows].double() - want).abs().max().item() <= HOST[qk]
        assert (lse[rows].double() - want_lse).abs().max().item() <= LSE[qk]
        position = torch.tensor([p0], dtype=torch.int64, device=dev)
        assert torch.equal(got, _run(cache, q, position, qk, "fp8", sinks=sinks))
        assert torch.equal(got[37:], _run(cache, q[37:].contiguous(), p0 + 37, qk, "fp8", sinks=sinks))
        few = torch.empty(70 * pk.low_floats(hq, d, cache.tables[0].numel() * 16), device=dev)
        for at in (p0, position):
            assert torch.equal(got, _run(cache, q, at, qk, "fp8", sinks=sinks, workspace=few))
