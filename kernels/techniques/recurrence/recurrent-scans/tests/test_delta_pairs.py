"""pool_delta_prompt (structure delta-prompt-pairs): a prompt on tensor cores in BF16 pairs against the FP64 token-by-token
recurrence over the same BF16 rows, at an FP32 prefill's accuracy and not an FP16 one's; a captured chunk's real rows and
sequence read on the device, with the bits of the rows alone; replay from a CUDA graph."""
import pytest
import torch

from crit_kernels import build as kbuild
from crit_kernels import contracts

rs = kbuild.load("recurrent-scans")
dev = torch.device("cuda")
EPS = 1e-6
SHAPES = [(128, 128, 16, 32), (128, 128, 2, 6), (64, 48, 1, 3), (128, 24, 3, 3), (64, 8, 1, 1)]


def inputs(T, kh, vh, dk, dv, seed=0, alike=0.0, slow=False):
    """BF16 rows of uneven norms, `alike` the share neighbouring keys have in common (a real prompt's keys are close,
    which grows the terms of T); slow: decays near 1 and gates near 1, so the state carries the whole prompt."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    size = 2.0 ** torch.randint(-3, 6, (T, kh, 1), generator=g)
    base = torch.randn(1, kh, dk, generator=g)
    q, k = (((1 - alike) * torch.randn(T, kh, dk, generator=g) + alike * base) * size for _ in range(2))
    v = torch.randn(T, vh, dv, generator=g) * 3
    logd = -torch.rand(T, vh, generator=g) * (0.002 if slow else 0.4)
    beta = torch.rand(T, vh, generator=g) * (0.1 if slow else 1.0) + (0.9 if slow else 0.0)
    state = torch.randn(vh, dk, dv, generator=g)
    return (q.bfloat16().to(dev), k.bfloat16().to(dev), v.bfloat16().to(dev), logd.to(dev), beta.to(dev), state.to(dev))


def pairs(xs, state, **kw):
    """The prompt from `state` ([vh][dk][dv]): its outputs and the state after it."""
    q, k, v, g, b = xs
    out, after = torch.full(v.shape, 7.0, device=dev), torch.empty_like(state)[None].contiguous()
    rs.pool_delta_prompt(out, state[None], after, q, k, v, g, b, epsilon=EPS, scale=q.shape[-1] ** -0.5, **kw)
    return out, after[0]


def normal(x):
    x = x.double()
    return x / (x.square().sum(-1, keepdim=True) + EPS).sqrt()


def error(x, want):
    return ((x.double() - want).square().mean().sqrt() / want.square().mean().sqrt()).item()


@pytest.mark.parametrize("dk,dv,kh,vh", SHAPES)
@pytest.mark.parametrize("T", [1, 31, 32, 33, 200, 1024])
def test_against_the_recurrence(dk, dv, kh, vh, T):
    assert rs.pool_delta_prompt_supported(kh, vh, dk, dv)
    *xs, state = inputs(T, kh, vh, dk, dv, seed=T + dk + vh)
    out, after = pairs(xs, state)
    want, final = contracts.gated_delta(*xs, state, dk ** -0.5, EPS)
    for got, ref in ((out, want), (after, final)):
        assert contracts.check("gated-delta", got, ref) is None
        assert error(got, ref) < 1e-5


@pytest.mark.parametrize("alike,slow", [(0.0, True), (0.7, False), (0.7, True), (0.95, True)])
def test_as_accurate_as_fp32_where_16_bit_operands_are_not(alike, slow):
    """Alike keys and slow decays are where a rounded operand costs most: the pairs stay within a few FP32 prefills'
    errors, far below the FP16 form's."""
    T, kh, vh, dk, dv = 2048, 2, 4, 128, 128
    *xs, state = inputs(T, kh, vh, dk, dv, seed=5, alike=alike, slow=slow)
    want, final = contracts.gated_delta(*xs, state, dk ** -0.5, EPS)
    out, after = pairs(xs, state)
    q, k = (normal(x).float() for x in xs[:2])
    errors = {}
    for name, cores in (("fp32", False), ("fp16", True)):
        s = state.clone()
        o = rs.gated_delta_prefill(q, k, xs[2].float(), xs[3], xs[4], s, scale=dk ** -0.5, tensor_cores=cores)
        errors[name] = (error(o, want), error(s, final))
    got = (error(out, want), error(after, final))
    print(f"alike {alike} slow {slow}: pairs {got}, {errors}")
    for part in (0, 1):
        assert got[part] < 5e-5 and got[part] < errors["fp16"][part] / 10


@pytest.mark.parametrize("dk,dv,kh,vh", SHAPES[:3])
@pytest.mark.parametrize("count", [0, 1, 31, 32, 45, 96, 128])
def test_a_padded_chunk_has_its_real_rows_bits(dk, dv, kh, vh, count):
    """A captured chunk of 128 rows, `count` of them real, on entry 1 of a pool, in place: the real rows' outputs and state
    are the bits of a call over them alone, the padding (left as garbage) outputs zeros, the other entries stay."""
    *xs, state = inputs(128, kh, vh, dk, dv, seed=count + dk)
    for x in xs[:3]:
        x[count:] = float("nan")
    xs[3][count:], xs[4][count:] = float("nan"), float("nan")
    pool = torch.stack([state + 1, state, state - 1]).contiguous()
    before = pool.clone()
    meta = torch.tensor([0, count, 1, 3, -1], dtype=torch.int32, device=dev)
    out = torch.full_like(xs[2], 7.0, dtype=torch.float32)
    rs.pool_delta_prompt(out, pool, pool, *xs, meta=meta, epsilon=EPS, scale=dk ** -0.5)
    assert torch.equal(pool[0], before[0]) and torch.equal(pool[2], before[2])
    assert not out[count:].any()
    if count:
        alone, after = pairs([x[:count].contiguous() for x in xs], state)
        assert torch.equal(out[:count], alone) and torch.equal(pool[1], after)
    else:
        assert torch.equal(pool, before)


def test_no_sequence_touches_no_state():
    *xs, state = inputs(64, 2, 6, 128, 128)
    pool = torch.stack([state, state]).contiguous()
    out = torch.full_like(xs[2], 7.0, dtype=torch.float32)
    rs.pool_delta_prompt(out, pool, pool, *xs, meta=torch.tensor([0, 64, -1, 3, -1], dtype=torch.int32, device=dev))
    assert not out.any() and torch.equal(pool, torch.stack([state, state]))


def test_a_prompt_in_steps_of_whole_chunks_has_one_calls_bits():
    *xs, state = inputs(256, 2, 6, 128, 128, seed=3)
    whole, final = pairs(xs, state)
    at = 0
    for step in (32, 96, 128):
        out, state = pairs([x[at:at + step] for x in xs], state)
        assert torch.equal(out, whole[at:at + step])
        at += step
    assert torch.equal(state, final)


def test_normalized_rows_and_strided_heads():
    """normalize_* off takes the rows as they are; q, k and v may be views of a wider projection."""
    T, kh, vh, dk, dv = 100, 2, 4, 128, 64
    q, k, v, g, b, state = inputs(T, kh, vh, dk, dv, seed=9)
    q, k = normal(q).bfloat16(), normal(k).bfloat16()
    wide = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], 1)
    xs = [wide[:, :kh * dk].view(T, kh, dk), wide[:, kh * dk:2 * kh * dk].view(T, kh, dk),
          wide[:, 2 * kh * dk:].view(T, vh, dv), g, b]
    out, after = pairs(xs, state, normalize_keys=False, normalize_queries=False)
    want, final = contracts.gated_delta(*xs, state, dk ** -0.5, None)
    assert error(out, want) < 1e-5 and error(after, final) < 1e-5


def test_replays_from_a_captured_graph():
    *xs, state = inputs(96, 2, 6, 128, 128, seed=11)
    pool = torch.stack([state, state * 0.5]).contiguous()
    meta = torch.tensor([0, 96, 0, 3, -1], dtype=torch.int32, device=dev)
    out = torch.empty_like(xs[2], dtype=torch.float32)

    def step():
        rs.pool_delta_prompt(out, pool, pool, *xs, meta=meta, epsilon=EPS, scale=128 ** -0.5)

    step()   # (the module's lazy set-up, outside the capture)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for count, sequence in ((96, 1), (50, 0)):
        pool.copy_(torch.stack([state, state * 0.5]))
        meta.copy_(torch.tensor([0, count, sequence, 3, -1], dtype=torch.int32))
        graph.replay()
        alone, after = pairs([x[:count].contiguous() for x in xs], state * (0.5 if sequence else 1.0))
        assert torch.equal(out[:count], alone) and torch.equal(pool[sequence], after)


def test_refuses_what_it_cannot_run():
    *xs, state = inputs(8, 1, 2, 64, 48)
    with pytest.raises(RuntimeError, match="bfloat16|BFloat16"):
        pairs([xs[0].float(), *xs[1:]], state)
    assert not rs.pool_delta_prompt_supported(1, 1, 32, 64) and not rs.pool_delta_prompt_supported(1, 1, 64, 12)
