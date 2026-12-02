"""crit's kernel token-sampling on its own: greedy rows on the fast path are torch's argmax (the lower id on ties); the
full law's draws are the same bits spread over every PARTS (8, 16, 32) and in one block a row (CRIT_SAMPLING_ONE_BLOCK),
in a CUDA graph too; verify rounds run; the Request rows pack Core's rules (a 64-bit seed). Core's draws themselves are
checked against Core's sampler by the C++ suites (tests/inference/token_law_tests.cpp, token_sampling_tests.cpp) and
the token-sampling plugin's tests."""
import os

import pytest
import torch

from crit_kernels import build as kbuild

ts = kbuild.load("token-sampling")
dev = torch.device("cuda")
VOCAB = 50000
PARTS = [{"PARTS": 8}, {"PARTS": 16}, {"PARTS": 32}]


def rows(n, seed, scale=0.5):
    return (torch.randn(n, VOCAB, generator=torch.Generator().manual_seed(seed)) * scale).to(dev)


def requests(n, **rule):
    return torch.cat([ts.pack_request(seed=900 + r, position=r, **rule) for r in range(n)]).to(dev)


def draw(module, x, req):
    out = torch.full((x.shape[0],), -7, dtype=torch.int32, device=dev)
    scratch = torch.empty(module.scratch_bytes(VOCAB, x.shape[0]), dtype=torch.uint8, device=dev)
    module.sample(x, VOCAB, req, x.shape[0], 1, 0, 0, out, None, None, scratch, 0, None, None, None, None, None)
    return out


def test_greedy_rows_are_the_argmax():
    x = rows(9, 1)
    x[3, 100] = x[3, 7] = x[3].max() + 1.0   # a tie: the lower id
    assert torch.equal(draw(ts, x, requests(9, temperature=0.0)), torch.argmax(x, dim=1).to(torch.int32))


@pytest.mark.parametrize("rule", [dict(temperature=1.0, top_p=0.95), dict(temperature=0.7, top_k=200, top_p=0.9),
                                  dict(temperature=1.0, min_p=0.05)])
def test_the_full_law_has_the_same_bits_over_every_parts_and_in_one_block(rule):
    x, req = rows(4, 2), requests(4, **rule)
    want = draw(ts, x, req)
    assert bool(((want >= 0) & (want < VOCAB)).all())
    os.environ["CRIT_SAMPLING_ONE_BLOCK"] = "1"
    try:
        assert torch.equal(draw(ts, x, req), want)
    finally:
        os.environ.pop("CRIT_SAMPLING_ONE_BLOCK")
    kn = kbuild.load("token-sampling", configs={"spread-law": PARTS})
    for i in range(len(PARTS) + 1):
        kbuild.select(kn, "spread-law", i)
        assert torch.equal(draw(kn, x, req), want), PARTS[i - 1] if i else "default"
    kbuild.select(kn, "spread-law", -1)


def test_a_captured_draw_replays_the_eager_bits():
    x, req = rows(3, 3), requests(3, temperature=1.0, top_p=0.95)
    want = draw(ts, x, req)
    out = torch.empty(3, dtype=torch.int32, device=dev)
    scratch = torch.empty(ts.scratch_bytes(VOCAB, 3), dtype=torch.uint8, device=dev)
    call = lambda: ts.sample(x, VOCAB, req, 3, 1, 0, 0, out, None, None, scratch, 0, None, None, None, None,  # noqa: E731
                             None)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    out.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, want)


def test_a_verify_round_of_greedy_drafts_predicts_the_targets_draws():
    count, columns = 2, 3
    x = rows(count * columns, 4)
    req = requests(count, temperature=0.0)
    drafts = torch.argmax(x, dim=1).view(count, columns)[:, :columns - 1].to(torch.int32).contiguous()
    predictions = torch.full((count, columns), -7, dtype=torch.int32, device=dev)
    scratch = torch.empty(ts.scratch_bytes(VOCAB, count * columns), dtype=torch.uint8, device=dev)
    ts.verify(x, VOCAB, req, count, columns, drafts, None, None, predictions, scratch, 0, None, None, None)
    assert torch.equal(predictions.view(-1), torch.argmax(x, dim=1).to(torch.int32))


def test_requests_pack_the_rules_and_a_64_bit_seed():
    shape = ts.layout()
    assert shape["max_top_k"] == 64 and shape["request"] > shape["position"] >= 0
    big = ts.pack_request(temperature=1.0, seed=(1 << 64) - 1, position=5)
    assert big.dtype == torch.uint8 and big.numel() == shape["request"]
    at = shape["position"]
    assert int.from_bytes(bytes(big[at:at + 8].tolist()), "little") == 5


def race_reference(x, rule, seed, position):
    """The race (sampling.race) in FP64 on the host, over Core's kept law of one row, from the mirror's formula."""
    import math
    from crit_kernels import build as _b   # noqa: F401
    values = [float(v) for v in x.tolist()]
    t = rule["temperature"]
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    if rule.get("top_k"):
        order = order[:rule["top_k"]]
    w = [math.exp((values[i] - values[order[0]]) / t) for i in order]

    def uniform(token):
        word = philox(seed, position & 0xFFFFFFFF | (((position >> 32) + token) & 0xFFFFFFFF) << 32, 0, 5)
        return ((word[0] << 32 | word[1]) >> 11) * 2.0 ** -53
    scored = [(math.log(-math.log1p(-uniform(i))) - math.log(x_)) for i, x_ in zip(order, w)]
    best = min(scored)
    return min(i for i, s in zip(order, scored) if s == best)


def philox(seed, position, stream, purpose):
    W = 0xFFFFFFFF
    c0, c1, c2, c3 = position & W, position >> 32, stream, purpose
    k0, k1 = seed & W, seed >> 32
    for r in range(10):
        if r:
            k0, k1 = (k0 + 0x9E3779B9) & W, (k1 + 0xBB67AE85) & W
        p0, p1 = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (p1 >> 32) ^ c1 ^ k0, p1 & W, (p0 >> 32) ^ c3 ^ k1, p0 & W
    return c0, c1, c2, c3


@pytest.mark.parametrize("rule", [dict(temperature=1.0, top_k=20), dict(temperature=0.8, top_k=64)])
def test_the_race_on_the_fast_path_is_the_fp64_race(rule):
    # Request::draw: the kept candidates race in FP64 on the fast path, the FP64 reference's pick.
    x = rows(6, 4, scale=2.0)
    req = torch.cat([ts.pack_request(seed=900 + r, position=r, race=True, **rule) for r in range(6)]).to(dev)
    got = draw(ts, x, req).tolist()
    want = [race_reference(x[r].cpu(), rule, 900 + r, r) for r in range(6)]
    assert got == want
    walked = draw(ts, x, requests(6, **rule)).tolist()
    assert got != walked   # another draw: the same law, other tokens for these seeds


def test_the_race_over_a_whole_rows_law_draws_kept_tokens_and_repeats():
    x = rows(4, 5)
    req = torch.cat([ts.pack_request(temperature=1.0, top_p=0.95, seed=7 + r, position=r, race=True)
                     for r in range(4)]).to(dev)
    first = draw(ts, x, req)
    assert bool(((first >= 0) & (first < VOCAB)).all())
    assert torch.equal(draw(ts, x, req), first)
