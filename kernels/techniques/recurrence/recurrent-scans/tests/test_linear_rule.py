"""pool_delta's linear rule (Mamba-2's state-space scan: delta = beta v, no correction by k . S) against a float64
recurrence, on both structures: rows of several sequences in one launch, the deferred commit of an accepted prefix
the bits of decoding the accepted tokens one by one, and Mamba-2's shape (grouped B and C as keys and queries)."""
import pytest
import torch

from crit_kernels import build as kbuild

from .test_recurrent_pools import Pool, inputs

rs = kbuild.load("recurrent-scans")
dev = torch.device("cuda")


def reference(q, k, v, g, b, state, scale):
    """float64: S = e S + k (b v)^T, out = scale S^T q; q, k [T][kh][dk] as given (no normalization)."""
    q, k, v, g, b, S = q.double(), k.double(), v.double(), g.double(), b.double(), state.double().clone()
    vh, kh = v.shape[1], q.shape[1]
    out = torch.empty(v.shape, dtype=torch.float64, device=v.device)
    for t in range(v.shape[0]):
        for h in range(vh):
            j = h // (vh // kh)
            S[h] = torch.exp(g[t, h]) * S[h] + torch.outer(k[t, j], b[t, h] * v[t, h])
            out[t, h] = scale * S[h].T @ q[t, j]
    return out, S


def rows(pool, q, k, v, g, b, table, pipelined):
    meta = torch.tensor([list(r) + [0, -1][len(r) - 3:] for r in table], dtype=torch.int32, device=dev)
    out = torch.zeros(v.shape, device=dev)
    rs.pool_delta(out, pool.states, pool.stash, pool.control, None, q, k, v, g, b, meta=meta, rows=len(table), kind=0,
                  layer=0, capacity=pool.capacity, scale=1.0, normalize_keys=False, normalize_queries=False,
                  pipelined=pipelined, linear=True)
    return out


@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("shape", [(2, 4, 64, 64), (8, 128, 128, 64), (1, 2, 16, 40)])
def test_linear_rows_match_the_recurrence(shape, pipelined):
    kh, vh, dk, dv = shape
    pool = Pool(1, 3, kh, vh, dk, dv, capacity=4)
    q, k, v, g, b = inputs(7, kh, vh, dk, dv, seed=5)
    out = rows(pool, q, k, v, g, b, [(0, 3, 0), (3, 4, 2)], pipelined)
    pool.record([3, 4], [0, 2])
    pool.flush([0, 2])
    for first, count, seq in ((0, 3, 0), (3, 4, 2)):
        span = slice(first, first + count)
        want, state = reference(q[span], k[span], v[span], g[span], b[span], torch.zeros(vh, dk, dv, device=dev), 1.0)
        torch.testing.assert_close(out[span].double(), want, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(pool.states[0, seq].double(), state, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("pipelined", [False, True])
def test_linear_accepted_prefix_is_decoding_it(pipelined):
    """A verify row of 4 tokens with 2 accepted, then the next row: the bits of decoding the 2 then the next alone."""
    kh, vh, dk, dv = 8, 128, 128, 64
    q, k, v, g, b = inputs(6, kh, vh, dk, dv, seed=9)
    a = Pool(1, 1, kh, vh, dk, dv, capacity=4)
    rows(a, q[:4], k[:4], v[:4], g[:4], b[:4], [(0, 4, 0)], pipelined)
    a.record([2], [0])
    after_a = rows(a, q[4:5], k[4:5], v[4:5], g[4:5], b[4:5], [(0, 1, 0)], pipelined)
    one = Pool(1, 1, kh, vh, dk, dv, capacity=4)
    for t in range(2):
        rows(one, q[t:t + 1], k[t:t + 1], v[t:t + 1], g[t:t + 1], b[t:t + 1], [(0, 1, 0)], pipelined)
        one.record([1], [0])
    after_one = rows(one, q[4:5], k[4:5], v[4:5], g[4:5], b[4:5], [(0, 1, 0)], pipelined)
    assert torch.equal(after_a, after_one)
