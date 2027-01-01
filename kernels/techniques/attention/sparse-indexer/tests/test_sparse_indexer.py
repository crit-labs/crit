"""sparse-indexer against attention-state's float64 reference (sparse_index.py): scores over 16-bit and E4M3 keys at
the head counts and widths it takes, causal ends; picks with ties, fewer valid keys than k, empty rows and NaN; a
token's bits the same alone and beside other tokens; select in groups the same as one call; what it refuses."""
import importlib.util
from pathlib import Path

import pytest
import torch

from crit_kernels.build import load

si = load("sparse-indexer")
dev = torch.device("cuda")
_spec = importlib.util.spec_from_file_location(
    "sparse_reference", Path(__file__).resolve().parents[5] / "inference" / "techniques" / "attention" / "attention-state" / "code" /
    "sparse_index.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def problem(t, h, d, n, seed=0, fp8=False, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(t, h, d, generator=g) * 0.5).to(dev).to(dtype)
    keys = (torch.randn(n, d, generator=g) * 0.5).to(dev).to(dtype)
    w = (torch.randn(t, h, generator=g) * h ** -0.5).to(dev)
    ends = torch.randint(0, n + 1, (t,), generator=g).to(torch.int32).to(dev)
    ends[0] = n
    scales, values = None, keys.float()
    if fp8:
        scales = (keys.float().abs().amax(1) / 448.0).clamp_min(1e-30)
        keys = (keys.float() / scales[:, None]).to(torch.float8_e4m3fn)
        values = keys.float() * scales[:, None]
    return q, keys, scales, values, w, ends


@pytest.mark.kernels_ci
@pytest.mark.parametrize("h,d", [(64, 128), (32, 64), (16, 256), (8, 128)])
@pytest.mark.parametrize("fp8", [False, True])
def test_scores_match_the_reference(h, d, fp8):
    q, keys, scales, values, w, ends = problem(37, h, d, 1000, seed=h + d, fp8=fp8)
    got = si.scores(q, keys, w, ends, key_scales=scales)
    want = ref.sparse_scores(q, values, w, ends, d ** -0.5)
    bound = ref.sparse_scores(q.abs(), values.abs(), w.abs(), ends, d ** -0.5) * 1e-4 + 1e-6
    finite = torch.isfinite(want)
    assert torch.equal(finite, torch.isfinite(got))
    assert bool(((got.double() - want).abs() <= bound)[finite].all())


@pytest.mark.kernels_ci
def test_a_tokens_scores_are_its_own():
    q, keys, scales, _, w, ends = problem(33, 64, 128, 700, seed=3)
    all_rows = si.scores(q, keys, w, ends)
    for t in (0, 1, 16, 32):
        alone = si.scores(q[t:t + 1], keys, w[t:t + 1], ends[t:t + 1])
        assert torch.equal(alone[0].view(torch.int32), all_rows[t].view(torch.int32)), t
    again = si.scores(q, keys, w, ends)
    assert torch.equal(again.view(torch.int32), all_rows.view(torch.int32))


@pytest.mark.kernels_ci
def test_the_tile_changes_no_bit():
    """TM, BN and WARPS are speed knobs: the head sum is an explicit tree, so a build with another tile gives every
    token the same scores, alone (a one-token tile) and in a chunk."""
    other = load("sparse-indexer", knobs={"scores": {"TM": 1, "BN": 128, "WARPS": 8}})
    third = load("sparse-indexer", knobs={"scores": {"TM": 2, "BN": 32, "WARPS": 4}})
    for h, d, fp8 in ((64, 128, False), (8, 64, True), (128, 256, False), (1, 64, False)):
        q, keys, scales, _, w, ends = problem(5, h, d, 900, seed=h, fp8=fp8)
        want = si.scores(q, keys, w, ends, key_scales=scales)
        for build in (other, third):
            got = build.scores(q, keys, w, ends, key_scales=scales)
            assert torch.equal(got.view(torch.int32), want.view(torch.int32)), (h, d, fp8)
        alone = si.scores(q[3:4], keys, w[3:4], ends[3:4], key_scales=scales)
        assert torch.equal(alone[0].view(torch.int32), want[3].view(torch.int32)), (h, d, fp8)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("fp8", [False, True])
def test_keys_past_every_end_change_no_score_and_are_never_read(fp8):
    """A call over every key a pool can hold, as a captured graph makes it: a token's scores below its end have the
    bits of a call over those keys alone, the rest are -inf, and no key past the tokens' ends is read (their slots
    point outside the store). past=False leaves the programs past every end unwritten, and select picks the same."""
    q, keys, scales, _, w, ends = problem(21, 64, 128, 6000, seed=5, fp8=fp8)
    ends = (ends % 700).contiguous()   # the tokens' keys: the first 700 of 6,000
    ends[0] = 699
    live = int(ends.max())
    want = si.scores(q, keys[:live], w, ends, key_scales=None if scales is None else scales[:live])
    got = si.scores(q, keys, w, ends, key_scales=scales)
    assert torch.equal(got[:, :live].view(torch.int32), want.view(torch.int32))
    assert bool(torch.isneginf(got[:, live:]).all())
    slots = torch.arange(6000, device=dev)
    slots[1024:] = 1 << 40   # past the widest program that holds a live key: reading one would fault
    marked = torch.full((21, 6000), 7.0, device=dev)
    kept = si.scores(q, keys, w, ends, key_scales=scales, slots=slots, out=marked, past=False)
    below = torch.arange(live, device=dev)[None, :] < ends[:, None]   # a token's own keys: the scores it is asked
    assert torch.equal(kept[:, :live].view(torch.int32)[below], want.view(torch.int32)[below])
    assert bool((kept[:, 1024:] == 7.0).all())
    assert torch.equal(si.select(q, keys, w, ends, 64, key_scales=scales, slots=slots),
                       si.topk(want, ends, 64))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("past", [False, True])
def test_a_program_of_several_blocks_scores_as_one_of_each(fp8, past, monkeypatch):
    """Past PROGRAMS a program takes every so many-th block of keys: the same scores, and with past the same -inf."""
    q, keys, scales, _, w, ends = problem(45, 16, 256, 5000, seed=9, fp8=fp8)
    ends = (ends % 1500).contiguous()
    found = []
    for programs in (1 << 20, 100, 1):
        monkeypatch.setattr(si, "PROGRAMS", programs)
        out = torch.full((45, 5000), 7.0, device=dev)
        found.append(si.scores(q, keys, w, ends, key_scales=scales, out=out, past=past).view(torch.int32))
    assert all(torch.equal(found[0], other) for other in found[1:])


@pytest.mark.kernels_ci
@pytest.mark.parametrize("n,k", [(5000, 512), (700, 64), (300, 512), (1, 1), (4097, 2048)])
def test_topk_picks_the_references_positions(n, k):
    g = torch.Generator().manual_seed(n + k)
    t = 9
    s = torch.randn(t, n, generator=g)
    s[:, torch.randint(0, n, (n // 3,), generator=g)] = 0.0          # many ties
    s[2] = 1.0                                                        # one row all ties
    s = s.to(dev)
    ends = torch.tensor([n, n - 1, n, k // 2, 0, max(1, n - 300), k, n, 1], dtype=torch.int32, device=dev).clamp(0, n)
    got = si.topk(s, ends, k)
    assert torch.equal(got.long(), ref.sparse_index(s, ends, k))


@pytest.mark.kernels_ci
def test_a_nan_ranks_below_every_number():
    s = torch.tensor([[1.0, float("nan"), float("-inf"), 2.0, float("nan")]], device=dev)
    end = torch.tensor([5], dtype=torch.int32, device=dev)
    assert si.topk(s, end, 4).tolist() == [[0, 1, 2, 3]]   # 2, 1, -inf, then the first NaN
    assert si.topk(s, end, 3).tolist() == [[0, 2, 3]]
    for k in (3, 4):
        assert torch.equal(si.topk(s, end, k).long(), ref.sparse_index(s, end, k))


@pytest.mark.kernels_ci
def test_select_in_groups_is_one_call_and_matches_the_reference():
    q, keys, scales, values, w, ends = problem(50, 64, 128, 3000, seed=9, fp8=True)
    whole = si.select(q, keys, w, ends, 256, key_scales=scales, workspace_bytes=1 << 30)
    grouped = si.select(q, keys, w, ends, 256, key_scales=scales, workspace=torch.empty(7 * 3000, device=dev))
    assert torch.equal(whole, grouped)
    want = ref.sparse_scores(q, values, w, ends, 128 ** -0.5)
    picked = ref.sparse_index(want, ends, 256)
    # where the exact and the kernel's picks differ, the kernel's picks score within the products' error of the k-th
    got_scores = si.scores(q, keys, w, ends, key_scales=scales)
    assert torch.equal(si.topk(got_scores, ends, 256), whole)
    for t in range(q.shape[0]):
        a, b = set(whole[t].tolist()) - {-1}, set(picked[t].tolist()) - {-1}
        if a != b:
            kth = want[t][list(b)].min()
            assert float(want[t][list(a - b)].min()) >= float(kth) - 1e-3, t


@pytest.mark.kernels_ci
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("kind", [torch.int32, torch.int64])
def test_keys_read_in_place_score_as_their_gathered_copy(fp8, kind):
    # A paged pool: a sequence's keys lie at its slots of a larger store. Read there, the scores have the bits of
    # the gathered keys', for one sequence and for a round's rows (a group of tokens a sequence).
    rows, each, n = 3, 4, 700
    q, _, _, _, w, ends = problem(rows * each, 64, 128, n, seed=11)
    g = torch.Generator().manual_seed(5)
    store = (torch.randn(5000, 128, generator=g) * 0.5).to(dev).to(torch.bfloat16)
    scales = None
    if fp8:
        scales = (store.float().abs().amax(1) / 448.0).clamp_min(1e-30)
        store = (store.float() / scales[:, None]).to(torch.float8_e4m3fn)
    slots = torch.stack([torch.randperm(5000, generator=g)[:n] for _ in range(rows)]).to(dev).to(kind)
    got = si.scores(q, store, w, ends, key_scales=scales, slots=slots)
    for r in range(rows):
        span = slice(r * each, (r + 1) * each)
        keys = store[slots[r].long()]
        want = si.scores(q[span], keys, w[span], ends[span], key_scales=None if scales is None else scales[slots[r].long()])
        assert torch.equal(got[span], want), r
    one = si.scores(q[:each], store, w[:each], ends[:each], key_scales=scales, slots=slots[0])
    assert torch.equal(one, got[:each])                                   # [n]: one sequence
    picked = si.select(q[:each], store, w[:each], ends[:each], 16, key_scales=scales, slots=slots[0])
    assert torch.equal(picked, si.topk(got[:each], ends[:each], 16))
    with pytest.raises(ValueError):
        si.scores(q[:5], store, w[:5], ends[:5], key_scales=scales, slots=slots)   # 5 tokens are not 3 groups
    with pytest.raises(ValueError):
        si.scores(q, store, w, ends, key_scales=scales, slots=slots.float())


@pytest.mark.kernels_ci
def test_graphs_capture_a_select():
    q, keys, scales, _, w, ends = problem(4, 64, 128, 2048, seed=4)
    out = torch.empty(4, 512, dtype=torch.int32, device=dev)
    space = torch.empty(4 * 2048, device=dev)
    si.select(q, keys, w, ends, 512, out=out, workspace=space)
    want = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        si.select(q, keys, w, ends, 512, out=out, workspace=space)
    out.zero_()
    graph.replay()
    assert torch.equal(out, want)


@pytest.mark.kernels_ci
def test_it_refuses_what_it_does_not_take():
    q, keys, scales, _, w, ends = problem(2, 64, 128, 10)
    with pytest.raises(ValueError):
        si.scores(q.float(), keys, w, ends)
    with pytest.raises(ValueError):
        si.scores(q, keys.half(), w, ends)
    with pytest.raises(ValueError):
        si.scores(q, keys.to(torch.float8_e4m3fn), w, ends)              # E4M3 keys without scales
    with pytest.raises(ValueError):
        si.scores(q, keys, w, ends.long())
    with pytest.raises(ValueError):
        si.scores(q[:, :48], keys, w[:, :48], ends)                      # heads not a power of two
    with pytest.raises(ValueError):
        si.topk(torch.zeros(2, 10, device=dev), ends, 0)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("n,k", [(50000, 512), (20000, 2048), (9000, 64)])
def test_slices_pick_what_one_pass_picks(n, k):
    """A few tokens over many keys select in slices then over the slices' picks; the same rows in a batch wide enough
    for one pass a row pick the same positions, and the reference's."""
    g = torch.Generator().manual_seed(n)
    s = torch.randn(200, n, generator=g)
    s[:, torch.randint(0, n, (n // 4,), generator=g)] = 0.0
    s[1, 100:] = 0.5
    s = s.to(dev)
    ends = torch.full((200,), n, dtype=torch.int32, device=dev)
    ends[2], ends[3] = n - 777, k + 5
    batch = si.topk(s, ends, k)
    for t in range(4):
        alone = si.topk(s[t:t + 1].contiguous(), ends[t:t + 1], k)
        assert torch.equal(alone[0], batch[t]), t
    assert torch.equal(batch[:4].long(), ref.sparse_index(s[:4], ends[:4], k))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("n,k,t", [(200000, 512, 1), (60000, 4096, 2), (8192, 512, 3), (5, 512, 1), (33000, 16, 4),
                                   (4096, 1, 2)])
def test_the_cuda_select_picks_what_the_triton_programs_pick(n, k, t):
    """Calls of few tokens select in the CUDA kernel (one launch, slices and a second launch over their picks, fewer
    and wider slices where the candidates would not fit a block's shared memory, the Triton programs where a slice
    would not): the positions a build without it gives, with ties, NaNs, -inf, rows cut short and empty rows."""
    triton_only = load("sparse-indexer", knobs={"topk": {"CUDA": 0}})
    g = torch.Generator().manual_seed(n * 7 + k)
    s = torch.randn(t, n, generator=g)
    s[:, torch.randint(0, n, (n // 3,), generator=g)] = 0.0
    s[:, torch.randint(0, n, (max(1, n // 50),), generator=g)] = float("nan")
    s[:, torch.randint(0, n, (max(1, n // 40),), generator=g)] = float("-inf")
    s[-1, : n // 2] = 2.5   # more ties at the threshold than a slice keeps
    s = s.to(dev)
    for cut in (0, 1, 3, n // 2, n):
        ends = torch.full((t,), n, dtype=torch.int32, device=dev)
        ends[0] = max(0, n - cut)
        got = si.topk(s, ends, k)
        assert torch.equal(got, triton_only.topk(s, ends, k)), (n, k, t, cut)
    if n <= 33000:
        assert torch.equal(got.long(), ref.sparse_index(s, ends, k))


@pytest.mark.kernels_ci
def test_the_triton_programs_read_the_slices_a_token_fills():
    """Slices of more scores than the CUDA select holds: the second launch reads the picks of the slices a token
    fills and no others, and a slice of k scores or fewer takes them all. The reference's picks for ends around k, a
    slice and several, with ties, NaNs and -inf, whatever lies past an end."""
    n, k = 70000, 2048
    g = torch.Generator().manual_seed(3)
    s = torch.randn(3, n, generator=g)
    s[:, torch.randint(0, n, (n // 3,), generator=g)] = 0.0
    s[:, torch.randint(0, n, (n // 50,), generator=g)] = float("nan")
    s[:, torch.randint(0, n, (n // 40,), generator=g)] = float("-inf")
    s = s.to(dev)
    for filled in ((0, 1, k - 1), (k, k + 1, 4 * k), (4 * k + 1, 5 * k, n)):
        ends = torch.tensor(filled, dtype=torch.int32, device=dev)
        assert torch.equal(si.topk(s, ends, k).long(), ref.sparse_index(s, ends, k)), filled


@pytest.mark.kernels_ci
@pytest.mark.parametrize("k", [512, 7])
def test_each_token_selects_in_the_slices_its_keys_fill(k):
    """The CUDA select's launches read on the device how many slices of 4,096 a token fills: one launch gives the list
    of a token with one, a second the others'. A captured graph's launches do so for the ends of each replay."""
    triton_only = load("sparse-indexer", knobs={"topk": {"CUDA": 0}})
    n, filled = 20000, [0, 1, 511, 4095, 4096, 4097, 8192, 20000]
    g = torch.Generator().manual_seed(k)
    s = torch.randn(len(filled), n, generator=g)
    s[:, torch.randint(0, n, (n // 3,), generator=g)] = 0.0
    s = s.to(dev)
    ends = torch.tensor(filled, dtype=torch.int32, device=dev)
    where = 4 * ends.long() + torch.arange(len(filled), device=dev) % 4
    out = torch.empty(len(filled), k + 1, dtype=torch.int32, device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        si.topk(s, ends, k, out=out, own=(where, 4))
    for turn in range(2):
        picks = triton_only.topk(s, ends, k)
        want = si.own_block(picks, where, 4)
        assert torch.equal(picks.long(), ref.sparse_index(s, ends, k)), turn
        assert torch.equal(si.topk(s, ends, k, own=(where, 4)), want), turn
        graph.replay()
        assert torch.equal(out, want), turn
        ends.copy_(ends.flip(0)), where.copy_(where.flip(0))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("fp8", [False, True])
def test_no_weights_score_as_weights_of_one(fp8):
    q, keys, scales, _, w, ends = problem(9, 32, 128, 900, seed=21, fp8=fp8)
    ones = torch.ones_like(w)
    want = si.scores(q, keys, ones, ends, key_scales=scales)
    assert torch.equal(si.scores(q, keys, None, ends, key_scales=scales).view(torch.int32), want.view(torch.int32))
    assert torch.equal(si.select(q, keys, None, ends, 64, key_scales=scales),
                       si.select(q, keys, ones, ends, 64, key_scales=scales))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("size,k", [(4, 6), (64, 512), (128, 2048)])
def test_own_block_follows_the_picks_as_torch_places_it(size, k):
    # torch's form (indexed-attention's): the token's own block where it is not complete, scattered after its picks
    g = torch.Generator().manual_seed(size + k)
    t = 97
    positions = torch.randint(-2 * size, 300 * size, (t,), generator=g)
    positions[:6] = torch.tensor([0, size - 1, size, 2 * size - 1, -1, -size - 1])
    ends = ((positions + 1) // size).clamp(min=0)
    picked = torch.full((t, k), -1, dtype=torch.int32)
    for i in range(t):
        chosen = torch.randperm(int(ends[i]), generator=g)[:k].sort().values
        picked[i, :len(chosen)] = chosen.to(torch.int32)
    tail = torch.where((positions + 1) % size != 0, positions // size, -1).to(torch.int32)
    both = torch.cat([picked, torch.full_like(tail, -1)[:, None]], dim=1)
    want = both.scatter_(1, (picked >= 0).sum(dim=1, keepdim=True), tail[:, None])
    for kind in (torch.int64, torch.int32):
        got = si.own_block(picked.to(dev), positions.to(kind).to(dev), size)
        assert got.dtype == torch.int32 and torch.equal(got.cpu(), want), kind
    assert si.own_block(picked[:0].to(dev), positions[:0].to(dev), size).shape == (0, k + 1)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("size,d", [(4, 128), (64, 128), (2, 64), (128, 576)])
def test_pooled_keys_are_the_norms_stream_sum_of_the_stacked_rows(size, d):
    # indexed-attention's form: the rows at the earlier slots gathered, the own rows stacked after them, fused-norms'
    # stream_sum of the stack; own rows read through `at` too (a step's block ends), and the gathered copy's bits
    from crit_kernels.build import load as load_kernel
    fn = load_kernel("fused-norms")
    g = torch.Generator().manual_seed(size + d)
    store = (torch.randn(5000, d, generator=g) * 3).bfloat16().to(dev)
    t = 37
    slots = torch.randint(0, 5000, (t, size - 1), generator=g).to(dev)
    raw = (torch.randn(t + 5, d, generator=g) * 3).bfloat16().to(dev)
    at = torch.randint(0, t + 5, (t,), generator=g).to(dev)
    for own, where in ((raw[:t], None), (raw, at)):
        mine = own if where is None else own.index_select(0, where)
        group = torch.cat([store.index_select(0, slots.reshape(-1)).view(t, size - 1, d), mine[:, None, :]], dim=1)
        for out_dtype in (torch.bfloat16, torch.float32):
            want = fn.stream_sum(group.contiguous(), scale=1.0 / size, out_dtype=out_dtype)
            for kind in (torch.int64, torch.int32):
                got = si.pooled_keys(store, slots.to(kind), own, 1.0 / size, out_dtype, at=where)
                assert got.dtype == out_dtype and torch.equal(got, want), (out_dtype, kind, where is None)
    assert si.pooled_keys(store, slots[:0], raw[:0], 0.5).shape == (0, d)
    with pytest.raises(ValueError):
        si.pooled_keys(store.float(), slots, raw[:t], 0.5)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("n,k,t", [(50000, 512, 1), (9000, 64, 3), (20000, 2048, 200), (5, 16, 2)])
def test_a_select_with_its_own_block_writes_own_blocks_list(n, k, t):
    # own=(positions, block): the picks and the token's own block in the select's last launch, own_block's list, on
    # the CUDA kernel (one launch and slices), the Triton programs (one pass and slices) and select's groups
    triton_only = load("sparse-indexer", knobs={"topk": {"CUDA": 0}})
    g = torch.Generator().manual_seed(n + k + t)
    s = torch.randn(t, n, generator=g)
    s[:, torch.randint(0, n, (n // 3,), generator=g)] = 0.0
    s = s.to(dev)
    size = 4
    positions = torch.randint(-2 * size, 4 * n, (t,), generator=g)
    positions[0] = 4 * n - 1 if t > 1 else 4 * n - 2   # a complete block's last position, or within one
    positions[-1] = -1 if t > 2 else positions[-1]
    ends = ((positions + 1) // size).clamp(0, n).to(torch.int32).to(dev)
    for kernel in (si, triton_only):
        for kind in (torch.int64, torch.int32):
            where = positions.to(kind).to(dev)
            want = si.own_block(kernel.topk(s, ends, k), where, size)
            got = kernel.topk(s, ends, k, own=(where, size))
            assert got.shape == (t, k + 1) and torch.equal(got, want), (kernel is si, kind)
    d, h = 128, 8
    q = (torch.randn(t, h, d, generator=g) * 0.5).bfloat16().to(dev)
    keys = (torch.randn(min(n, 3000), d, generator=g) * 0.5).bfloat16().to(dev)
    ends = ((positions + 1) // size).clamp(0, keys.shape[0]).to(torch.int32).to(dev)
    where = positions.to(dev)
    want = si.own_block(si.select(q, keys, None, ends, k, workspace_bytes=1 << 16), where, size)
    assert torch.equal(si.select(q, keys, None, ends, k, workspace_bytes=1 << 16, own=(where, size)), want)
    assert torch.equal(si.select(q, keys[:0], None, ends * 0, k, own=(where, size)),
                       si.own_block(torch.full((t, k), -1, dtype=torch.int32, device=dev), where, size))
    assert "topk" in si.OWN_BLOCK and "select" in si.OWN_BLOCK


@pytest.mark.kernels_ci
@pytest.mark.parametrize("size", [1, 4, 64, 128])
@pytest.mark.parametrize("t", [1, 7, 300])
def test_block_plan_is_torchs_arithmetic(size, t):
    # torch's form (indexed-attention's round plan): negative positions too, int32 or int64 positions and slots
    g = torch.Generator().manual_seed(size * 1000 + t)
    positions = torch.randint(-3 * size, 400 * size, (t,), generator=g)
    positions[:min(t, 5)] = torch.tensor([size - 1, 0, -1, 2 * size - 1, -size])[:min(t, 5)]
    slots = torch.randint(0, 1 << 40, (t,), generator=g)
    back = torch.arange(size - 1, 0, -1, dtype=torch.int64)
    want = (positions[:, None] - back[None, :], (positions - (size - 1)).clamp(min=0),
            torch.where((positions + 1) % size == 0, slots, -1), ((positions + 1) // size).to(torch.int32))
    for kind in (torch.int64, torch.int32):
        found = si.block_plan(positions.to(kind).to(dev), slots.to(dev), size)
        for name, got, expect in zip(("earlier", "starts", "target", "ends"), found, want):
            assert got.dtype == expect.dtype and torch.equal(got.cpu(), expect), (name, kind)
    small = slots % 1000
    assert torch.equal(si.block_plan(positions.to(dev), small.to(torch.int32).to(dev), size)[2].cpu(),
                       torch.where((positions + 1) % size == 0, small.to(torch.int32), -1))
    assert [tuple(x.shape) for x in si.block_plan(positions[:0].to(dev), slots[:0].to(dev), size)] == \
        [(0, size - 1), (0,), (0,), (0,)]
