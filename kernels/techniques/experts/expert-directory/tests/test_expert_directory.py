"""crit's kernel expert-directory on its own: a fill copies a plan's bundles byte for byte at every vector width and
grid (more copies than blocks, a tail shorter than the grid's words, one key into several slots, none past the count,
nothing for no copies), from mapped host memory too, a range of a longer job list (job_first) only, in a CUDA graph
too and with the range's first and count changed between replays, and refuses what it cannot copy; a plan of a fresh
directory admits the routed experts in route order into the clock's slots and lists their copies. The plans themselves are checked against
device_cache.LayerDirectory, plan for plan with the clock, the admission limits, prompt rings and recent residency, by
expert-offload's tests (tests/test_cache.py)."""
import pytest
import torch

from crit_kernels import build as kbuild

ed = kbuild.load("expert-directory")
dev = torch.device("cuda")
i32 = dict(dtype=torch.int32, device=dev)


def store_of(keys, bundle):
    k = torch.arange(keys, device=dev)
    return ((k[:, None] * 37 + torch.arange(bundle, device=dev)[None, :] * 11) % 253).to(torch.uint8)


def jobs_of(pairs):
    jobs = torch.zeros(len(pairs) + 1, 2, **i32)
    if pairs:
        jobs[:len(pairs)] = torch.tensor(pairs, **i32)
    return jobs, torch.tensor([len(pairs)], **i32)


@pytest.mark.parametrize("vector", [4, 8, 16])
@pytest.mark.parametrize("blocks", [0, 1, 7])
def test_a_fill_copies_its_bundles(vector, blocks):
    source, store = store_of(9, 4096 + 48), torch.zeros(6, 4096 + 48, dtype=torch.uint8, device=dev)
    pairs = [(8, 0), (2, 5), (4, 3)]
    jobs, count = jobs_of(pairs)
    ed.fill(source, store, jobs, count, blocks, vector, torch.empty(0, **i32))
    want = torch.zeros_like(store)
    for key, slot in pairs:
        want[slot] = source[key]
    assert torch.equal(store, want)


@pytest.mark.parametrize("vector", [4, 8, 16])
def test_a_fill_of_bundles_smaller_than_their_slot_copies_their_own_bytes(vector):
    source, store = store_of(9, 4096), torch.zeros(6, 4096, dtype=torch.uint8, device=dev)
    jobs, count = jobs_of([(8, 0), (2, 5)])
    ed.fill(source, store, jobs, count, 3, vector, torch.empty(0, **i32), 1040)
    assert torch.equal(store[0, :1040], source[8, :1040]) and torch.equal(store[5, :1040], source[2, :1040])
    assert not store[:, 1040:].any() and not store[1:5].any()


@pytest.mark.parametrize("vector", [4, 8, 16])
def test_a_fill_from_layers_packed_at_their_own_size_lands_where_its_copies_say(vector):
    # Two layers of 3 experts, bundles of 1040 and 4096 bytes one after another; the copies name rows of 64 bytes.
    spans = [(0, 1040), (3 * 1040, 4096)]
    source = torch.randint(1, 256, (3 * (1040 + 4096),), dtype=torch.uint8, device=dev)
    store = torch.zeros(200, 64, dtype=torch.uint8, device=dev)
    jobs, count = jobs_of([(1, 2), (5, 30), (2, 100)])
    ed.fill(source, store, jobs, count, 3, vector, torch.empty(0, **i32), 0,
            torch.tensor(spans, dtype=torch.int64, device=dev), 3)
    want = torch.zeros(200 * 64, dtype=torch.uint8, device=dev)
    for key, row in ((1, 2), (5, 30), (2, 100)):
        first, size = spans[key // 3]
        first += key % 3 * size
        want[row * 64:row * 64 + size] = source[first:first + size]
    assert torch.equal(store.view(-1), want)


def test_a_fill_of_a_range_copies_that_range_only():
    source, store = store_of(9, 256), torch.zeros(6, 256, dtype=torch.uint8, device=dev)
    jobs, _ = jobs_of([(1, 0), (2, 1), (3, 2), (4, 3)])
    ed.fill(source, store, jobs, torch.tensor([2], **i32), 0, 16, torch.tensor([1], **i32))
    assert torch.equal(store[1:3], source[2:4]) and not store[0].any() and not store[3:].any()


def test_a_captured_fill_replays_its_copies():
    source, store = store_of(9, 1024), torch.zeros(6, 1024, dtype=torch.uint8, device=dev)
    jobs, count = jobs_of([(3, 1), (5, 4)])
    empty = torch.empty(0, **i32)
    ed.fill(source, store, jobs, count, 0, 16, empty)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ed.fill(source, store, jobs, count, 0, 16, empty)
    store.zero_()
    jobs[:2] = torch.tensor([[7, 0], [2, 2]], **i32)   # the same addresses, new copies
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(store[0], source[7]) and torch.equal(store[2], source[2]) and not store[1].any()


def test_a_fresh_directorys_plan_admits_the_routes_in_order():
    slots, experts, keys = 4, 8, 8   # one layer: keys are the layer's experts
    key_slot = torch.full((keys + 1,), -1, **i32)
    slot_key = torch.full((slots + 1,), -1, **i32)
    slot_ref = torch.zeros(slots + 1, dtype=torch.uint8, device=dev)
    slot_pin = torch.full((slots + 1,), -1, **i32)
    state = torch.zeros(4, **i32)
    counters = torch.zeros(8, dtype=torch.int64, device=dev)
    out = torch.full((experts,), -7, **i32)
    jobs = torch.zeros(experts + 1, 2, **i32)
    count = torch.zeros(1, **i32)
    e32, e64, e8 = torch.empty(0, **i32), torch.empty(0, dtype=torch.int64, device=dev), torch.empty(0, dtype=torch.uint8,
                                                                                                    device=dev)
    ids = torch.tensor([[5, 2], [5, -1]], dtype=torch.int64, device=dev)
    ed.plan(key_slot, slot_key, slot_ref, slot_pin, state, counters, e8, e64, e32, -1, 0, experts, ids.view(-1), 2,
            e64, e64, e32, out, jobs, count, e32, e32, e32, e32, e32, False)
    torch.cuda.synchronize()
    table = out.tolist()
    assert 0 <= table[5] < slots and 0 <= table[2] < slots and table[5] != table[2]
    assert all(table[e] == -1 for e in range(experts) if e not in (2, 5))
    n = int(count.item())
    assert n == 2 and [tuple(j) for j in jobs[:n].tolist()] == [(5, table[5]), (2, table[2])]


def test_a_plan_takes_slots_of_its_layers_kind_and_names_where_they_lie():
    slots, experts, keys = 6, 4, 8
    key_slot, slot_key = torch.full((keys + 1,), -1, **i32), torch.full((slots + 1,), -1, **i32)
    slot_ref = torch.zeros(slots + 1, dtype=torch.uint8, device=dev)
    slot_pin = torch.full((slots + 1,), -1, **i32)
    state, counters = torch.zeros(4, **i32), torch.zeros(8, dtype=torch.int64, device=dev)
    place = torch.tensor([0, 10, 14, 24, 28, 38, 0], **i32)
    kinds = torch.tensor([0, 1, 0, 1, 0, 1, 255], dtype=torch.uint8, device=dev)
    e32, e64, e8 = torch.empty(0, **i32), torch.empty(0, dtype=torch.int64, device=dev), slot_ref[:0]
    out, jobs, count = torch.zeros(experts, **i32), torch.zeros(experts + 1, 2, **i32), torch.zeros(1, **i32)

    def plan(layer, ids, ring=e32):
        ed.plan(key_slot, slot_key, slot_ref, slot_pin, state, counters, e8, e64, e32, -1, layer, experts,
                torch.tensor(ids, dtype=torch.int64, device=dev), 1, e64, e64, ring, out, jobs, count, e32, e32, e32,
                e32, e32, False, place, kinds, layer)
        return out.tolist(), [tuple(j) for j in jobs[:int(count)].tolist()]
    assert plan(1, [2, 0]) == ([24, -1, 10, -1], [(6, 10), (4, 24)])
    assert plan(0, [3]) == ([-1, -1, -1, 0], [(3, 0)])
    assert slot_key.tolist() == [3, 6, -1, 4, -1, -1, -1] and state.tolist()[0::3] == [1, 4]   # a hand for each kind
    assert plan(1, [0, 1, 2, 3])[0][3] == -2 and int(state[2]) == 2   # three slots of the kind, four experts
    assert plan(0, [3, 1], torch.tensor([4], **i32)) == ([-1, 28, -1, 0], [(1, 28)])   # a prompt's ring slot


def test_a_fill_of_no_copies_writes_nothing():
    source, store = store_of(4, 512), torch.zeros(3, 512, dtype=torch.uint8, device=dev)
    jobs, _ = jobs_of([(1, 0), (2, 1)])
    ed.fill(source, store, jobs, torch.tensor([0], **i32), 0, 16, torch.empty(0, **i32))
    torch.cuda.synchronize()
    assert not store.any()


@pytest.mark.parametrize("blocks", [1, 3, 300])
def test_a_fill_of_more_copies_than_blocks_and_a_short_tail(blocks):
    # 13 copies of a bundle that is no multiple of the grid's words: each copy's tail goes word by word
    bundle = 16 * 1031
    source, store = store_of(20, bundle), torch.zeros(14, bundle, dtype=torch.uint8, device=dev)
    pairs = [(19 - i, (5 * i) % 13) for i in range(13)]
    jobs, count = jobs_of(pairs)
    for vector in (4, 8, 16):
        store.zero_()
        ed.fill(source, store, jobs, count, blocks, vector, torch.empty(0, **i32))
        want = torch.zeros_like(store)
        for key, slot in pairs:
            want[slot] = source[key]
        assert torch.equal(store, want), vector


def test_a_fill_reads_only_its_counted_copies_and_one_key_fills_several_slots():
    source, store = store_of(6, 1024), torch.zeros(5, 1024, dtype=torch.uint8, device=dev)
    jobs, _ = jobs_of([(3, 0), (3, 2), (5, 4), (1, 1)])   # the last copy is past the count
    ed.fill(source, store, jobs, torch.tensor([3], **i32), 2, 8, torch.empty(0, **i32))
    torch.cuda.synchronize()
    assert torch.equal(store[0], source[3]) and torch.equal(store[2], source[3]) and torch.equal(store[4], source[5])
    assert not store[1].any() and not store[3].any()


def test_a_captured_fill_of_a_range_follows_its_first_and_count():
    source, store = store_of(9, 2048), torch.zeros(6, 2048, dtype=torch.uint8, device=dev)
    jobs, _ = jobs_of([(1, 0), (2, 1), (3, 2), (4, 3), (5, 4)])
    first, count = torch.tensor([0], **i32), torch.tensor([1], **i32)
    ed.fill(source, store, jobs, count, 4, 16, first)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ed.fill(source, store, jobs, count, 4, 16, first)
    store.zero_()
    first.fill_(2)
    count.fill_(3)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(store[2:5], source[3:6]) and not store[:2].any() and not store[5].any()


def test_a_fill_from_mapped_host_memory_copies_its_bundles():
    # an engine's store: pinned host memory read over the link at its device address (bench.mapped_host)
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("expert_directory_bench",
                                                  pathlib.Path(__file__).resolve().parents[1] / "bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    host = store_of(7, 4096 + 16).cpu()
    found = bench.mapped_host(host, dev)
    if found is None:
        pytest.skip("this platform maps no pinned host memory for the device")
    pinned, source = found
    store = torch.zeros(4, 4096 + 16, dtype=torch.uint8, device=dev)
    pairs = [(6, 1), (0, 3), (4, 0)]
    jobs, count = jobs_of(pairs)
    for blocks in (0, 4, 32):
        store.zero_()
        ed.fill(source, store, jobs, count, blocks, 16, torch.empty(0, **i32))
        torch.cuda.synchronize()
        for key, slot in pairs:
            assert torch.equal(store[slot].cpu(), pinned[key])
        assert not store[2].any()


def test_a_fill_refuses_a_bundle_or_vector_it_cannot_copy():
    source, store = store_of(2, 256), torch.zeros(2, 256, dtype=torch.uint8, device=dev)
    jobs, count = jobs_of([(0, 0)])
    with pytest.raises(RuntimeError):
        ed.fill(source, store, jobs, count, 0, 12, torch.empty(0, **i32))
    odd = torch.zeros(2, 200, dtype=torch.uint8, device=dev)
    with pytest.raises(RuntimeError):
        ed.fill(store_of(2, 200), odd, jobs, count, 0, 16, torch.empty(0, **i32))


def test_an_exchange_swaps_slots_and_host_rows_as_the_host_answers():
    """post and exchange over one of the host's handoffs, eager and in a replayed graph: the job lists each copy's key
    and the key its slot held, the rows the host names go up and the slots' old bundles come down into them; a slot that
    held nothing leaves the row alone, no copies is no job, and a host that fails leaves every slot and says so."""
    import ctypes
    from crit_plugins.host import current, mapped
    rows, pitch, bundle, capacity, seen, answer = 5, 8192, 4096 + 48, 6, [], {"rows": [3, 0, 4], "code": 0}

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p,
                      ctypes.c_uint64)
    def serve(context, slot, payload, nbytes, error, error_bytes):
        words = (ctypes.c_int32 * (4 + 3 * capacity)).from_address(payload)
        n = words[0]
        seen.append((n, words[1], list(words[4:4 + n]), list(words[4 + capacity:4 + capacity + n])))
        words[4 + 2 * capacity:4 + 2 * capacity + n] = answer["rows"][:n]
        return answer["code"]
    memory = mapped.map_anonymous(rows * pitch)
    host = mapped.device_tensor(mapped.register(memory.address, memory.size), memory.size, dev).view(rows, pitch)
    view = mapped.host_tensor(memory.address, memory.size).view(rows, pitch)
    box = current().handoff(dev, "test", "exchange", 1, ed.job_bytes(capacity),
                            ctypes.cast(serve, ctypes.c_void_p).value)
    try:
        store, state = torch.zeros(7, bundle, dtype=torch.uint8, device=dev), torch.zeros(4, **i32)
        prior = torch.tensor([10, 11, 12, 13, -1, 15, 16, -1], **i32)
        jobs, count = jobs_of([(20, 2), (21, 4), (22, 6)])

        def step():
            ed.post(box.words(0), capacity, jobs, count, prior)
            box.join(0)
            ed.exchange(box.words(0), capacity, host, store, jobs, count, prior, state, 3)

        def fresh(seed):
            g = torch.Generator().manual_seed(seed)
            a = torch.randint(0, 256, (rows, pitch), dtype=torch.uint8, generator=g)
            b = torch.randint(0, 256, (7, bundle), dtype=torch.uint8, generator=g)
            view.copy_(a)
            store.copy_(b)
            torch.cuda.synchronize()
            return a, b

        def check(a, b, pairs, held):
            torch.cuda.synchronize()
            for slot, row in pairs:
                a_row = a[row, :bundle].clone()
                if held[slot] >= 0:
                    a[row, :bundle] = b[slot]
                b[slot] = a_row
            assert torch.equal(store.cpu(), b) and torch.equal(view, a)
        held = prior.tolist()
        a, b = fresh(1)
        step()
        check(a, b, [(2, 3), (4, 0), (6, 4)], held)
        assert seen == [(3, capacity, [20, 21, 22], [12, -1, 16])]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        for seed, pairs, answered in ((2, [(30, 1), (31, 0)], [2, 1]), (3, [(9, 5)], [0]), (4, [], [])):
            a, b = fresh(seed)
            jobs[:len(pairs)] = torch.tensor(pairs, **i32).view(-1, 2)
            count.fill_(len(pairs))
            answer["rows"], before = answered, len(seen)
            graph.replay()
            check(a, b, [(slot, row) for (_, slot), row in zip(pairs, answered)], held)
            assert len(seen) == before + bool(pairs)
        assert state.tolist() == [0, 0, 0, 0]
        a, b = fresh(5)
        count.fill_(1)
        answer.update(rows=[1], code=1)
        graph.replay()
        check(a, b, [], held)
        assert state.tolist() == [0, 0, 4, 0] and box.failed()
    finally:
        box.close()
        mapped.unregister(memory.address)
        memory.close()
