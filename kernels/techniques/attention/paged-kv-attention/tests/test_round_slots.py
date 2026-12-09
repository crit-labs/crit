"""round_slots (a round's KV slots through its round slots' page tables, in one launch) against attention-state's torch
form: positions inside a slot's capacity, at and past it, negative ones and ones past the table, with and without
rows, over int32 and int64 inputs and a page table of a wider row stride."""
import pytest
import torch

from test_paged_kv_attention import dev, pk


def _torch(capacity, tables, slots, positions, page, dump, rows=None):
    if rows is not None:
        slots = slots.long().index_select(0, rows.long())
    slots, positions = slots.long(), positions.long()
    cap = capacity.long().index_select(0, slots)
    found = tables[slots, (positions // page).clamp(0, tables.shape[1] - 1)]
    inside = (positions >= 0) & (positions < cap)
    return torch.where(inside, found.long() * page + positions % page, dump * page)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("index", [torch.int32, torch.int64])
def test_one_launch_gives_attention_states_slots(page, index):
    g = torch.Generator().manual_seed(11)
    slots_n, table_pages, dump = 8, 40, 999
    wide = torch.randint(0, 900, (slots_n, table_pages + 3), generator=g, dtype=torch.int32)
    tables = wide[:, :table_pages].to(dev)                    # rows of stride table_pages + 3
    capacity = torch.randint(0, table_pages * page + 1, (slots_n,), generator=g).to(dev)
    capacity[0] = 0                                           # an unbound slot
    for n in (1, 7, 300, 1025):
        slots = torch.randint(0, slots_n, (n,), generator=g).to(index).to(dev)
        positions = torch.randint(-3 * page, (table_pages + 2) * page, (n,), generator=g).to(index).to(dev)
        got = pk.round_slots(capacity, tables, slots, positions, page, dump)
        assert got.dtype == torch.int64 and torch.equal(got, _torch(capacity, tables, slots, positions, page, dump))
        rows = torch.randint(0, 4, (n,), generator=g).to(index).to(dev)
        bound = torch.randint(0, slots_n, (4,), generator=g).to(index).to(dev)
        got = pk.round_slots(capacity, tables, bound, positions, page, dump, rows=rows)
        assert torch.equal(got, _torch(capacity, tables, bound, positions, page, dump, rows=rows))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("per", [1, 3, 64])
def test_one_slot_or_row_a_group_of_positions_is_the_groups_slot_repeated(per):
    # a row's positions together (an indexer's earlier positions of each token, its block ends of each row): slots or
    # rows hold one entry a group, which the kernel reads at i // per, no repeat made
    g = torch.Generator().manual_seed(per)
    page, slots_n, table_pages, dump = 16, 6, 20, 77
    tables = torch.randint(0, 70, (slots_n, table_pages), generator=g, dtype=torch.int32).to(dev)
    capacity = torch.randint(0, table_pages * page + 1, (slots_n,), generator=g).to(dev)
    for m in (1, 5):
        positions = torch.randint(-page, (table_pages + 1) * page, (m, per), generator=g).to(dev)
        slots = torch.randint(0, slots_n, (m,), generator=g).to(dev)
        got = pk.round_slots(capacity, tables, slots, positions, page, dump)
        want = _torch(capacity, tables, slots.repeat_interleave(per), positions.reshape(-1), page, dump)
        assert torch.equal(got, want)
        rows = torch.randint(0, 3, (m,), generator=g).to(dev)
        bound = torch.randint(0, slots_n, (3,), generator=g).to(dev)
        got = pk.round_slots(capacity, tables, bound, positions, page, dump, rows=rows)
        assert torch.equal(got, _torch(capacity, tables, bound, positions.reshape(-1), page, dump,
                                       rows=rows.repeat_interleave(per)))
    with pytest.raises(ValueError):
        pk.round_slots(capacity, tables, torch.zeros(2, dtype=torch.int64, device=dev),
                       torch.zeros(3, dtype=torch.int64, device=dev), page, dump)


@pytest.mark.kernels_ci
def test_no_positions_launch_nothing():
    tables = torch.zeros(2, 4, dtype=torch.int32, device=dev)
    got = pk.round_slots(torch.ones(2, dtype=torch.int64, device=dev), tables,
                         torch.zeros(0, dtype=torch.int64, device=dev), torch.zeros(0, dtype=torch.int64, device=dev),
                         16, 3)
    assert got.shape == (0,) and got.dtype == torch.int64
