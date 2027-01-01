"""Core's prompt cache (crit_plugins.prompt_cache): the ledger over a model's pools, and the toy engine that keeps its
ended requests' sequences with it, run by Core's loader on Core's concurrent runtime."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "tests"):
    sys.path.insert(0, str(ROOT / _folder))

from core_text_fixtures import llama_files, write_files  # noqa: E402
from crit_core.engine import load  # noqa: E402
from crit_plugins.prompt_cache import PromptCache, shared  # noqa: E402
from support.engines import STEP_LIBRARY, write_package  # noqa: E402

VOCAB = 420   # the llama fixture's vocab_size, which the toy model reads from config.json


def successor(seen):
    h = 1469598103934665603
    for position, token in enumerate(seen):
        h = ((h ^ ((token + 1) * (position + 1))) * 1099511628211) % 2 ** 64
    return h % VOCAB


def oracle(prompt, output):
    rows, out = list(prompt), []
    for _ in range(output):
        out.append(successor(rows))
        rows.append(out[-1])
    return out


class Pool:
    """A pool as the ledger sees one: sequences with a length, forked whole and (a KV pool) kept to a prefix."""

    def __init__(self):
        self.lengths, self.calls = {}, []

    def open(self, sequence):
        assert sequence not in self.lengths
        self.lengths[sequence] = 0

    def close(self, sequence):
        self.calls.append(("close", sequence))
        del self.lengths[sequence]

    def fork(self, sequence, new):
        assert new not in self.lengths
        self.lengths[new] = self.lengths[sequence]
        self.calls.append(("fork", sequence, new))

    def keep(self, sequence, length):
        assert length <= self.lengths[sequence]
        self.lengths[sequence] = length

    def grow(self, sequence, length):   # the model's own writes
        self.lengths[sequence] = length


class ElasticPool(Pool):
    """A pool whose pages are an elastic range of a device (crit_plugins.memory): every position a sequence holds
    backs `per` bytes, given back to the device as the sequence closes."""

    def __init__(self, readings, memory, per=100):
        super().__init__()
        self.per, self.readings = per, readings
        self.elastic = self   # the pool's range: its memory and its backed bytes
        self.memory = memory

    @property
    def bytes(self):
        return self.per * sum(self.lengths.values())

    def close(self, sequence):
        self.readings.bytes += self.per * self.lengths[sequence]
        super().close(sequence)

    def grow(self, sequence, length):
        self.readings.bytes -= self.per * (length - self.lengths[sequence])
        super().grow(sequence, length)


class DeviceGiverTests(unittest.TestCase):
    """A prompt cache over elastic pools is two givers of the device's memory: kept sequences no prompt reused for
    IDLE_S seconds give first (before an expert cache), and also to a giver that grows back; the others give last."""

    def setUp(self):
        from crit_plugins import memory
        from test_memory import Giver, Readings
        self.memory_module = memory
        self.readings = Readings(1000)
        self.readings.total = 100_000
        self.device = memory.DeviceMemory("fake:0", self.readings)
        self.device.headroom = 0
        self.pool = ElasticPool(self.readings, self.device)
        self.cache = PromptCache([self.pool], entries=8)
        self.addCleanup(self.cache.close)
        self.now = [0.0]
        self.cache.clock = lambda: self.now[0]
        self.experts = Giver(self.readings, 5000, 100)   # an expert cache: copies, rank COPIES, that would grow
        self.device.give("experts", self.experts.release, self.experts.regrow, hungry=lambda: self.hungry)
        self.hungry = True

    def keep(self, sequence, length):
        self.cache.open(sequence, list(range(sequence * 1000, sequence * 1000 + length)))
        self.pool.grow(sequence, length)
        self.cache.retire(sequence, list(range(sequence * 1000, sequence * 1000 + length)))

    def test_an_idle_kept_prompt_gives_before_the_expert_cache_and_a_recent_one_after_it(self):
        from crit_plugins.prompt_cache import IDLE_S
        self.keep(1, 20)                        # 2,000 bytes
        self.now[0] = IDLE_S + 1                # idle now
        self.keep(2, 10)                        # 1,000 bytes, just kept
        self.readings.bytes = 0                 # the device is full
        self.assertEqual(self.device.need(1500), 2000)   # the idle prompt first: whole, 2,000 bytes
        self.assertEqual((list(self.cache.kept), self.experts.held), ([2], 5000))
        self.readings.bytes = 0
        self.assertEqual(self.device.need(500), 500)      # then the expert cache, before a prompt kept for reuse
        self.assertEqual((list(self.cache.kept), self.experts.held), ([2], 4500))
        self.readings.bytes, self.experts.held = 0, 0     # an expert cache with nothing left
        self.assertEqual(self.device.need(800), 1000)     # the recent prompt last
        self.assertEqual(list(self.cache.kept), [])
        givers = self.device.givings()
        self.assertEqual({name.split(":")[-1]: g["released"] for name, g in givers.items()},
                         {"idle": 2000, "experts": 500, str(id(self.cache)): 1000})

    def test_an_expert_cache_that_would_grow_takes_back_what_an_idle_prompt_holds(self):
        from crit_plugins.prompt_cache import IDLE_S
        self.device.serve()                     # the cache took the free bytes
        self.keep(1, 30)
        self.readings.bytes = 0                 # nothing free: the cache would take more
        self.device.settle(None)
        self.assertEqual(list(self.cache.kept), [1])   # not idle: it stays
        self.now[0] = IDLE_S + 1
        self.hungry = False
        self.device.settle(None)
        self.assertEqual(list(self.cache.kept), [1])   # idle, but no giver would take its memory: it stays
        self.hungry = True
        self.device.settle(None)                # the cache is hungry, the prompt idle: it gives, the cache grows
        self.assertEqual(list(self.cache.kept), [])
        self.assertTrue(self.device.owed)
        held = self.experts.held
        self.device.settle(None)
        self.assertEqual(self.experts.held, held + 3000)

    def test_a_closed_cache_leaves_the_device(self):
        self.cache.close()
        self.assertEqual([n for n in self.device.givers if n.startswith("prompt-cache")], [])


class Rows(Pool):
    """A row pool as the tiers see one (tier_rows, tier_stores, tier_slots, tier_take): a sequence's row at a position
    is its token's id, 8 bytes in a slot of one store [1][slots][8]. shift 1: a draft layer's rows, one behind."""
    page = 1

    def __init__(self, slots=4096, shift=0, identity="rows:int64"):
        import torch
        super().__init__()
        self.torch, self.shift, self.identity = torch, shift, identity
        self.store = torch.zeros(1, slots, 8, dtype=torch.uint8)
        self.slots, self.free = {}, list(range(slots))

    def open(self, sequence):
        super().open(sequence)
        self.slots[sequence] = []

    def grow(self, sequence, length, tokens=None):
        super().grow(sequence, length)
        held = self.slots[sequence]
        while len(held) < length:
            held.append(self.free.pop(0))
        del held[length:]
        if tokens is not None:
            for q in range(length):
                self.store[0, held[q]] = self.torch.tensor([tokens[q]], dtype=self.torch.int64).view(self.torch.uint8)

    def rows(self, sequence, count=None):
        held = self.slots[sequence][:count]
        return [int(self.store[0, s].view(self.torch.int64)) for s in held]

    def fork(self, sequence, new):
        super().fork(sequence, new)
        self.slots[new] = []
        self.grow(new, self.lengths[new], self.rows(sequence))

    def keep(self, sequence, length):
        length = min(max(length - self.shift, 0), self.lengths[sequence])   # a draft layer keeps one fewer
        super().keep(sequence, length)
        for slot in self.slots[sequence][length:]:
            self.free.append(slot)
        del self.slots[sequence][length:]

    def close(self, sequence):
        super().close(sequence)
        self.free += self.slots.pop(sequence, [])

    def export_identity(self):
        return self.identity

    def tier_rows(self, start, stop):
        return max(start - self.shift, 0), max(stop - self.shift, 0)

    def tier_stores(self):
        return [self.store]

    def tier_slots(self, sequence, start, stop):
        assert stop <= len(self.slots[sequence]), "the tiers read only rows the sequence holds"
        return self.slots[sequence][start:stop]

    def tier_take(self, sequence, length):
        assert not self.slots[sequence], "the tiers take rows for an empty sequence only"
        length = max(length - self.shift, 0)   # the prefix's positions: a draft layer holds one row fewer
        self.grow(sequence, length)
        self.calls.append(("take", sequence, length))


class States(Pool):
    """A state pool as the tiers see one (tier_views): a sequence's state is its length, in a [1][sequences][4] float32
    tensor, beside a window [1][sequences][2] of its last two lengths."""

    def __init__(self, sequences=64):
        import torch
        super().__init__()
        self.torch = torch
        self.data, self.window = torch.zeros(1, sequences, 4), torch.zeros(1, sequences, 2)
        self.index, self.free = {}, list(range(sequences))

    def open(self, sequence):
        super().open(sequence)
        self.index[sequence] = self.free.pop(0)
        self.data[:, self.index[sequence]] = 0
        self.window[:, self.index[sequence]] = 0

    def grow(self, sequence, length):
        super().grow(sequence, length)
        self.data[0, self.index[sequence]] = float(length)
        self.window[0, self.index[sequence]] = self.torch.tensor([length - 1.0, float(length)])

    def stood(self, sequence):
        return int(self.data[0, self.index[sequence], 0])

    def fork(self, sequence, new):
        super().fork(sequence, new)
        self.index[new] = self.free.pop(0)
        self.data[:, self.index[new]] = self.data[:, self.index[sequence]]
        self.window[:, self.index[new]] = self.window[:, self.index[sequence]]

    def close(self, sequence):
        super().close(sequence)
        self.free.append(self.index.pop(sequence))

    def export_identity(self):
        return "state:len"

    def tier_views(self, sequence):
        i = self.index[sequence]
        return [self.data[:, i], self.window[:, i]]


def raw_store(root, budget=1 << 24):
    """checkpoint-storage's RawStore, by path (a technique's code, as model-template mounts it)."""
    import importlib.util
    path = ROOT / "inference" / "techniques" / "memory" / "checkpoint-storage" / "code" / "raw_files.py"
    spec = importlib.util.spec_from_file_location("checkpoint_storage_raw_files", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RawStore(root, budget)


class TierTests(unittest.TestCase):
    """The prompt cache's host and disk tiers (crit_plugins.prompt_tiers.PromptTiers): a kept sequence is copied behind
    its request as blocks of its tokens' rows (blocks of 4 positions here), and a later prompt the device no longer
    holds restores from the copy instead of prefilling, where that costs less."""

    def tiers(self, **options):
        from crit_plugins.prompt_tiers import PromptTiers
        options.setdefault("host_bytes", 1 << 20)
        options.setdefault("fingerprint", "weights:w1")
        options.setdefault("block_tokens", 4)
        return PromptTiers(**options)

    def cache(self, pools, states=(), **options):
        cache = PromptCache(pools, states=list(states), **options)
        self.addCleanup(cache.close)
        if cache.tiers is not None:
            cache.tiers.arena.wait()
        return cache

    def serve(self, cache, pools, sequence, prompt, output=()):
        reused = cache.open(sequence, prompt)
        for pool in pools:
            if reused:
                self.assertEqual(pool.rows(sequence, reused - pool.shift if reused > pool.shift else 0),
                                 list(prompt[pool.shift:reused]) if pool.shift else list(prompt[:reused]),
                                 "the rows restored are the prompt's")
        tokens = list(prompt) + list(output)
        for pool in pools:
            pool.grow(sequence, len(tokens) - pool.shift, tokens[pool.shift:])
        cache.retire(sequence, tokens)
        return reused

    def test_a_kept_sequence_is_copied_behind_its_request_and_restored_once_the_device_lets_it_go(self):
        pool, draft = Rows(), Rows(shift=1, identity="mtp:rows")
        cache = self.cache([pool, draft], entries=1, tiers=self.tiers())
        tiers = cache.tiers
        prompt = list(range(10, 21))                      # 11 tokens: blocks of 4, 4, then 3 with its output
        self.serve(cache, [pool, draft], 1, prompt, [1, 2])
        self.assertEqual(tiers.counted["spilled_blocks"], 4, "copied as it was kept, before any eviction")
        self.serve(cache, [pool, draft], 2, [3, 3, 3, 3], [4])   # one entry: the first leaves the device
        turn = prompt + [1, 2, 0, 9]
        self.assertEqual(self.serve(cache, [pool, draft], 3, turn, [7]), 13)   # what turn 1 kept, into its block
        self.assertIn(("take", 3, 13), pool.calls)
        self.assertIn(("take", 3, 12), draft.calls, "a draft layer's rows sit one behind")
        found = cache.telemetry()["prompt_cache"]
        self.assertEqual((found["restored_tokens"], found["tiers"]["restored_host"]), (13, 1))
        # Turn 3's copy added only the blocks turn 1's lacked.
        self.assertEqual(tiers.counted["present_blocks"], 3)
        # A prompt the device holds better than the tiers reuses the device's.
        self.assertEqual(self.serve(cache, [pool, draft], 4, turn + [7, 5, 5], []), 16)
        self.assertEqual(cache.telemetry()["prompt_cache"]["tiers"]["restored_host"], 1)

    def test_a_prompt_resumes_inside_a_block_and_conversations_share_their_head(self):
        pool = Rows()
        cache = self.cache([pool], entries=1, tiers=self.tiers())
        head = [7, 7, 7, 7, 8, 8, 8, 8]                   # a system prompt: two blocks
        self.serve(cache, [pool], 1, head + [1, 2, 3, 4, 5])
        before = cache.tiers.counted["spilled_blocks"]
        self.serve(cache, [pool], 2, head + [9, 9])       # its head's blocks were copied once
        self.assertEqual(cache.tiers.counted["spilled_blocks"] - before, 1)
        self.serve(cache, [pool], 3, [0, 0])
        self.assertEqual(self.serve(cache, [pool], 4, head + [1, 2, 6, 6]), 10)   # into the first one's third block

    def test_copies_go_to_disk_and_outlive_the_engine(self):
        with tempfile.TemporaryDirectory() as root:
            pool = Rows()
            tiers = self.tiers(host_bytes=0, disk=raw_store(root))   # no host tier: the arena carries copies to disk
            cache = self.cache([pool], entries=1, tiers=tiers)
            self.serve(cache, [pool], 1, list(range(30, 39)), [1])
            self.serve(cache, [pool], 2, [3, 3, 3], [4])
            tiers.wait()
            self.assertEqual(tiers.telemetry()["disk"]["blocks"], 4)
            self.assertEqual(tiers.telemetry()["host"]["blocks"], 0, "no host tier keeps nothing in host memory")
            # Another engine of the same fingerprint, a new process: it finds the copy on disk.
            again = Rows()
            fresh = self.cache([again], entries=1, tiers=self.tiers(host_bytes=0, disk=raw_store(root)))
            self.assertEqual(self.serve(fresh, [again], 1, list(range(30, 39)) + [1, 5, 5], []), 10)
            self.assertEqual(fresh.telemetry()["prompt_cache"]["tiers"]["restored_disk"], 1)
            # Other weights: their copies are not these rows.
            other = Rows()
            elsewhere = self.cache([other], tiers=self.tiers(disk=raw_store(root), fingerprint="weights:w2"))
            self.assertEqual(self.serve(elsewhere, [other], 1, list(range(30, 39)) + [1, 5], []), 0)
            for done in (cache, fresh, elsewhere):   # their writes settle before the folder goes
                done.close()

    def test_an_engine_keys_its_copies_once_it_has_settled_whenever_its_first_request_comes(self):
        # An engine's fingerprint stands once the captures it leaves for after its load are done: what is kept before
        # then is copied after, under the key the engine's next start finds it by; a warm request's never.
        from unittest import mock
        from crit_plugins import memory
        long, said = list(range(30, 39)), []
        with tempfile.TemporaryDirectory() as root, mock.patch.object(memory.of("cpu"), "serving", False):
            pool = Rows()
            cache = self.cache([pool], entries=2, tiers=self.tiers(
                host_bytes=0, disk=raw_store(root), fingerprint=lambda: said[-1] if said else None))
            self.serve(cache, [pool], 1, [8, 8, 8, 8])                 # a warm request of the load
            memory.of("cpu").serving = True
            self.serve(cache, [pool], 2, long, [1])
            self.serve(cache, [pool], 3, [3, 3, 3], [4])               # nothing is keyed yet, nothing restored
            self.assertEqual((cache.tiers.counted["spilled_blocks"], list(cache.tiers.deferred)), (0, [2, 3]))
            said.append("settled")
            self.serve(cache, [pool], 4, [9, 9])                       # the first call after it copies what is kept
            cache.tiers.wait()
            self.assertEqual((cache.tiers.deferred, cache.tiers.telemetry()["disk"]["blocks"]), ({}, 5))
            again = Rows()
            fresh = self.cache([again], entries=1, tiers=self.tiers(
                host_bytes=0, disk=raw_store(root), fingerprint=lambda: "settled"))
            self.assertEqual(self.serve(fresh, [again], 1, long + [1, 5, 5], []), 10)
            for done in (cache, fresh):   # their writes settle before the folder goes
                done.close()

    def test_a_copy_larger_than_the_disk_tiers_arena_reaches_disk_and_restores_through_it(self):
        # Without a host tier the arena is one device's worth of pools (8 blocks' regions here), carrying copies to
        # and from the disk: a copy that finds it full is taken up again once the writer gave regions back, and a
        # restore streams its blocks through a few regions, whatever the copy's length.
        with tempfile.TemporaryDirectory() as root:
            pool = Rows(slots=4096)                                   # 32 KiB of rows: eight 4 KiB regions
            tiers = self.tiers(host_bytes=0, disk=raw_store(root))
            cache = self.cache([pool], entries=8, tiers=tiers)
            long = list(range(500, 548))                              # 12 blocks: more than the arena holds
            self.serve(cache, [pool], 1, long)
            self.assertGreater(tiers.counted["no_room"], 0)
            for turn in range(4):                                     # later calls take the copy up again
                tiers.wait()
                self.serve(cache, [pool], 2 + turn, [9, turn])
            tiers.wait()
            self.assertEqual(tiers.telemetry()["disk"]["blocks"], 12 + 4)
            self.assertNotIn(1, tiers.deferred)
            cache.evict()                                             # the device lets the long one go
            self.assertEqual(self.serve(cache, [pool], 9, long + [0]), 48)
            self.assertEqual(tiers.counted["restored_disk"], 1)
            self.assertLessEqual(tiers.arena.used, tiers.arena.budget)
            cache.close()

    def test_past_the_disk_budget_a_copy_loses_its_end_first(self):
        # The writer writes a copy's deepest blocks first and the store drops the least recently used files first, so
        # what stays of an older copy past the budget is its head, which still restores.
        with tempfile.TemporaryDirectory() as root:
            pool = Rows()
            tiers = self.tiers(host_bytes=0, disk=raw_store(root, budget=6 * 8192))   # six block files
            cache = self.cache([pool], entries=1, tiers=tiers)
            self.serve(cache, [pool], 1, list(range(300, 316)))   # four blocks
            tiers.wait()
            self.serve(cache, [pool], 2, list(range(400, 416)))   # four more: two of the first copy's go
            tiers.wait()
            self.assertEqual(tiers.telemetry()["disk"]["blocks"], 6)
            self.assertEqual(self.serve(cache, [pool], 3, list(range(300, 316)) + [0]), 8, "its head restores")
            cache.close()

    def test_a_copy_gone_before_its_restore_matches_the_tiers_again(self):
        pool = Rows()
        cache = self.cache([pool], entries=1, tiers=self.tiers())
        self.serve(cache, [pool], 1, list(range(60, 70)))
        self.serve(cache, [pool], 2, [1, 1])
        real, calls = cache.tiers.restore, []

        def first_gone(sequence, plan):
            calls.append(plan["length"])
            if len(calls) == 1:
                raise ValueError("a copy the plan named is gone")
            return real(sequence, plan)
        cache.tiers.restore = first_gone
        self.assertEqual(self.serve(cache, [pool], 3, list(range(60, 70)) + [0]), 10)
        self.assertEqual((calls, cache.tiers.counted["restore_failed"]), ([10, 10], 1))

    def test_past_the_host_budget_the_least_recently_used_blocks_go(self):
        pool = Rows()
        tiers = self.tiers(host_bytes=3 * 4096)           # three blocks' room
        cache = self.cache([pool], entries=1, tiers=tiers)
        self.serve(cache, [pool], 1, list(range(100, 108)))   # two blocks
        self.serve(cache, [pool], 2, list(range(200, 208)))   # two more: the oldest copy's deepest block leaves
        self.assertEqual(tiers.counted["host_dropped"], 1)
        self.assertEqual(self.serve(cache, [pool], 3, list(range(100, 108)) + [0]), 4,
                         "what stays of a copy is a prefix: its head restores, its end prefills")

    def marked(self, cache, kv, state, sequence, prompt, mark, output=(), past=3):
        """A model-template-like request: the prompt marked at `mark` (the model's hidden there as the payload),
        rounds decoding `past` positions on with its state, retired kept to its prompt with stands False."""
        import torch
        reused = cache.open(sequence, prompt)
        if reused < mark:
            kv.grow(sequence, mark, prompt)
            state.grow(sequence, mark)
            cache.mark(sequence, mark, payload={"hidden": torch.full((2,), float(mark)), "row": mark})
        kv.grow(sequence, len(prompt), list(prompt) + list(output))
        state.grow(sequence, len(prompt) + past)
        cache.retire(sequence, list(prompt), stands=False)
        return reused

    def test_a_recurrent_models_marks_are_copied_with_their_states_and_payloads_and_restore_there(self):
        import torch
        kv, state = Rows(), States()
        cache = self.cache([kv], [state], entries=1, marks=2, tiers=self.tiers())
        self.assertIn("state:len", cache.tiers.identity)
        self.marked(cache, kv, state, 1, [5, 6, 7, 8, 9, 4], mark=5)
        self.marked(cache, kv, state, 2, [3, 3, 3, 3], mark=2)   # one entry: the first leaves the device
        self.assertEqual(cache.open(3, [5, 6, 7, 8, 9, 1, 1]), 5)   # its mark, the deepest place it still shares
        self.assertEqual((kv.rows(3), state.stood(3)), ([5, 6, 7, 8, 9], 5))
        payload = cache.resumed(3)
        self.assertTrue(torch.equal(payload["hidden"], torch.full((2,), 5.0)))
        self.assertEqual(payload["row"], 5)
        self.assertIn(5, cache.live[3], "the restored sequence holds the place it resumed from as a mark")
        self.assertEqual(state.stood(cache.live[3][5].name), 5)
        self.assertEqual(cache.open(4, [5, 6, 7, 9, 9]), 0)   # shares 3 tokens: its state stood at none of them
        self.assertEqual(cache.telemetry()["prompt_cache"]["tiers"]["restored_host"], 1)

    def test_a_place_larger_than_its_staging_restores_run_by_run(self):
        from crit_plugins import prompt_tiers
        stage = prompt_tiers.STAGE
        self.addCleanup(setattr, prompt_tiers, "STAGE", stage)
        prompt_tiers.STAGE = 8   # two of a state's four values a run
        self.test_a_recurrent_models_marks_are_copied_with_their_states_and_payloads_and_restore_there()

    def test_a_places_runs_hold_every_byte_once_within_the_staging(self):
        import torch
        from crit_plugins.prompt_tiers import _bytes_as, _runs
        tensors = [torch.randn(3, 1, 5, 7), torch.randn(6).to(torch.bfloat16), torch.randn(2, 9), torch.randn(1)]
        parts, at = [], 0
        for tensor in tensors:
            parts.append((at, tuple(tensor.shape), str(tensor.dtype)))
            at += -(-tensor.numel() * tensor.element_size() // 16) * 16
        whole = torch.zeros(at, dtype=torch.uint8)
        for (offset, _, _), tensor in zip(parts, tensors):
            _bytes_as(whole, offset, tensor).copy_(tensor)
        for most in (4, 24, 100, 1 << 20):
            with self.subTest(most=most):
                copied, last, runs = torch.zeros_like(whole), 0, 0
                for start, stop, pieces in _runs(parts, tensors, most):
                    self.assertLessEqual(stop - start, most)
                    self.assertGreaterEqual(start, last, "the runs follow each other")
                    buffer = torch.zeros(stop - start, dtype=torch.uint8)
                    for offset, piece in pieces:
                        _bytes_as(buffer, offset - start, piece).copy_(piece)
                    copied[start:stop], last, runs = buffer, stop, runs + 1
                self.assertTrue(torch.equal(copied, whole))
                self.assertEqual(runs == 1, most == 1 << 20)

    def test_a_recurrent_models_places_on_disk_outlive_the_engine(self):
        with tempfile.TemporaryDirectory() as root:
            kv, state = Rows(), States()
            tiers = self.tiers(host_bytes=0, disk=raw_store(root))
            cache = self.cache([kv], [state], entries=1, tiers=tiers)
            self.marked(cache, kv, state, 1, [5, 6, 7, 8, 9, 4], mark=5)
            self.marked(cache, kv, state, 2, [3, 3, 3, 3], mark=2)
            tiers.wait()
            self.assertEqual(tiers.telemetry()["disk"]["stands"], 2)
            kv2, state2 = Rows(), States()
            fresh = self.cache([kv2], [state2], tiers=self.tiers(disk=raw_store(root)))
            self.assertEqual(fresh.open(1, [5, 6, 7, 8, 9, 4, 0]), 5)
            self.assertEqual((kv2.rows(1), state2.stood(1), fresh.resumed(1)["row"]), ([5, 6, 7, 8, 9], 5, 5))
            # A KV-only engine's copies and a recurrent one's are told apart by their pools' identities.
            plain = self.cache([Rows()], tiers=self.tiers(disk=raw_store(root)))
            self.assertEqual(plain.open(1, [5, 6, 7, 8, 9, 4, 0]), 0)
            for done in (cache, fresh, plain):
                done.close()

    def test_a_stand_and_the_block_ending_where_it_stands_are_read_apart(self):
        # The stand at 5 and the block [4, 5) share a key: a restore waits for each one's own read (the block's
        # here slower than the stand's), and the host keeps both.
        import time
        with tempfile.TemporaryDirectory() as root:
            kv, state = Rows(), States()
            tiers = self.tiers(host_bytes=0, disk=raw_store(root))
            cache = self.cache([kv], [state], entries=1, tiers=tiers)
            self.marked(cache, kv, state, 1, [5, 6, 7, 8, 9, 4], mark=5)
            self.marked(cache, kv, state, 2, [3, 3, 3, 3], mark=2)
            tiers.wait()
            store = raw_store(root)
            reading = store.read

            def slow(name, into):
                if name.endswith(".b"):
                    time.sleep(0.05)
                return reading(name, into)
            store.read = slow
            kv2, state2 = Rows(), States()
            fresh = self.cache([kv2], [state2], tiers=self.tiers(disk=store))
            self.assertEqual(fresh.open(1, [5, 6, 7, 8, 9, 4, 0]), 5)
            self.assertEqual((kv2.rows(1), state2.stood(1)), ([5, 6, 7, 8, 9], 5))
            found = fresh.tiers.telemetry()["host"]
            self.assertEqual((found["blocks"], found["stands"]), (2, 1))
            for done in (cache, fresh):
                done.close()

    def test_a_restore_that_would_cost_more_than_its_prefill_prefills(self):
        pool = Rows()
        seconds = {"prefill": 1.0}
        tiers = self.tiers(prefill=lambda start, stop: seconds["prefill"] * (stop - start))
        cache = self.cache([pool], entries=1, tiers=tiers)
        self.serve(cache, [pool], 1, list(range(40, 50)))
        self.serve(cache, [pool], 2, [1, 1])
        tiers.bandwidth["host_to_device"] = 1e9        # what this machine measured
        seconds["prefill"] = 1e-12                      # a prefill cheaper than the copy
        self.assertEqual(self.serve(cache, [pool], 3, list(range(40, 50)) + [0]), 0)
        self.assertEqual(tiers.counted["recomputed"], 1)
        seconds["prefill"] = 1.0
        self.serve(cache, [pool], 4, [2, 2])
        self.assertEqual(self.serve(cache, [pool], 5, list(range(40, 50)) + [0]), 10)

    def test_a_kept_sequence_closes_only_after_the_copies_reading_it(self):
        # A copy still in flight reads the sequence's pages: before the cache closes it (and its pages go to another
        # request), the tiers wait for that copy: on the host where a pool's freed memory may go elsewhere.
        pool = Rows()
        cache = self.cache([pool], entries=1, tiers=self.tiers())
        order = []

        class Pending:
            def query(self):
                return False

            def synchronize(self):
                order.append("waited")

        from crit_plugins.prompt_tiers import _Job
        job = _Job("spill")
        job.event = Pending()
        self.serve(cache, [pool], 1, [1, 2, 3, 4, 5])
        cache.tiers.reading[1] = job
        cache.tiers.host_reuse = True
        closing = pool.close
        pool.close = lambda sequence: (order.append(("close", sequence)), closing(sequence))
        self.serve(cache, [pool], 2, [6, 6])
        self.assertEqual(order[:2], ["waited", ("close", 1)])
        self.assertEqual(cache.tiers.counted["waits_host"], 1)

    def test_a_host_budget_too_small_for_a_block_pins_nothing_and_says_why(self):
        pool = Rows()
        cache = self.cache([pool], entries=1, tiers=self.tiers(host_bytes=1000))   # a block here is 4 KiB
        self.assertIsNone(cache.tiers, "tiers that could hold nothing leave the cache without tiers")
        self.assertIn("holds no block", cache.tiers_off)
        self.serve(cache, [pool], 1, list(range(10, 19)), [1])
        self.serve(cache, [pool], 2, [3, 3, 3], [4])
        self.assertEqual(self.serve(cache, [pool], 3, list(range(10, 19)) + [1, 5], []), 0, "served as without tiers")
        cache = self.cache([Rows()], entries=1, tiers=self.tiers(host_bytes=0))
        self.assertIsNone(cache.tiers)
        self.assertIn("0 bytes", cache.tiers_off)
        with tempfile.TemporaryDirectory() as root:   # with a disk the tiers still run, through a transit arena
            tiers = self.tiers(host_bytes=1000, disk=raw_store(root))
            cache = self.cache([Rows()], entries=1, tiers=tiers)
            self.assertIs(cache.tiers, tiers)
            self.assertEqual(tiers.host_bytes, 0)
            self.assertIn("holds no block", tiers.telemetry()["host"]["refused"])
            cache.close()

    def test_closing_gives_the_arena_back_so_engines_loaded_one_after_another_hold_one_arena(self):
        for _ in range(20):
            pool = Rows()
            cache = self.cache([pool], entries=1, tiers=self.tiers(host_bytes=8 << 20))
            tiers = cache.tiers
            self.serve(cache, [pool], 1, list(range(10, 19)), [1])
            self.serve(cache, [pool], 2, [3, 3, 3], [4])
            tiers.wait()
            slabs = list(tiers.arena.slabs)
            self.assertTrue(slabs and tiers.arena.allocated == 8 << 20)
            cache.close()
            self.assertEqual((tiers.arena.slabs, tiers.arena.allocated, tiers.arena.used), ([], 0, 0))
            self.assertTrue(all(s.memory.closed for s in slabs), "every slab's memory unmapped, none left to the "
                                                                 "process's exit")

    def test_every_pool_must_give_its_rows_and_none_may_be_a_ring(self):
        from crit_plugins.prompt_tiers import PromptTiers
        with self.assertRaises(ValueError):
            PromptCache([Rows()], states=[Pool()], tiers=self.tiers())
        with self.assertRaises(ValueError):
            PromptCache([Rows(), Pool()], tiers=self.tiers())
        ring = Rows()
        ring.sliding = 128
        with self.assertRaises(ValueError):
            PromptCache([ring], tiers=self.tiers())
        with self.assertRaises(ValueError):
            PromptTiers(fingerprint="")
        asked = []
        lazy = PromptTiers(host_bytes=1 << 20, fingerprint=lambda: asked.append(1) or "late")
        self.assertEqual(asked, [], "a callable fingerprint is not asked when the tiers are made")
        self.assertEqual((lazy.fingerprint, lazy.fingerprint, asked), ("late", "late", [1]))
        pool = Rows()
        cache = PromptCache([pool], entries=1)   # no tiers: an evicted sequence is gone
        self.serve(cache, [pool], 1, [5, 6, 7], [1])
        self.serve(cache, [pool], 2, [3, 3], [4])
        self.assertEqual(self.serve(cache, [pool], 3, [5, 6, 7, 1, 0], []), 0)


def kv_pool_class():
    """attention-state's KVPool, by path (a plugin's code, as an engine loads it)."""
    import importlib.util
    path = ROOT / "inference" / "techniques" / "attention" / "attention-state" / "code" / "pages.py"
    spec = importlib.util.spec_from_file_location("attention_state_pages", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KVPool


class CudaTierTests(unittest.TestCase):
    """The tiers on a CUDA device: copies on side streams, pinned arena, the engine's stream waiting on them."""

    def setUp(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("needs a CUDA device")
        self.torch = torch

    def test_rows_copied_behind_restore_bit_for_bit_after_their_pages_were_evicted_and_written_over(self):
        torch = self.torch
        from crit_plugins.prompt_tiers import PromptTiers
        class Behind:
            """A second pool whose rows sit one position behind (a draft layer's, as model-template's MTP rows)."""

            def __init__(self, pool):
                self.pool = pool
                self.open, self.close, self.fork = pool.open, pool.close, pool.fork
                self.tier_stores, self.tier_slots = pool.tier_stores, pool.tier_slots

            def tier_take(self, sequence, length):
                self.pool.tier_take(sequence, max(length - 1, 0))

            def keep(self, sequence, length):
                self.pool.keep(sequence, min(max(length - 1, 0), self.pool.length(sequence)))

            def export_identity(self):
                return "behind:" + self.pool.export_identity()

            def tier_rows(self, start, stop):
                return max(start - 1, 0), max(stop - 1, 0)

        for dtype in ("bf16", "fp8:row"):
            pool = kv_pool_class()([0, 1, 2], 4, 128, 8192, "cuda", dtype, page=16)
            draft = kv_pool_class()([0], 2, 64, 8192, "cuda", dtype, page=16)
            tiers = PromptTiers(host_bytes=1 << 28, fingerprint="weights:w1", block_tokens=256)
            cache = PromptCache([pool, Behind(draft)], entries=1, tiers=tiers)
            tiers.arena.wait()
            prompt = list(range(1, 3001))
            cache.open("a", prompt)
            pool.tier_take("a", len(prompt))
            draft.tier_take("a", len(prompt) - 1)
            for store in pool.tier_stores() + draft.tier_stores():   # rows: noise, written on the engine's stream
                store.copy_(torch.randint(0, 255, store.shape, dtype=torch.uint8, device="cuda"))
            index = pool.tier_slots("a", 0, len(prompt)).cuda()
            saved = [store.index_select(1, index) for store in pool.tier_stores()]
            index = draft.tier_slots("a", 0, len(prompt) - 1).cuda()
            saved_draft = [store.index_select(1, index) for store in draft.tier_stores()]
            cache.retire("a", prompt)                       # copied behind, on the side stream
            cache.open("b", [9] * 5000)                     # one entry: "a" leaves as "b" retires
            pool.tier_take("b", 5000)
            draft.tier_take("b", 4999)
            cache.retire("b", [9] * 5000)
            for store in pool.tier_stores() + draft.tier_stores():   # every page written over on the engine's stream
                store.fill_(7)
            self.assertEqual(cache.open("c", prompt + [5]), len(prompt))
            index = pool.tier_slots("c", 0, len(prompt)).cuda()
            with self.subTest(dtype=dtype):
                for store, before in zip(pool.tier_stores(), saved):
                    self.assertTrue(torch.equal(store.index_select(1, index), before))
                index = draft.tier_slots("c", 0, len(prompt) - 1).cuda()
                for store, before in zip(draft.tier_stores(), saved_draft):
                    self.assertTrue(torch.equal(store.index_select(1, index), before), "the rows one behind too")
                found = tiers.telemetry()
                self.assertEqual((found["restored_host"], found["restored_tokens"]), (1, len(prompt)))
                self.assertGreater(found["bandwidth_gbps"]["device_to_host"] or 0, 0)
            cache.close()

    def test_a_place_larger_than_its_staging_restores_bit_for_bit_and_keeps_only_that_staging(self):
        torch = self.torch
        from crit_plugins import prompt_tiers
        self.addCleanup(setattr, prompt_tiers, "STAGE", prompt_tiers.STAGE)
        prompt_tiers.STAGE = 1 << 20

        class Wide(States):
            """A state of 6 MiB in two tensors, noise."""

            def __init__(self):
                super().__init__(4)
                self.data = torch.randn(3, 4, 1 << 18, device="cuda")
                self.window = torch.randn(1, 4, 3 << 19, device="cuda").to(torch.bfloat16)

            def open(self, sequence):
                Pool.open(self, sequence)
                self.index[sequence] = self.free.pop(0)

            def grow(self, sequence, length):
                Pool.grow(self, sequence, length)

        pool, state = kv_pool_class()([0], 2, 64, 4096, "cuda", "bf16", page=16), Wide()
        tiers = prompt_tiers.PromptTiers(host_bytes=1 << 28, fingerprint="weights:w1", block_tokens=256)
        cache = PromptCache([pool], states=[state], entries=1, tiers=tiers)
        self.addCleanup(cache.close)
        tiers.arena.wait()
        prompt = list(range(1, 1001))
        for name, tokens in (("a", prompt), ("b", [9] * 1000)):   # one entry: "a" leaves as "b" retires
            cache.open(name, tokens)
            pool.tier_take(name, len(tokens))
            state.grow(name, len(tokens))
            if name == "a":
                saved = [view.clone() for view in state.tier_views("a")]
            cache.retire(name, tokens)
        state.data.fill_(7)
        state.window.fill_(7)
        self.assertEqual(cache.open("c", prompt + [5]), len(prompt))
        for view, before in zip(state.tier_views("c"), saved):
            self.assertTrue(torch.equal(view, before))
        self.assertLessEqual(max(buffer.numel() for buffer in tiers._staging.values()), 1 << 20)

    def test_closed_tiers_unregister_and_unmap_their_arena_so_engines_one_after_another_pin_one_arena(self):
        from crit_plugins.prompt_tiers import PromptTiers

        def resident():
            try:
                with open("/proc/self/status") as status:
                    return next(int(line.split()[1]) << 10 for line in status if line.startswith("VmRSS:"))
            except (OSError, StopIteration):
                return None
        budget, first = 1 << 30, None
        for _ in range(4):
            pool = kv_pool_class()([0, 1], 2, 64, 4096, "cuda", "bf16", page=16)
            tiers = PromptTiers(host_bytes=budget, fingerprint="weights:w1", block_tokens=256)
            cache = PromptCache([pool], entries=1, tiers=tiers)
            self.assertEqual(tiers.arena.target, tiers.arena.slab, "a slab at the load, more as copies ask")
            tiers.arena.want(budget)                       # grown whole, as a long session's copies make it
            tiers.tick()                                   # registered at the first call, as a warm-up does
            slabs = list(tiers.arena.slabs)
            self.assertEqual(sum(s.size for s in slabs), budget)
            self.assertTrue(all(s.registered for s in slabs), "registered with the driver")
            cache.close()
            self.assertEqual((tiers.arena.slabs, tiers.arena.allocated), ([], 0))
            self.assertTrue(all(s.memory.closed for s in slabs), "every slab unregistered and unmapped")
            first = resident() if first is None else first
        last = resident()
        if first is not None and last is not None:
            self.assertLess(last - first, budget // 2, "four engines' arenas did not pile up in the process")

    def test_a_paced_copy_trickles_until_the_engine_needs_it_then_runs_at_once(self):
        # Beside a running request the copy thread rests between chunks (the link busy COPY_SHARE of the time); an
        # eviction of the sequence it reads has the rest submitted at once, and the restore afterwards is bit for bit.
        # Once no request runs, a paced copy goes at once.
        import time
        torch = self.torch
        from crit_plugins.prompt_tiers import PromptTiers
        pool = kv_pool_class()([0, 1, 2], 4, 128, 8192, "cuda", "bf16", page=16)
        tiers = PromptTiers(host_bytes=1 << 28, fingerprint="weights:w1", block_tokens=256)
        cache = PromptCache([pool], entries=1, tiers=tiers)
        tiers.arena.wait()
        tiers.bandwidth["device_to_host"] = 1e6   # a link this slow: seconds of rest after every chunk
        prompt = list(range(1, 3001))
        cache.open("a", prompt)
        pool.tier_take("a", len(prompt))
        for store in pool.tier_stores():
            store.copy_(torch.randint(0, 255, store.shape, dtype=torch.uint8, device="cuda"))
        index = pool.tier_slots("a", 0, len(prompt)).cuda()
        saved = [store.index_select(1, index) for store in pool.tier_stores()]
        cache.open("x", [3] * 10)                         # a request running beside the copy
        cache.retire("a", prompt)
        job = tiers.reading["a"]
        self.assertTrue(job.paced)
        time.sleep(0.2)
        self.assertFalse(job.submitted.is_set(), "still resting between its chunks")
        t0 = time.perf_counter()
        cache.open("b", [9] * 5000)                       # "a" leaves: its copy is hurried
        pool.tier_take("b", 5000)
        cache.retire("b", [9] * 5000)
        self.assertTrue(job.submitted.is_set())
        self.assertLess(time.perf_counter() - t0, 2.0)
        paced = tiers.reading["b"]
        self.assertTrue(paced.paced)
        cache.retire("x", None)                           # none runs now: the rest of "b"'s copy at once
        paced.submitted.wait(2.0)
        self.assertTrue(paced.submitted.is_set())
        tiers.bandwidth["device_to_host"] = None
        for store in pool.tier_stores():
            store.fill_(7)
        self.assertEqual(cache.open("c", prompt + [5]), len(prompt))
        index = pool.tier_slots("c", 0, len(prompt)).cuda()
        for store, before in zip(pool.tier_stores(), saved):
            self.assertTrue(torch.equal(store.index_select(1, index), before))
        cache.close()


class ArenaTests(unittest.TestCase):
    def test_regions_are_aligned_within_the_budget_and_freed_ones_join_again(self):
        from crit_plugins.prompt_tiers import ALIGN, HostArena
        arena = HostArena(5 * ALIGN, slab=2 * ALIGN)
        self.addCleanup(arena.close)
        arena.want(1)
        arena.wait()
        self.assertEqual(arena.allocated, 2 * ALIGN, "grown by slabs, to what was asked")
        a, b = arena.allocate(100), arena.allocate(ALIGN)
        self.assertEqual((a.nbytes, a.address % ALIGN, b.offset), (ALIGN, 0, ALIGN))
        self.assertIsNone(arena.allocate(1), "no room left in the slabs there are")
        self.assertTrue(arena.growing(), "a slab more on its way for it")
        arena.wait()
        self.assertEqual(arena.allocated, 4 * ALIGN, "grown by one slab, as a copy asked")
        self.assertEqual(arena.allocate(1).slab, arena.slabs[1])
        arena.free(a)
        arena.free(b)
        self.assertEqual(arena.allocate(2 * ALIGN).offset, 0, "two freed neighbours are one region again")
        arena.want(10 * ALIGN)
        arena.wait()
        self.assertEqual(arena.allocated, 5 * ALIGN, "never past the budget")
        self.assertIsNone(arena.allocate(5 * ALIGN))
        self.assertFalse(arena.growing(), "at its budget: no room on its way (the tiers drop older copies instead)")
        region = arena.allocate(ALIGN)
        region.view()[:3] = b"abc"
        self.assertEqual(bytes(region.tensor[:3].tolist()), b"abc")

        class Busy:
            done = False

            def query(self):
                return self.done
        event = Busy()
        arena.free(region, event)                    # a copy still reads it: it waits
        used = arena.used
        arena.allocate(ALIGN)
        self.assertEqual(arena.used, used + ALIGN)
        event.done = True
        arena.allocate(ALIGN)                        # reclaimed first, then reused
        self.assertEqual(arena.used, used + ALIGN)


class LedgerTests(unittest.TestCase):
    def serve(self, cache, pools, sequence, prompt, output=(), allow=True, marks=()):
        reused = cache.open(sequence, prompt, allow)
        for position in marks:
            for pool in pools:
                pool.grow(sequence, position)
            cache.mark(sequence, position)
        tokens = list(prompt) + list(output)
        for pool in pools:
            pool.grow(sequence, len(tokens))
        cache.retire(sequence, tokens)
        return reused

    def test_a_prompt_that_begins_as_a_kept_sequence_reuses_the_shared_prefix(self):
        pool = Pool()
        cache = PromptCache([pool])
        self.assertEqual(self.serve(cache, [pool], 1, [5, 6, 7, 8], [9, 9]), 0)
        # The next turn: the first prompt, another reply in its place, more text. They share the first prompt.
        self.assertEqual(cache.open(2, [5, 6, 7, 8, 3, 3, 4]), 4)
        self.assertEqual(pool.lengths[2], 4)             # forked from the kept sequence and kept to the prefix
        self.assertEqual(pool.lengths[1], 6)             # which stays whole for another request
        self.assertEqual(shared([1, 2, 3], [1, 2, 4, 5]), 2)
        self.assertEqual(cache.telemetry()["prompt_cache"]["hits"], 1)

    def test_no_resume_before_where_a_pool_still_holds_a_kept_sequence(self):
        # A sliding window's ring that wrapped holds a kept sequence from some length on (resumes_from): a prompt that
        # shares less of it is prefilled whole, where it resumed over positions later ones had written over.
        pool, ring = Pool(), Pool()
        ring.resumes_from = lambda sequence: 6 if sequence in (1, 4) else 0
        cache = PromptCache([pool, ring])
        self.serve(cache, [pool, ring], 1, [5, 6, 7, 8, 1, 2], [9, 9])
        self.assertEqual(cache.open(2, [5, 6, 7, 8, 3, 3, 4]), 0)            # shares 4, the ring holds from 6
        self.assertEqual(cache.open(3, [5, 6, 7, 8, 1, 2, 9, 9, 4]), 8)      # shares 8: resumed
        marked = PromptCache([pool, ring], at_marks=True)
        self.serve(marked, [pool, ring], 4, [5, 6, 7, 8, 1, 2], [9, 9], marks=(4,))
        self.assertEqual(marked.open(5, [5, 6, 7, 8, 1, 3]), 0)            # its mark at 4 is before the ring's 6

    def test_the_last_prompt_token_is_always_computed(self):
        pool = Pool()
        cache = PromptCache([pool])
        self.serve(cache, [pool], 1, [5, 6, 7, 8], [9])
        self.assertEqual(cache.open(2, [5, 6, 7, 8]), 3)      # the same prompt again: its last row gives the first token
        self.assertEqual(cache.open(3, [5, 6, 7, 8, 9]), 4)   # the reply it kept, as a prompt: all but the last

    def test_a_request_that_does_not_allow_the_cache_runs_as_without_one(self):
        pool = Pool()
        cache = PromptCache([pool])
        self.serve(cache, [pool], 1, [5, 6, 7, 8])
        self.assertEqual(self.serve(cache, [pool], 2, [5, 6, 7, 8, 9], allow=False), 0)
        self.assertNotIn(2, pool.lengths)                     # closed when it ended, not kept
        self.assertEqual(list(cache.kept), [1])
        self.assertFalse(cache.mark(2, 3))

    def test_a_request_to_be_continued_reuses_nothing_and_is_kept(self):
        from crit_plugins.prompt_cache import KEEP
        pool = Pool()
        cache = PromptCache([pool])
        self.serve(cache, [pool], 1, [5, 6, 7, 8])
        self.assertEqual(self.serve(cache, [pool], 2, [5, 6, 7, 8, 9], [3, 4], allow=KEEP), 0)
        self.assertEqual(cache.open(3, [5, 6, 7, 8, 9, 3, 4, 2]), 7)
        self.assertEqual(cache.counted["misses"], 1)          # the first request's: this one asked for no reuse

    def test_the_longest_prefix_wins_and_an_extended_sequence_leaves(self):
        pool = Pool()
        cache = PromptCache([pool])
        self.serve(cache, [pool], 1, [1, 2, 3, 4])
        self.serve(cache, [pool], 2, [1, 2, 9, 9, 9])
        self.assertEqual(self.serve(cache, [pool], 3, [1, 2, 9, 9, 9, 7, 7]), 5)
        self.assertEqual(sorted(cache.kept), [1, 3])          # 2 is a prefix of 3: nothing it holds is lost
        self.assertNotIn(2, pool.lengths)

    def test_kept_sequences_leave_least_recently_used_first(self):
        pool = Pool()
        cache = PromptCache([pool], entries=2)
        for sequence in (1, 2):
            self.serve(cache, [pool], sequence, [sequence, 0, 0])
        cache.open(9, [1, 0, 0, 5])                           # 1 is used again
        self.serve(cache, [pool], 3, [3, 0, 0])
        self.assertEqual(sorted(cache.kept), [1, 3])
        self.assertTrue(cache.evict())
        self.assertEqual(list(cache.kept), [3])
        cache.clear()
        self.assertFalse(cache.evict())
        bounded = PromptCache([pool], tokens=5)
        self.serve(bounded, [pool], 11, [7, 0, 0])
        self.serve(bounded, [pool], 12, [8, 0, 0])
        self.assertEqual(list(bounded.kept), [12])            # six positions pass the five it may hold

    def test_states_resume_where_they_stood_at_a_sequences_end_or_a_mark(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state])
        self.serve(cache, [kv, state], 1, [1, 2, 3, 4, 5, 6], [7, 7], marks=(4, 6))
        # Shares six tokens: the state stood there, at the mark the model set when its prompt ended.
        self.assertEqual(cache.open(2, [1, 2, 3, 4, 5, 6, 8, 8]), 6)
        self.assertEqual((kv.lengths[2], state.calls[-1][2]), (6, 2))
        self.assertNotEqual(state.calls[-1][1], 1)            # forked from the mark, not from the sequence's end
        # Shares five: the mark at four is the last place the state stood.
        self.assertEqual(cache.open(3, [1, 2, 3, 4, 5, 0, 0]), 4)
        # Shares the whole kept sequence: its own end state.
        self.assertEqual(cache.open(4, [1, 2, 3, 4, 5, 6, 7, 7, 1]), 8)
        self.assertEqual(state.calls[-1][:2], ("fork", 1))
        # Shares three: no state stood that early, so nothing is reused.
        self.assertEqual(cache.open(5, [1, 2, 3, 0]), 0)

    def test_marks_are_bounded_and_go_with_their_sequence(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state], marks=2)
        self.serve(cache, [kv, state], 1, [1, 2, 3, 4, 5, 6], marks=(2, 4, 6))
        self.assertEqual(sorted(cache.kept[1].marks), [4, 6])
        held = set(state.lengths)
        cache.clear()
        self.assertEqual((kv.lengths, state.lengths), ({}, {}))
        self.assertEqual(len(held), 3)                        # the sequence and its two marks
        # A request that fails is closed with its marks.
        cache.open(2, [1, 2, 3])
        state.grow(2, 2)
        cache.mark(2, 2)
        cache.retire(2, None)
        self.assertEqual(state.lengths, {})

    def test_a_model_hands_its_own_state_over_where_it_stood_and_gets_it_back(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state])
        cache.open(1, [1, 2, 3, 4, 5, 6])
        for pool in (kv, state):
            pool.grow(1, 4)
        cache.mark(1, 4, payload="hidden@4")
        for pool in (kv, state):
            pool.grow(1, 8)
        cache.retire(1, [1, 2, 3, 4, 5, 6, 7, 7], payload="hidden@8")
        self.assertEqual((cache.open(2, [1, 2, 3, 4, 9, 9]), cache.resumed(2)), (4, "hidden@4"))
        self.assertIsNone(cache.resumed(2))                   # once
        self.assertEqual((cache.open(3, [1, 2, 3, 4, 5, 6, 7, 7, 0]), cache.resumed(3)), (8, "hidden@8"))
        self.assertEqual((cache.open(4, [9, 9, 9]), cache.resumed(4)), (0, None))
        # Without state pools a model whose payload stands at its marks resumes there only.
        kv = Pool()
        marked = PromptCache([kv], at_marks=True)
        marked.open(1, [1, 2, 3, 4, 5, 6])
        kv.grow(1, 4)
        self.assertTrue(marked.mark(1, 4, payload="p"))
        kv.grow(1, 6)
        marked.retire(1, [1, 2, 3, 4, 5, 6], payload="q")
        self.assertEqual((marked.open(2, [1, 2, 3, 4, 5, 0, 0]), marked.resumed(2)), (4, "p"))
        self.assertFalse(PromptCache([Pool()]).at_marks)

    def test_a_request_whose_output_the_model_did_not_see_resumes_at_its_marks_only(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state])
        cache.open(1, [1, 2, 3, 4])
        for pool in (kv, state):
            pool.grow(1, 4)
        cache.mark(1, 4)
        state.grow(1, 9)                                      # rounds decoded on: the state is past the prompt
        cache.retire(1, [1, 2, 3, 4], stands=False)           # the KV kept to the prompt, the state not there
        self.assertEqual(cache.open(2, [1, 2, 3, 4, 5, 5]), 4)
        self.assertNotEqual(state.calls[-1][1], 1)            # from the mark at the prompt's end, not the sequence
        self.assertNotIn(1, state.lengths)                    # its own state went when it ended
        cache.clear()
        self.assertEqual((kv.lengths, len(state.lengths)), ({2: 4}, 2))   # the open request's, and the mark it holds
        cache.retire(2, None)
        self.assertEqual(state.lengths, {})
        unmarked_kv = Pool()
        unmarked = PromptCache([unmarked_kv], states=[Pool()], marks=0)
        unmarked.open(1, [1, 2, 3])
        unmarked.retire(1, [1, 2, 3], stands=False)
        self.assertEqual(unmarked.open(2, [1, 2, 3, 4]), 0)   # nowhere its state stood
        self.assertNotIn(1, unmarked_kv.lengths)              # so it was not kept at all

    def test_marking_bounds_the_open_sequences_that_hold_a_state_copy(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state], marking=1)
        for sequence in (1, 2):
            cache.open(sequence, [sequence, 5, 5, 5])
            for pool in (kv, state):
                pool.grow(sequence, 4)
        self.assertTrue(cache.mark(1, 4))
        self.assertFalse(cache.mark(2, 4))                    # one open sequence holds marks already
        self.assertEqual(len(state.lengths), 3)               # two sequences and one mark
        cache.retire(1, [1, 5, 5, 5], stands=False)
        cache.retire(2, [2, 5, 5, 5], stands=False)
        self.assertEqual(list(cache.kept), [1])               # the unmarked one resumes nowhere: not kept
        cache.open(3, [3, 5, 5, 5])
        for pool in (kv, state):
            pool.grow(3, 4)
        self.assertTrue(cache.mark(3, 4))                     # the budget is free again

    def test_a_mark_takes_no_more_states_than_it_keeps_and_a_full_state_pool_refuses_it(self):
        class Bounded(Pool):
            def fork(self, sequence, new):
                if len(self.lengths) >= 2:
                    raise MemoryError("the state pool's sequences are all open")
                super().fork(sequence, new)

        kv, state = Pool(), Bounded()                         # room for the sequence and one mark
        cache = PromptCache([kv], states=[state], marks=1)
        cache.open(1, [1, 2, 3, 4, 5, 6])
        for position in (2, 4):
            for pool in (kv, state):
                pool.grow(1, position)
            self.assertTrue(cache.mark(1, position))          # the older mark left before the copy
        self.assertEqual(sorted(cache.live[1]), [4])
        self.assertFalse(cache.mark(1, 3))                    # older than the mark kept
        cache.open(2, [7, 7, 7])                              # without the cache's say: the pool is full now
        state.grow(2, 2)
        self.assertFalse(cache.mark(2, 2))                    # refused, and the request goes on
        self.assertEqual(cache.live[2], {})
        self.assertEqual(len(state.lengths), 3)
        # With a sequence kept, its states go for the open one's mark.
        cache.retire(2, None)
        for pool in (kv, state):
            pool.grow(1, 6)
        cache.retire(1, [1, 2, 3, 4, 5, 6], stands=False)     # kept by its mark at 4
        cache.open(3, [8, 8, 8, 8])
        for pool in (kv, state):
            pool.grow(3, 2)
        self.assertTrue(cache.mark(3, 2))
        self.assertEqual((list(cache.kept), cache.counted["evicted"]), ([], 1))

    def test_open_sequences_give_their_marks_back_when_the_model_is_short_of_states(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state], marks=1, marking=1)
        cache.open(1, [1, 2, 3, 4])
        for pool in (kv, state):
            pool.grow(1, 2)
        self.assertTrue(cache.mark(1, 2))
        self.assertFalse(cache.evict())                       # nothing kept yet
        self.assertTrue(cache.unmark())
        self.assertEqual(set(state.lengths), {1})             # the mark's copy went, the sequence stays open
        self.assertFalse(cache.unmark())
        for pool in (kv, state):
            pool.grow(1, 4)
        self.assertTrue(cache.mark(1, 4))                     # it marks again and is kept
        cache.retire(1, [1, 2, 3, 4], stands=False)
        self.assertEqual(cache.open(2, [1, 2, 3, 4, 5]), 4)

    def test_a_sequence_keeps_the_place_it_resumed_from_without_a_second_copy(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state], entries=1, marks=2)
        cache.open(1, [1, 2, 3, 4, 5, 6])
        for pool in (kv, state):
            pool.grow(1, 4)
        cache.mark(1, 4, payload="at 4")
        cache.retire(1, [1, 2, 3, 4, 5, 6], stands=False)
        # A turn that parts from the kept one after the mark: it holds the mark it resumed from.
        self.assertEqual((cache.open(2, [1, 2, 3, 4, 8, 8, 8]), cache.resumed(2)), (4, "at 4"))
        self.assertEqual(sorted(cache.live[2]), [4])
        cache.retire(2, [1, 2, 3, 4, 8, 8, 8], stands=False)   # it made no mark of its own, and is kept by that one
        self.assertEqual(list(cache.kept), [2])               # the first left (one entry), its mark did not
        self.assertEqual(len(state.lengths), 1)               # one state copy all along
        self.assertEqual((cache.open(3, [1, 2, 3, 4, 9, 9, 9, 9]), cache.resumed(3)), (4, "at 4"))
        for position in (5, 6, 7):                            # the two newest it makes, beside the one it holds
            for pool in (kv, state):
                pool.grow(3, position)
            cache.mark(3, position)
        self.assertEqual(sorted(cache.live[3]), [4, 6, 7])
        cache.unmark()                                        # the open sequence's marks go, the kept one's stays
        self.assertEqual(cache.live[3], {})
        self.assertEqual(sorted(cache.kept[2].marks), [4])
        cache.retire(3, None)
        cache.clear()
        self.assertEqual((kv.lengths, state.lengths), ({}, {}))

    def test_a_tail_marks_a_place_before_the_prompts_end_where_a_chunk_ends(self):
        kv, state = Pool(), Pool()
        cache = PromptCache([kv], states=[state], marks=2, tail=2)
        prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        def prefill(sequence, *positions):
            for position in positions:
                for pool in (kv, state):
                    pool.grow(sequence, position)
                self.assertTrue(cache.mark(sequence, position))

        cache.open(1, prompt)
        self.assertEqual(cache.stop(1), 8)                    # a chunk ends where the tail begins
        prefill(1, 8, 10)                                     # marked there, and at the prompt's end
        cache.retire(1, prompt, stands=False)
        self.assertEqual(cache.open(2, prompt), 8)            # the same prompt again
        self.assertEqual(cache.stop(2), 8)
        cache.retire(2, None)
        self.assertEqual(cache.open(3, prompt[:9] + [0, 0, 0]), 8)   # a turn that ends otherwise than it began the next
        cache.retire(3, None)
        # A turn that repeats the kept prompt whole resumes at its end and has no stop: its conversation repeats its
        # prompts whole, so the step would buy nothing. It holds the end it resumed from for the turn sent again.
        turn = prompt + [11, 12, 13, 14]
        self.assertEqual(cache.open(4, turn), 10)
        self.assertIsNone(cache.stop(4))
        prefill(4, 14)
        cache.retire(4, turn, stands=False)
        self.assertEqual(sorted(cache.kept[4].marks), [8, 10, 14])   # with the mark of the turn it extends
        self.assertEqual(cache.open(5, turn), 10)             # sent again: from the end before, and whole again
        self.assertIsNone(cache.stop(5))
        cache.retire(5, None)
        self.assertEqual(cache.open(6, turn[:12] + [0, 0]), 10)   # its last message edited
        cache.retire(6, None)
        # The turn sent again and kept takes over the marks of the one it replaces: 8 stays for a turn that parts
        # before 10.
        cache.open(9, turn)
        prefill(9, 14)
        cache.retire(9, turn, stands=False)
        self.assertEqual((list(cache.kept), sorted(cache.kept[9].marks)), ([9], [8, 10, 14]))
        further = turn + [15, 16, 17]
        self.assertEqual(cache.open(10, further), 14)
        prefill(10, 17)
        cache.retire(10, further, stands=False)
        self.assertEqual(sorted(cache.kept[10].marks), [10, 14, 17])   # one more than it may make
        self.assertEqual(len(state.lengths), 3)
        cache.clear()
        self.assertEqual(state.lengths, {})
        # No stop for a request that may not use the cache, a prompt no longer than the tail or shorter than
        # tail_least, a cache that resumes anywhere, and a sequence past the marking budget.
        cache.open(7, prompt, allow=False)
        self.assertIsNone(cache.stop(7))
        cache.open(8, [1, 2])
        self.assertIsNone(cache.stop(8))
        kv, state = Pool(), Pool()
        long = PromptCache([kv], states=[state], tail=2, tail_least=12)
        long.open(1, prompt)
        long.open(2, [9] + prompt + [11])
        self.assertEqual((long.stop(1), long.stop(2)), (None, 10))
        # What counts is what a prompt computes, not its length: a turn of a few tokens after the place it resumed from
        # has no stop, until such turns add up to tail_least.
        kv, state = Pool(), Pool()
        turns = PromptCache([kv], states=[state], marks=2, tail=2, tail_least=6)
        turns.open(1, prompt)
        self.assertEqual(turns.stop(1), 8)
        for position in (8, 10):
            kv.grow(1, position), state.grow(1, position)
            turns.mark(1, position)
        turns.retire(1, prompt, stands=False)
        self.assertEqual((turns.open(2, prompt[:9] + [0, 0]), turns.stop(2)), (8, None))
        turns.retire(2, None)
        self.assertEqual((turns.open(3, prompt[:9] + [0] * 5), turns.stop(3)), (8, 12))
        anywhere = PromptCache([Pool()], tail=2)
        anywhere.open(1, prompt)
        self.assertIsNone(anywhere.stop(1))
        kv, state = Pool(), Pool()
        one = PromptCache([kv], states=[state], tail=2, marking=1)
        for sequence in (1, 2):
            one.open(sequence, prompt)
            for pool in (kv, state):
                pool.grow(sequence, 8)
        self.assertTrue(one.mark(1, 8))
        self.assertEqual((one.stop(1), one.stop(2)), (8, None))
        with self.assertRaises(ValueError):
            PromptCache([Pool()], tail=-1)

    def chunks(self, cache, pools, sequence, prompt, chunk, allow=True):
        """A model's prefill: chunks of `chunk` tokens that end at the cache's stops, each chunk's end marked."""
        done = cache.open(sequence, prompt, allow)
        reused, ends = done, []
        while done < len(prompt):
            stop = cache.stop(sequence, done)
            done = min(len(prompt), done + chunk, stop if stop is not None and stop > done else len(prompt))
            for pool in pools:
                pool.grow(sequence, done)
            cache.mark(sequence, done)
            ends.append(done)
        cache.retire(sequence, list(prompt))
        return reused, ends

    def test_spread_marks_thin_out_with_their_distance_so_a_long_prompt_resumes_near_a_change(self):
        kv, states = Pool(), Pool()
        cache = PromptCache([kv], states=[states], marks=6, spread=100)
        prompt = list(range(1000, 2000))                              # 1,000 tokens, marked every 50
        self.chunks(cache, [kv, states], 1, prompt, 50)
        # None closer than 100 tokens but the newest, and wider apart the further back.
        self.assertEqual(sorted(cache.kept[1].marks), [450, 650, 750, 850, 950, 1000])
        # The newest marks alone would be 750..1000: a prompt changed at token 700 resumed nowhere. Here at 650.
        changed = prompt[:700] + [7] * 300
        self.assertEqual(cache.open(2, changed), 650)
        cache.retire(2, None)
        self.assertEqual(len(states.lengths), 1 + 6)                  # the kept sequence's state and its marks
        plain = PromptCache([Pool()], states=[Pool()], marks=6)
        self.chunks(plain, plain.pools + plain.states, 1, prompt, 50)
        self.assertEqual(sorted(plain.kept[1].marks), [750, 800, 850, 900, 950, 1000])
        self.assertEqual(plain.open(2, changed), 0)

    def test_a_resumed_prompt_holds_the_kept_ones_marks_before_it_though_that_one_leaves(self):
        # A long document asked about three times where the pools hold it once: the model evicts the kept prompt as soon
        # as the next one shares its pages. Holding only the place it resumed from, the third question met no mark
        # before the second's and prefilled the document again.
        kv, states = Pool(), Pool()
        cache = PromptCache([kv], states=[states], marks=6, spread=100)
        document = list(range(1000, 2000))
        self.chunks(cache, [kv, states], 1, document + [1] * 40, 50)
        marks = [450, 650, 750, 850, 950]
        self.assertEqual([p for p in sorted(cache.kept[1].marks) if p <= 1000], marks)
        self.assertEqual(cache.open(2, document + [1] * 40 + [2] * 40), 1039 + 1)
        self.assertTrue(cache.evict())
        self.assertEqual([p for p in sorted(cache.live[2]) if p <= 1000], marks)
        for pool in (kv, states):
            pool.grow(2, 1080)
        cache.retire(2, document + [1] * 40 + [2] * 40)
        self.assertEqual(cache.open(3, document + [3] * 40), 950)
        cache.retire(3, None)
        cache.clear()
        self.assertEqual((kv.lengths, states.lengths), ({}, {}))      # every copy went with its last holder

    def test_spread_is_one_rule_while_a_prompt_is_marked_and_once_it_is_kept(self):
        cache = PromptCache([Pool()], states=[Pool()], marks=4, spread=64)
        for step in (16, 48, 200):   # chunks under and over the spread
            seen = []
            for end in range(step, 4096, step):
                seen = cache._thin([*seen, end], 4)
                self.assertEqual(seen[-1], end)
                self.assertLessEqual(len(seen), 4)
            self.assertEqual(seen, cache._thin(range(step, 4096, step), 4))
            gaps = [b - a for a, b in zip(seen, seen[1:])]
            self.assertEqual(gaps, sorted(gaps, reverse=True))        # wider the further back
            self.assertTrue(all(gap >= 64 for gap in gaps[:-1]))
        self.assertEqual(cache._thin(range(16, 4096, 16), 4), [3472, 3984, 4048, 4080])

    def test_a_head_two_conversations_share_is_stopped_at_marked_and_outlives_them(self):
        kv, states = Pool(), Pool()
        cache = PromptCache([kv], states=[states], entries=2, tail=4, shared_least=8)
        head = list(range(100, 140))                                  # a system prompt and tools: 40 tokens
        self.assertEqual(self.chunks(cache, [kv, states], 1, head + [1] * 30, 32), (0, [32, 64, 66, 70]))
        # A second conversation shares the head, where the first holds no state: it stops there and marks it.
        reused, ends = self.chunks(cache, [kv, states], 2, head + [2] * 30, 32)
        self.assertEqual((reused, ends), (0, [32, 40, 66, 70]))
        self.assertTrue(cache.kept[2].marks[40].shared)
        self.assertEqual(cache.telemetry()["prompt_cache"]["shared_marks"], 1)
        # A third resumes at the head and holds the mark too; the conversations that made it may leave.
        self.assertEqual(self.chunks(cache, [kv, states], 3, head + [3] * 30, 32)[0], 40)
        self.assertEqual(self.chunks(cache, [kv, states], 4, head + [4] * 30, 32)[0], 40)
        self.assertEqual(self.chunks(cache, [kv, states], 5, head + [5] * 30, 32)[0], 40)
        self.assertEqual(len(cache.kept), 2)                          # entries 2: the conversations that made it left
        self.assertNotIn(1, cache.kept)
        # The shared mark is outside the count of marks: each sequence still keeps its newest two beside it.
        self.assertEqual(sorted(cache.kept[5].marks), [40, 66, 70])
        self.assertEqual(sum(mark.shared for mark in cache.kept[5].marks.values()), 1)

    def test_a_shared_place_needs_states_or_marks_and_a_gain(self):
        kv = Pool()
        anywhere = PromptCache([kv], shared_least=8)                  # KV alone is cut anywhere: nothing to learn
        self.serve(anywhere, [kv], 1, list(range(40)) + [1] * 9)
        self.assertEqual(anywhere.open(2, list(range(40)) + [2] * 9), 40)
        self.assertIsNone(anywhere.stop(2))
        kv, states = Pool(), Pool()
        cache = PromptCache([kv], states=[states], shared_least=8)
        self.chunks(cache, [kv, states], 1, list(range(40)) + [1] * 9, 100)
        cache.open(2, list(range(5)) + [2] * 40)                      # 5 shared tokens: under shared_least
        self.assertIsNone(cache.stop(2, 0))
        cache.retire(2, None)
        cache.open(3, list(range(40)) + [3] * 9)
        self.assertEqual(cache.stop(3, 0), 40)
        self.assertIsNone(cache.stop(3, 44))                          # a model that passed it gets no stop there
        cache.retire(3, None)
        self.assertEqual(cache.cuts, {})


@unittest.skipUnless(STEP_LIBRARY, "Core's crit_core_steps library is not built: run `crit core build`")
class EngineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = write_files(self.root / "model", llama_files(**{"config.json": {
            "model_type": "llama", "text_config": {"vocab_size": VOCAB}}}))

    def engine(self, drafting=False, **options):
        package = write_package(self.root / f"package-{len(list(self.root.iterdir()))}", drafting=drafting,
                                options={"toy-model": {"prompt_cache": 4, **options}})
        engine = load(package, self.model)
        self.addCleanup(engine.close)
        return engine

    def ask(self, engine, prompt, output=6, **options):
        tokens, result = engine.generate(prompt, output, stop_tokens=[], sampling={"temperature": 0.0}, **options)
        return tokens, result["timing"]

    def test_a_follow_up_turn_prefills_only_what_the_kept_turn_lacks_and_answers_as_fresh(self):
        engine = self.engine()
        self.assertTrue(engine.info()["prompt_cache"])
        opened = engine.telemetry()["prompt_cache"]   # the load's own requests resumed one prompt
        first = [3 + i % 50 for i in range(40)]
        reply, timing = self.ask(engine, first, prompt_cache=True)
        self.assertEqual((reply, timing["reused_prompt_tokens"]), (oracle(first, 6), 0))
        # The next turn: the conversation so far (the prompt, the reply) and more.
        turn = first + reply + [9, 8, 7]
        again, timing = self.ask(engine, turn, prompt_cache=True)
        # The pool held the prompt and every output but the last, still pending when the request ended.
        self.assertEqual(timing["reused_prompt_tokens"], len(first) + len(reply) - 1)
        self.assertEqual(timing["prefill_tokens"], len(turn))
        self.assertEqual(again, oracle(turn, 6))
        # Another reply in the first one's place: the turns share the first prompt alone.
        other = first + [200, 201] + [9, 8, 7]
        answer, timing = self.ask(engine, other, prompt_cache=True)
        self.assertEqual((answer, timing["reused_prompt_tokens"]), (oracle(other, 6), len(first)))
        counted = {key: value - opened[key] for key, value in engine.telemetry()["prompt_cache"].items()
                   if key in ("hits", "reused_tokens")}
        self.assertEqual(counted, {"hits": 2, "reused_tokens": len(first) + len(reply) - 1 + len(first)})

    def test_a_request_prefills_everything_unless_it_allows_the_cache(self):
        engine = self.engine()
        prompt = [3 + i % 50 for i in range(40)]
        self.ask(engine, prompt, prompt_cache=True)
        for options in ({}, {"prompt_cache": False}, {"logprobs": 2}):
            reply, timing = self.ask(engine, prompt + [5], **options)
            self.assertEqual((reply, timing["reused_prompt_tokens"]), (oracle(prompt + [5], 6), 0))
        from crit_plugins.prompt_cache import KEEP            # a reply in two generations: the second goes on
        longer = [90 + i % 7 for i in range(40)]
        reply, timing = self.ask(engine, longer, prompt_cache=KEEP)
        self.assertEqual((reply, timing["reused_prompt_tokens"]), (oracle(longer, 6), 0))
        reply, timing = self.ask(engine, longer, prompt_cache=KEEP)
        self.assertEqual((reply, timing["reused_prompt_tokens"]), (oracle(longer, 6), 0))
        turn = longer + reply + [5]
        again, timing = self.ask(engine, turn, prompt_cache=True)
        self.assertEqual((again, timing["reused_prompt_tokens"]), (oracle(turn, 6), len(longer) + len(reply) - 1))
        # A replay follows its own continuation and never reads the cache.
        reply, timing = self.ask(engine, prompt, replay=oracle(prompt, 6), prompt_cache=True)
        self.assertEqual(timing["reused_prompt_tokens"], 0)

    def test_an_engine_without_the_option_keeps_nothing(self):
        package = write_package(self.root / "plain")
        engine = load(package, self.model)
        self.addCleanup(engine.close)
        prompt = [3 + i % 50 for i in range(40)]
        self.ask(engine, prompt, prompt_cache=True)
        _, timing = self.ask(engine, prompt + [5], prompt_cache=True)
        self.assertEqual(timing["reused_prompt_tokens"], 0)
        self.assertNotIn("prompt_cache", engine.info())

    def test_a_drafting_engine_resumes_from_the_rows_it_kept(self):
        engine = self.engine(drafting=True)
        first = [3 + i % 50 for i in range(24)]
        reply, _ = self.ask(engine, first, output=7, prompt_cache=True)
        turn = first + reply + [9, 8]
        again, timing = self.ask(engine, turn, output=7, prompt_cache=True)
        self.assertEqual(again, oracle(turn, 7))
        self.assertGreaterEqual(timing["reused_prompt_tokens"], len(first))

    def test_requests_at_once_each_fork_the_kept_sequence(self):
        engine = self.engine(concurrency=4)
        first = [3 + i % 50 for i in range(32)]
        self.ask(engine, first, prompt_cache=True)
        turns = [first + [100 + i, 7] for i in range(4)]
        with ThreadPoolExecutor(4) as pool:
            found = list(pool.map(lambda turn: self.ask(engine, turn, prompt_cache=True), turns))
        for turn, (reply, timing) in zip(turns, found):
            self.assertEqual((reply, timing["reused_prompt_tokens"]), (oracle(turn, 6), len(first)))

    def test_a_cancelled_request_keeps_what_it_computed(self):
        engine = self.engine(step_ms=20)
        prompt = [3 + i % 50 for i in range(64)]
        seen = []
        tokens, _ = engine.generate(prompt, 50, stop_tokens=[], sampling={"temperature": 0.0}, prompt_cache=True,
                                    on_tokens=seen.extend, cancelled=lambda: len(seen) >= 2)
        self.assertIsNone(tokens)
        reply, timing = self.ask(engine, prompt + [5], prompt_cache=True)
        self.assertEqual(reply, oracle(prompt + [5], 6))
        self.assertGreaterEqual(timing["reused_prompt_tokens"], len(prompt))


if __name__ == "__main__":
    unittest.main()
