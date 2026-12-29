"""Core's captured prompt chunks (crit_plugins.prompt_graphs): a sequence's prompt chunk runs in the smallest captured
bucket that holds it, padded, and gives exactly the eager prompt path's output and leaves exactly its state (the
padding changes none), the bucket chosen by the chunk's length alone; a selection whose
plugins lack prompts:<slot>, or give a reason of their own, runs every chunk eagerly; the captures' memory is planned
through the placement plugin."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))

try:
    import torch
except ImportError:  # pragma: no cover - torch is in crit's test environment
    torch = None

P = (1 << 31) - 1   # every value stays an exact int64 below it
LAYERS = 2
CUDA = torch is not None and torch.cuda.is_available()


class ToyPool:
    """Each sequence's per-layer state on the device, row 0 the scratch row: a running sum of the values its tokens
    wrote (the toy's KV) and a recurrent state. A prompt batch reads and writes the row stage_prompt put in row_t; a
    host StepBatch the row of its sequence."""

    def __init__(self, sequences, device):
        long = dict(dtype=torch.long, device=device)
        self.totals, self.states = torch.zeros(sequences + 1, LAYERS, **long), torch.zeros(sequences + 1, LAYERS, **long)
        self.row_t = torch.zeros(1, **long)
        self.rows, self.lengths, self.device = {}, {}, device

    def open(self, sequence):
        self.rows[sequence], self.lengths[sequence] = len(self.rows) + 1, 0

    def row_of(self, batch):
        if batch.prompt:
            return self.row_t
        return torch.tensor([self.rows[batch.sequences[0]]], device=self.device)

    def stage_prompt(self, batch):
        self.row_t.fill_(0 if batch.sequence is None else self.rows[batch.sequence])

    def commit_prompt(self, batch):
        if batch.sequence is not None:
            assert self.lengths[batch.sequence] == batch.frontier
            self.lengths[batch.sequence] += batch.count


class ToyModel:
    """A prompt forward over the pool, the same function on a host StepBatch (every token real) and on a PromptBatch
    (its padding masked): per layer each token writes a value into the sequence's running sum and reads the sum so
    far, and a recurrent state steps once per real token; the output is the last real token's hidden value."""

    def __init__(self, sequences, device):
        self.device = device
        self.embed = torch.randint(0, P, (97,), generator=torch.Generator().manual_seed(3)).to(device)
        self.pool = ToyPool(sequences, device)
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        x = self.embed[batch.tokens_t % 97]
        real = batch.valid_t.long() if batch.prompt else torch.ones_like(x)
        row = self.pool.row_of(batch)
        for layer in range(LAYERS):
            v = (x * (layer + 3)) % P * real
            total = self.pool.totals[row, layer]
            seen = (torch.cumsum(v, 0) + total) % P
            self.pool.totals[row, layer] = (total + v.sum()) % P
            h, states = self.pool.states[row, layer], []
            for i in range(x.shape[0]):
                h = torch.where(real[i] > 0, (h * 31 + x[i]) % P, h)
                states.append(h)
            self.pool.states[row, layer] = h
            x = (x + seen + torch.cat(states)) % P
        last = batch.last_t if batch.prompt else torch.tensor([x.shape[0] - 1], device=self.device)
        return x.index_select(0, last)

    def eager(self, sequence, frontier, tokens):
        """The model's own eager prompt path: an unpadded StepBatch of the chunk."""
        from crit_plugins.device import PREFILL, StepBatch
        batch = StepBatch.build([(sequence, frontier, len(tokens), PREFILL)], self.device)
        batch.tokens_t = torch.tensor(tokens, dtype=torch.long, device=self.device)
        out = self.forward(batch)
        self.pool.lengths[sequence] += len(tokens)
        return out


class Parts:
    """A factory's parts for prompt_problems: the plugin of each slot, its facts and objects."""

    def __init__(self, use, provides, objects=None):
        self.use, self.provides, self.objects = use, provides, dict(objects or {})

    def slots(self):
        return list(self.use)

    def plugin(self, slot):
        return self.use.get(slot)

    def facts(self, slot):
        return tuple(self.provides.get(self.use.get(slot), ()))

    def get(self, slot, default=None):
        return self.objects.get(slot, default)


USE = {"model": "toy-model", "placement": "toy-placement", "sampler": "toy-sampler",
       "kv_cache": "toy-kv", "attention": "toy-attention", "projections": "toy-projections"}
FACTS = {"toy-kv": ["prompts:kv_cache"], "toy-attention": ["prompts:attention"],
         "toy-projections": ["prompts:projections"]}
CHUNKS = [[[5, 9, 2, 7, 1]], [[3] * 23], [list(range(1, 17)), list(range(20, 60)), [8, 8]], [list(range(64))]]


@unittest.skipIf(torch is None, "torch is not installed")
class PromptGraphTests(unittest.TestCase):
    def build(self, device, **options):
        from crit_plugins.prompt_graphs import PromptGraphs
        self.eager_model, self.graph_model = ToyModel(8, device), ToyModel(8, device)
        for sequence in range(len(CHUNKS)):
            self.eager_model.pool.open(sequence)
            self.graph_model.pool.open(sequence)
        return PromptGraphs(self.graph_model.forward, device=device, pools=[self.graph_model.pool], **options)

    def compare(self, prompts, run):
        for sequence, chunks in enumerate(CHUNKS):
            frontier = 0
            for chunk in chunks:
                expected = self.eager_model.eager(sequence, frontier, chunk)
                found = run(prompts, sequence, frontier, chunk)
                self.assertEqual(found.tolist(), expected.tolist(), (sequence, frontier, len(chunk)))
                frontier += len(chunk)
        eager, graph = self.eager_model.pool, self.graph_model.pool
        self.assertEqual(graph.totals.tolist(), eager.totals.tolist(), "the padding wrote no state")
        self.assertEqual(graph.states.tolist(), eager.states.tolist())
        self.assertEqual(graph.lengths, eager.lengths)

    def test_a_padded_chunk_gives_the_eager_paths_output_and_state(self):
        # On the host device (no graphs): the padded batch, run eagerly, against the unpadded chunk.
        prompts = self.build("cpu", buckets=(16, 64))
        self.compare(prompts, lambda p, s, f, chunk: p.run_eager(s, f, chunk, 16 if len(chunk) <= 16 else 64))
        self.assertEqual(prompts.prepare(), [], "a host device captures nothing")
        self.assertIsNone(prompts.run(0, 0, [1, 2]), "and runs every chunk eagerly")

    def drafting(self, device, chunks, run):
        """A driver whose forward also writes a draft layer's rows from the tokens after the chunk's: the drafts' pool
        holds what the draft layer run on the prompt's tokens from the second on holds."""
        from crit_plugins.prompt_graphs import PromptGraphs
        target, drafts, alone = ToyModel(1, device), ToyModel(1, device), ToyModel(1, device)
        for model in (target, drafts, alone):
            model.pool.open(0)

        def forward(batch):
            drafts.forward(prompts.next)
            return target.forward(batch)
        prompts = PromptGraphs(forward, device=device, buckets=(16, 64), pools=[target.pool], next_pools=[drafts.pool])
        prompts.prepare()
        ids, at = [i for chunk in chunks for i in chunk], 0
        for chunk in chunks:
            after = ids[at + len(chunk)] if at + len(chunk) < len(ids) else None
            run(prompts, at, chunk, after)
            at += len(chunk)
        alone.eager(0, 0, ids[1:])
        self.assertEqual(drafts.pool.totals[1].tolist(), alone.pool.totals[1].tolist())
        self.assertEqual(drafts.pool.states[1].tolist(), alone.pool.states[1].tolist())
        self.assertEqual((drafts.pool.lengths[0], target.pool.lengths[0]), (len(ids) - 1, len(ids)))

    def test_a_draft_layers_rows_are_written_in_the_chunk_from_the_tokens_after_it(self):
        chunks = [list(range(5, 21)), list(range(40, 47)), [9]]   # the last chunk's only token has none after it
        self.drafting("cpu", chunks, lambda p, at, chunk, after: p.run_eager(0, at, chunk, 16, after=after))
        if CUDA:
            self.drafting("cuda", chunks, lambda p, at, chunk, after: p.run(0, at, chunk, after=after))

    def test_core_chooses_the_buckets_of_a_chunk_where_prompt_rows_may_round(self):
        from unittest.mock import patch
        from crit_plugins import kernels
        from crit_plugins.prompt_graphs import buckets_of
        for level, found in ((None, [64, 128, 256, 512, 768, 1024]), ("repeatable", [64, 128, 256, 512, 768, 1024]),
                             ("exact", [])):
            with patch.object(kernels, "asks", lambda rows, level=level: level):
                self.assertEqual(buckets_of("auto", 1024), found)
                self.assertEqual(buckets_of("64, 512", 1024), [64, 512])
                self.assertEqual(buckets_of("", 1024), [])

    def test_a_fill_moves_the_chunk_in_one_copy_and_derives_positions_and_validity(self):
        from crit_plugins.device import PromptBatch
        batch = PromptBatch(8, "cpu")
        batch.fill(8, "a", 10, [5, 6, 7, 8, 9, 4, 3])
        batch.fill(8, "b", 3, [1, 2], derive=False)
        self.assertEqual((batch.tokens_t.tolist(), batch.count_t.tolist(), batch.last_t.tolist(),
                          batch.frontier_t.tolist()), ([1, 2, 0, 0, 0, 0, 0, 0], [2], [1], [3]), "padding is token 0")
        self.assertEqual(batch.positions_t.tolist(), list(range(10, 18)), "derived on the device only by derive()")
        batch.derive()
        self.assertEqual(batch.positions_t.tolist(), list(range(3, 11)))
        self.assertEqual(batch.valid_t.tolist(), [True, True] + [False] * 6)
        self.assertEqual((batch.sequences, batch.starts, list(batch.positions)), (["b"], [0, 8], list(range(3, 11))))
        tokens = batch.tokens_t
        batch.fill(4, "c", 0, [9])
        batch.fill(8, "c", 1, [9, 9])
        self.assertEqual(batch.tokens_t.data_ptr(), tokens.data_ptr(), "a bucket's tensors stay where they were")

    def test_a_batch_with_a_history_carries_the_ids_before_the_chunk(self):
        # For a forward that reads each token's ids with the ones before it (hashed n-gram rows): the last ids of the
        # sequence ahead of the chunk cross with it, and windows() is a view over both.
        from crit_plugins.device import PromptBatch
        from crit_plugins.prompt_graphs import PromptGraphs
        batch = PromptBatch(8, "cpu", history=2)
        batch.fill(4, "a", 0, [5, 6, 7])
        self.assertEqual(batch.before_t.tolist(), [-1, -1], "nothing lies before a sequence's first token")
        self.assertEqual(batch.windows(3).tolist(), [[-1, -1, 5], [-1, 5, 6], [5, 6, 7], [6, 7, 0]])
        self.assertEqual(batch.windows(2).tolist(), [[-1, 5], [5, 6], [6, 7], [7, 0]])
        tokens = batch.tokens_t
        batch.fill(4, "a", 3, [8, 9], before=[5, 6, 7])
        self.assertEqual((batch.before_t.tolist(), batch.tokens_t.tolist()), ([6, 7], [8, 9, 0, 0]), "the last two")
        self.assertEqual(batch.windows(3)[:2].tolist(), [[6, 7, 8], [7, 8, 9]])
        self.assertEqual(batch.tokens_t.data_ptr(), tokens.data_ptr())
        self.assertEqual(batch.windows(3).data_ptr(), batch.before_t.data_ptr(), "a view: no device work")
        batch.fill(4, "b", 1, [4], before=[3])
        self.assertEqual(batch.windows(3)[:1].tolist(), [[-1, 3, 4]], "a shorter history starts at the sequence's")
        self.assertEqual(batch.windows(1).tolist(), [[4], [0], [0], [0]])
        self.assertEqual((batch.count_t.tolist(), batch.last_t.tolist(), batch.frontier_t.tolist()), ([1], [0], [1]))
        with self.assertRaises(ValueError):
            batch.windows(4)
        plain = PromptBatch(8, "cpu")
        plain.fill(4, "a", 3, [8, 9], before=[5, 6, 7])   # a batch without a history keeps none
        self.assertEqual((plain.before_t.numel(), plain.tokens_t.tolist()), (0, [8, 9, 0, 0]))
        seen = []   # the driver stages them: run()'s and run_eager()'s `before`
        prompts = PromptGraphs(lambda b: seen.append(b.windows(3)[:b.count].tolist()) or b.tokens_t, device="cpu",
                               buckets=(4,), history=2)
        prompts.run_eager("a", 2, [7, 8], 4, before=[1, 2])
        self.assertEqual(seen, [[[1, 2, 7], [2, 7, 8]]])

    def test_a_selection_lacking_prompt_facts_or_giving_a_reason_runs_chunks_eagerly(self):
        from crit_plugins.prompt_graphs import PromptsRefused, prompt_problems
        self.assertEqual(prompt_problems(Parts(USE, FACTS)), [], "the sampler and policy slots are not asked")
        lacking = prompt_problems(Parts(USE, {**FACTS, "toy-attention": ["rounds:attention"]}))
        self.assertEqual(lacking, ["toy-attention in attention does not provide prompts:attention: its prompt form is "
                                   "not known to run inside a captured graph"])

        class Tier:
            def round_problems(self):
                return ["its pages are read from a file tier"]
        reasons = prompt_problems(Parts(USE, FACTS, {"kv_cache": Tier()}), uses=["kv_cache"])
        self.assertIn("toy-kv in kv_cache cannot run inside a captured graph as configured", reasons[0])
        prompts = self.build("cuda" if CUDA else "cpu", parts=Parts(USE, FACTS, {"kv_cache": Tier()}))
        self.assertEqual(prompts.prepare(), [])
        self.assertIsNone(prompts.run(0, 0, [1, 2, 3]))
        with self.assertRaises(PromptsRefused):
            prompts.capture(16)

    @unittest.skipIf(not CUDA, "no CUDA device")
    def test_captured_chunks_give_the_eager_paths_output_and_state(self):
        plans = []

        class Placement:
            def plan(self, tensors, budget):
                plans.append(dict(tensors))
                return {name: "device" for name in tensors}
        prompts = self.build("cuda", buckets=(16, 64), parts=Parts(USE, FACTS, {"placement": Placement()}))
        self.assertEqual(prompts.prepare(), [16, 64])
        calls = self.graph_model.calls
        self.compare(prompts, lambda p, s, f, chunk: p.run(s, f, chunk).clone())
        self.assertEqual(self.graph_model.calls, calls, "every chunk replayed a graph: no forward call")
        self.assertIsNone(prompts.run(0, 66, list(range(65))), "a chunk past the largest bucket runs eagerly")
        counts = prompts.telemetry()["prompt_graphs"]
        self.assertEqual((counts["graph_chunks"], counts["eager_chunks"], counts["tokens"]), (6, 1, 5 + 23 + 58 + 64))
        self.assertEqual(sum(p["prompts:captures"] for p in plans), prompts.captured_bytes)
        self.assertGreater(prompts.captured_bytes, 0)

    @unittest.skipIf(not CUDA, "no CUDA device")
    def test_buckets_capture_into_the_engines_pool_where_their_parts_carry_one(self):
        import types
        from crit_plugins import memory
        engine = types.SimpleNamespace(graphs=memory.of("cuda").pool("core", "graphs"))
        parts = Parts(USE, FACTS)
        parts.context = engine                                  # as Core's loader hands a factory its parts
        prompts = self.build("cuda", buckets=(16, 64), parts=parts)
        self.assertEqual(prompts.prepare(), [16, 64])
        self.compare(prompts, lambda p, s, f, chunk: p.run(s, f, chunk).clone())   # one pool, the same outputs
        self.assertEqual({tuple(prompts.graphs[b][0].pool()) for b in (16, 64)}, {tuple(engine.graphs)})
        own = self.build("cuda", buckets=(16, 64), parts=parts, share_pool=False)
        own.prepare()
        pools = {tuple(own.graphs[b][0].pool()) for b in (16, 64)}
        self.assertEqual(len(pools), 2)                         # share_pool False: a pool a bucket
        self.assertNotIn(tuple(engine.graphs), pools)

    @unittest.skipIf(not CUDA, "no CUDA device")
    def test_a_chunk_runs_in_the_smallest_captured_bucket_that_holds_it(self):
        prompts = self.build("cuda", buckets=(16, 64))
        prompts.prepare()
        self.assertEqual([prompts.choose(n) for n in (1, 10, 16, 17, 64, 65)], [16, 16, 16, 64, 64, None])
        self.assertIsNotNone(prompts.run(0, 0, [1] * 10))
        self.assertIsNone(prompts.run(1, 0, [1] * 70))   # past every bucket: the eager path


class ArenaTests(unittest.TestCase):
    def test_a_chunk_captured_after_the_load_leaves_the_steps_their_memory(self):
        # A warm start captures its prompt chunks before its largest score has run: a 2,048-token chunk's graph took
        # the bytes that score needed, and the engine died of it in the background
        from types import SimpleNamespace
        from unittest import mock
        from crit_plugins.prompt_graphs import PromptGraphs, PromptsRefused
        asked = []
        memory = SimpleNamespace(arena=600, headroom=200, keeps=lambda: 800, need=asked.append,
                                 free=lambda release=False: 1500)
        with mock.patch("crit_plugins.memory.of", return_value=memory):
            prompts = PromptGraphs(lambda batch: batch.tokens_t, device="cpu", buckets=(16, 64), needs=lambda n: 20 * n)
            prompts._leave_the_arena(16)
            with self.assertRaisesRegex(PromptsRefused, "64-token prompt chunk"):
                prompts._leave_the_arena(64)
            self.assertEqual(asked, [320, 1280])   # the givers were asked for the bytes first
            memory.arena = 0                       # a capture of the load's own: the arena is sized after it
            prompts._leave_the_arena(64)


if __name__ == "__main__":
    unittest.main()
