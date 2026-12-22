"""indexed-attention: its code mounts beside model-template's and registers what entry.json says it provides."""
import json
from pathlib import Path
import types
import unittest

HERE = Path(__file__).resolve().parents[1]


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = mounted(entry["source"])
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))

    def test_a_tokens_own_block_follows_its_chosen_blocks_in_block_order(self):
        # The attention's list of a token: the blocks the kernel chose (ascending, -1 past them), then the block the
        # token lies in where that one is not complete. It is what sorting them gives, without the sort.
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        from types import SimpleNamespace
        from crit.models import mounted
        block = mounted("indexed_attention").IndexedAttention
        g = torch.Generator().manual_seed(4)
        size, top = 4, 6
        positions = torch.randint(0, 200, (64,), generator=g)
        positions[:4] = torch.tensor([0, 3, 4, 7])   # no complete block; its first block's end; one block; two
        ends = (positions + 1) // size
        picked = torch.full((64, top), -1, dtype=torch.int32)
        for t in range(64):
            chosen = torch.randperm(int(ends[t]), generator=g)[:top].sort().values
            picked[t, :len(chosen)] = chosen.to(torch.int32)
        found = block._tail(SimpleNamespace(m=SimpleNamespace(torch=torch), block=size, _own_block=None), picked,
                            positions)
        tail = torch.where((positions + 1) % size != 0, positions // size, -1)
        both = torch.cat([picked.long(), tail[:, None]], dim=1)
        big = torch.iinfo(torch.int64).max
        both = torch.where(both < 0, big, both).sort(dim=-1).values
        self.assertEqual((found.dtype, tuple(found.shape)), (torch.int32, (64, top + 1)))
        self.assertTrue(torch.equal(found.long(), torch.where(both == big, -1, both)))


class ExactnessTests(unittest.TestCase):
    def test_its_selection_states_its_scores_level(self):
        from crit.models import mounted
        module = mounted("indexed_attention")
        block = module.IndexedAttention.__new__(module.IndexedAttention)
        shares = []   # what the attention plugin answers for the block's pool
        block.m = types.SimpleNamespace(
            attention=types.SimpleNamespace(shares_prompt_blocks=lambda pool, heads, dtype: bool(shares)),
            pools={"kv": object()}, torch=types.SimpleNamespace(bfloat16=None))
        block.pool, block.heads = "kv", 8
        block.sparse, block.kernel, block.full_scores = False, None, False
        self.assertEqual(block.exactness(), {"decode": None, "prompt": None})
        block.sparse = True
        self.assertEqual(block.exactness(), {"decode": "repeatable", "prompt": "repeatable"})
        block.full_scores = True   # strict without the kernel: every token scored against every block the pool holds
        self.assertEqual(block.exactness(), {"decode": "row-exact", "prompt": "exact"})
        block.full_scores, block.kernel = False, object()
        self.assertEqual(block.exactness(), {"decode": "row-exact", "prompt": "exact"})
        shares.append(True)   # neighbouring prompt tokens' blocks read once for all of them: sums over their lists
        self.assertEqual(block.exactness(), {"decode": "row-exact", "prompt": "repeatable"})


if __name__ == "__main__":
    unittest.main()


class WorkspaceTests(unittest.TestCase):
    def test_the_selection_scores_into_one_size_whatever_the_step_holds(self):
        # Sized to each step's tokens and blocks, the kernel's buffer took a new size at every prompt chunk of a
        # growing sequence, and Core's step pool kept a segment of each: one size keeps one.
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        from types import SimpleNamespace
        from crit.models import mounted
        block = mounted("indexed_attention").IndexedAttention.__new__(mounted("indexed_attention").IndexedAttention)
        block.m = SimpleNamespace(torch=torch)
        sizes = {block._workspace("cpu", blocks).numel() for blocks in (16, 300, 4096)}
        self.assertEqual(sizes, {block.score_bytes // 4})
        self.assertEqual(block._workspace("cpu", 16).dtype, torch.float32)
        # a bound below one token's scores (a test's score_bytes of 1: a token a group) still holds that token's
        block.score_bytes = 1
        self.assertEqual(block._workspace("cpu", 16).numel(), 16)
