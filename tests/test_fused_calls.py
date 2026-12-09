"""Core's fused-call contract (crit_plugins.fused): the hooks an engine may fuse are those its norms plugin lists as
the kernel core's definitions, where the consumer slot's plugin says it takes hooks: the projections' hooks
(projections:fused) and the experts' epilogues (experts:fused) apart."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))


class Norms:
    fusable = ("silu_mul", "silu_gates", "gated_add", "sigmoid_mul", "not_a_hook")


class FusedCallsTests(unittest.TestCase):
    def test_each_consumer_takes_its_own_hooks_where_it_provides_the_fact(self):
        from crit_plugins.fused import EXPERT_HOOKS, HOOKS, experts_fusable, fusable
        self.assertEqual(fusable(Norms(), ["projections:fused"]), ("silu_mul", "silu_gates"))
        self.assertEqual(fusable(Norms(), []), ())
        self.assertEqual(experts_fusable(Norms(), ["experts:fused", "experts:bundles"]), ("gated_add",))
        self.assertEqual(experts_fusable(Norms(), ["experts:bundles"]), ())
        self.assertEqual(experts_fusable(object(), ["experts:fused"]), ())
        self.assertFalse(set(HOOKS) & set(EXPERT_HOOKS))
        self.assertEqual({name: where for name, (where, _) in EXPERT_HOOKS.items()},
                         {"gated_add": "epilogue", "routes": "handoff"})

    def test_the_attention_takes_its_epilogues_where_it_provides_attention_fused(self):
        from crit_plugins.fused import ATTENTION_HOOKS, EXPERT_HOOKS, HOOKS, attention_fusable
        self.assertEqual(attention_fusable(Norms(), ["attention:fused", "attention:lse"]), ("sigmoid_mul",))
        self.assertEqual(attention_fusable(Norms(), ["attention:lse"]), ())
        self.assertEqual(attention_fusable(object(), ["attention:fused"]), ())
        self.assertFalse(set(ATTENTION_HOOKS) & (set(HOOKS) | set(EXPERT_HOOKS)))
        self.assertTrue(all(where == "epilogue" for where, _ in ATTENTION_HOOKS.values()))

    def test_a_shaped_hook_is_asked_with_its_shape_and_named_by_its_first_item(self):
        from crit_plugins.fused import HOOKS, SHAPED, hook_name
        self.assertTrue(set(SHAPED) <= set(HOOKS))
        self.assertEqual(hook_name("act_mul"), "act_mul")
        self.assertEqual(hook_name(("stream_sum", 4)), "stream_sum")
        self.assertEqual(HOOKS["act_mul"][0], "epilogue")

    def test_a_product_over_row_groups_cuts_only_an_epilogues_row_arguments(self):
        # softplus_decay's bias and rate are one value a column: whole in every group's call, even where the
        # columns are as many as the rows (32 value heads, 32 rows)
        import torch
        sys.path.insert(0, str(ROOT / "models" / "core" / "model-template" / "code"))
        try:
            import rows as model_rows
        finally:
            sys.path.pop(0)
        from crit_plugins.fused import HOOKS, ROW_ARGUMENTS
        self.assertTrue(set(ROW_ARGUMENTS) <= set(HOOKS))
        bias, rate, streams = torch.arange(32.0), torch.arange(32.0) + 1, torch.zeros(32, 4, 8)
        hook = model_rows._cut({"epilogue": ("softplus_decay", bias, rate)}, 32, 16, 32)
        self.assertIs(hook["epilogue"][1], bias)
        self.assertIs(hook["epilogue"][2], rate)
        cut = model_rows._cut({"epilogue": ("stream_sum", streams, "sigmoid", 0.25)}, 32, 16, 32)["epilogue"]
        self.assertEqual((tuple(cut[1].shape), cut[2:]), ((16, 4, 8), ("sigmoid", 0.25)))
        self.assertEqual(model_rows._cut({"prologue": "silu_mul"}, 32, 0, 16), {"prologue": "silu_mul"})


if __name__ == "__main__":
    unittest.main()
