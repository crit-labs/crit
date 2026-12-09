"""moe: its code mounts beside model-template's and registers what entry.json says it provides."""
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1]


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = mounted(entry["source"])
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))

    def test_the_shared_rows_join_the_combine_wherever_one_experts_call_takes_the_steps_rows(self):
        # Context.experts_fuse: the gated add in the experts' combine for any step the experts slot takes in one call,
        # an experts:phases plugin's decode rounds and whole prompt steps included; a step it takes in two calls
        # (decode rows and a prompt chunk apart) adds the shared rows after, through the norms' gated_add
        import torch
        from crit.models import mounted
        moe = mounted("moe")
        calls, adds, hooks, fused = [], [], [], {"gated_add"}

        class Experts:
            def forward(self, slot, h, ids, weights, prompt=None, rows=None, epilogue=None):
                calls.append((h.shape[0], prompt, epilogue is not None))
                hooks.append(None if epilogue is None else epilogue[0])
                if epilogue is None:
                    return torch.zeros(h.shape[0], 4)
                y, gate = epilogue[1]()
                return y.to(epilogue[3])

        class Norms:
            def gated_add(self, routed, shared, logits, activation, out_dtype):
                adds.append(activation)
                return (routed + shared.float()).to(out_dtype)

        class Router:
            typed = False

            def select(self, logits, top, bias=None):
                return torch.zeros(logits.shape[0], top, dtype=torch.int64), torch.ones(logits.shape[0], top)

        class Model:
            offload, phased_experts = False, True
            experts, norms, router = Experts(), Norms(), Router()
        Model.torch = torch

        class Batch:
            round, prompt, rows_t = True, False, None

        class Context:
            def __init__(self, prompt, groups):
                self.prompt, self.groups, self.batch = prompt, groups, Batch()

            def beside(self, fn, *args):
                class Now:
                    join = staticmethod(lambda: fn(*args))
                return Now()

            def mm(self, h, matrix):
                return h[:, :matrix]

            takes_routes = False

            def experts_fuse(self, slot, hook):
                return hook in fused

        block = moe.MoE.__new__(moe.MoE)
        block.m, block.slot, block.router, block.top, block.bias, block.fp32_weights = Model(), 3, 4, 2, None, False
        block.shared_gate = 1

        class Shared:
            def forward(self, h, ctx):
                return h + 1
        block.shared = Shared()
        h = torch.zeros(5, 4, dtype=torch.bfloat16)
        for prompt, groups, want in ((False, [(0, 5, False)], [(5, False, True)]),
                                     (True, [(0, 5, True)], [(5, True, True)]),
                                     (True, [(0, 2, False), (2, 3, True)], [(2, False, False), (3, True, False)])):
            calls.clear()
            adds.clear()
            out = block.forward(h, Context(prompt, groups))
            self.assertEqual(calls, want)
            self.assertEqual(adds, [] if want[0][2] else ["sigmoid"])
            self.assertTrue(torch.equal(out.float(), torch.ones(5, 4)))
        # where the call after the block takes routes (a streams residual's stream_add_norm) and the experts hand
        # them over, a decode call asks for routes; a prompt call, or experts that do not hand them, the gated add
        fused.add("routes")
        for prompt, takes, want in ((False, True, "routes"), (True, True, "gated_add"), (False, False, "gated_add")):
            hooks.clear()
            ctx = Context(prompt, [(0, 5, prompt)])
            ctx.takes_routes = takes
            block.forward(h, ctx)
            self.assertEqual(hooks, [want])
        fused.discard("routes")
        hooks.clear()
        ctx = Context(False, [(0, 5, False)])
        ctx.takes_routes = True
        block.forward(h, ctx)
        self.assertEqual(hooks, ["gated_add"])

    def test_a_decode_call_hands_the_experts_the_router_logits_where_both_plugins_take_that(self):
        # MoE._route: a decode call whose experts plugin takes route= (takes_routes) and whose router gives its rule
        # in device form (device_rule) passes the router's logits, bias and rule instead of routes, with routes() as
        # the fallback (the same ids and weights), an experts:phases plugin's decode call included; a prompt call, a
        # router without a device rule for these logits, an experts plugin without takes_routes and an expert cache
        # (offload) get routes as before.
        import torch
        from crit.models import mounted
        moe = mounted("moe")
        calls = []

        class Experts:
            takes_routes = True

            def forward(self, slot, h, ids, weights, route=None, prompt=None, rows=None):
                calls.append((ids is None, route))
                return torch.zeros(h.shape[0], 4)

        class Router:
            typed = True
            rule = (True, False, True, 0.0, 0.0, 1.0, 1)

            def select(self, logits, top, bias=None, weights_dtype=None):
                return torch.full((logits.shape[0], top), 7), torch.ones(logits.shape[0], top)

            def device_rule(self, logits, top, bias=None, weights_dtype=None):
                return (None, self.rule) if self.rule is not None else None

        class Model:
            offload, phased_experts = False, False
            experts, router = Experts(), Router()
        Model.torch = torch

        class Batch:
            round, prompt, rows_t = True, False, None

        class Context:
            def __init__(self, prompt):
                self.prompt, self.groups, self.batch = prompt, [(0, 3, prompt)], Batch()

            def mm(self, h, matrix):
                return h[:, :matrix]

        block = moe.MoE.__new__(moe.MoE)
        block.m, block.slot, block.router, block.top, block.bias, block.fp32_weights = Model(), 3, 4, 2, None, False
        block.shared = None
        h = torch.zeros(3, 4, dtype=torch.bfloat16)
        for phased in (True, False):   # an experts:phases plugin's decode call: one call over every row
            calls.clear()
            Model.phased_experts = phased
            block.forward(h, Context(False))
            (no_ids, route), = calls
            self.assertTrue(no_ids)
        logits, bias, rule, top, select = route
        self.assertEqual((tuple(logits.shape), bias, rule, top), ((3, 4), None, Router.rule, 2))
        ids, weights = select()
        self.assertTrue(torch.equal(ids, torch.full((3, 2), 7)))
        for change in ("prompt", "rule", "experts", "offload"):
            calls.clear()
            prompt = change == "prompt"
            Router.rule = None if change == "rule" else (True, False, True, 0.0, 0.0, 1.0, 1)
            Experts.takes_routes = change != "experts"
            Model.offload = change == "offload"
            block.forward(h, Context(prompt))
            self.assertEqual(calls, [(False, None)], change)


if __name__ == "__main__":
    unittest.main()
