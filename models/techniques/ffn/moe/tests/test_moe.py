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

    def test_the_experts_take_a_steps_rows_in_as_few_calls_as_their_plugin_allows(self):
        # The block in the step program (crit_plugins.program) over stand-ins of its plugins. One call takes a decode
        # step's rows or a prompt chunk's, and there the experts add the shared rows themselves. An experts:phases plugin
        # or an expert cache is told the phase, and takes a step of decode rows and a prompt chunk in two calls, whose
        # rows the shared ones join after.
        import torch
        from importlib import import_module
        from types import SimpleNamespace
        from crit.models import mounted
        from crit_plugins.program import Program
        moe = mounted("moe")
        blocks = import_module("..template.blocks", moe.__package__)
        calls, bf16 = [], torch.bfloat16

        class Projections:
            def matmul(self, x, matrix, out_dtype=None, prompt=False):
                return (x.float() @ matrix.T).to(out_dtype or x.dtype)

        class Norms:
            fusable = ("gated_add",)

            def gated_add(self, x, y, gate=None, activation="none", out_dtype=None):
                calls.append(f"add {activation}")
                return self.joined(x, y, gate).to(out_dtype)

            @staticmethod
            def joined(x, y, gate):
                return x.float() + (1.0 if gate is None else 1 / (1 + torch.exp(-gate.float()))) * y.float()

        class Router:
            typed = True

            def select(self, logits, top, bias=None, weights_dtype=None):
                assert weights_dtype == bf16
                weights, ids = logits.float().softmax(-1).topk(top, dim=-1)
                return ids, weights

        class Experts:
            def __init__(self, fused):
                self.fused = fused

            def fuses(self, layer, hook, prompt=False):
                return self.fused and hook == "gated_add"

            def forward(self, layer, x, ids, weights, prompt=None, rows=None, epilogue=None):
                calls.append((x.shape[0], prompt, epilogue and epilogue[0]))
                found = x.float() * (weights * (ids + 1)).sum(-1, keepdim=True)
                if epilogue is None:
                    return found
                _, asked, activation, dtype = epilogue
                assert activation == "sigmoid"
                return Norms.joined(found, *asked()).to(dtype)

        g = torch.Generator().manual_seed(3)
        router, gate_up, down, gate = (torch.randn(*shape, generator=g) for shape in ((4, 8), (32, 8), (8, 16), (1, 8)))
        h = torch.randn(5, 8, generator=g).to(bf16)
        decode, prompt, mixed = [(0, 5, False)], [(0, 5, True)], [(0, 2, False), (2, 5, True)]

        class Shared:
            def forward(self, h, ctx):
                return ctx.mm(ctx.mm(h, gate_up)[:, :16], down)

        def rows(groups, offload=False, phased=False, fused=True):
            del calls[:]
            facts = {"experts": ["experts:fused", *["experts:offload"] * offload]}
            slots = {"projections": Projections(), "norms": Norms(), "router": Router(), "experts": Experts(fused)}
            program = Program(slots, lambda slot: facts.get(slot, ()), "cpu")
            program.eager = True   # recorded, as in a capture
            m = SimpleNamespace(torch=torch, program=program, offload=offload, phased_experts=phased, **{
                slot: program.faces[slot] for slot in ("norms", "router", "experts")})
            block = moe.MoE.__new__(moe.MoE)
            block.m, block.slot, block.router, block.shared, block.shared_gate = m, 3, router, Shared(), gate
            block.top, block.bias, block.fp32_weights = 2, None, False
            block.latent_in = block.latent_out = None
            ctx = blocks.Context(m, SimpleNamespace(round=False, positions_t=None), groups, None)
            found = ctx.run(block.forward, h, ctx)
            self.assertEqual(program.again, 0)
            return found, list(calls)

        want, apart = rows(decode, fused=False)
        self.assertEqual(apart, [(5, None, None), "add sigmoid"])
        for groups, made, launches in (
                (decode, {}, [(5, None, "gated_add")]),
                (prompt, {}, [(5, None, "gated_add")]),
                (mixed, {}, [(5, None, "gated_add")]),
                (decode, {"phased": True}, [(5, False, "gated_add")]),
                (prompt, {"phased": True}, [(5, True, "gated_add")]),
                (mixed, {"phased": True}, [(2, False, None), (3, True, None), "add sigmoid"]),
                (decode, {"offload": True}, [(5, False, "gated_add")])):
            with self.subTest(groups=groups, **made):
                found, seen = rows(groups, **made)
                self.assertEqual(seen, launches)
                self.assertTrue(torch.equal(found, want))

    def test_an_experts_plugin_that_keeps_stores_restores_a_layer_instead_of_loading_it(self):
        # load_experts asks the experts plugin to restore the layer's store for what it is packed from (the
        # checkpoint's identity of the layer's tensors and the reading code); only where none is kept does it load
        # every expert and keep the store, with the model facts the loads set. Without identity (a GGUF) or without
        # restore/keep it loads as before.
        from types import SimpleNamespace
        from crit.models import mounted
        moe = mounted("moe")
        kept, loads = {}, []

        class Experts:
            def restore(self, slot, key):
                return kept.get(json.dumps(key, sort_keys=True))

            def keep(self, slot, key, facts):
                kept[json.dumps(key, sort_keys=True)] = facts

        identities = []

        def model(identity=True, experts=None):
            ck = SimpleNamespace(hold=lambda prefix, lend=False: None, release=lambda: None)
            if identity:
                ck.identity = lambda prefix: identities.append(prefix) or [
                    [prefix + "0.gate_proj.weight", "model.safetensors", 10, 20, 0, 8]]
            return SimpleNamespace(ck=ck, experts=experts or Experts(), device="cuda", layers=2, expert_format="nvfp4",
                                   expert_want=lambda layer: "nvfp4" if layer == 2 else None,   # the draft layer's
                                   parts=SimpleNamespace(facts=lambda slot: {"experts:bundles"}))

        def layer(m, number=2):
            found = moe.MoE.__new__(moe.MoE)
            found.m, found.layer, found.slot, found.count = m, number, number, 4
            found.prefix, found.interleaved = f"layers.{number}.mlp.experts.", False

            def load(device):
                loads.append(number)
                m.draft_experts = "stored bf16, re-encoded to nvfp4"
            found._load_experts = load
            return found

        first = model()
        self.assertEqual(moe.MoE._kept_key(layer(first), "cuda"), moe.MoE._kept_key(layer(first), "cuda"))
        identities.clear()
        layer(first).load_experts()
        self.assertEqual(loads, [2])
        self.assertEqual(identities, ["layers.2.mlp.experts."])   # thousands of names: read once
        (facts,) = kept.values()
        self.assertEqual(facts, {"draft_experts": "stored bf16, re-encoded to nvfp4", "decoded": False})
        again = model()
        layer(again).load_experts()
        self.assertEqual(loads, [2])
        self.assertEqual(again.draft_experts, "stored bf16, re-encoded to nvfp4")
        layer(model(identity=False)).load_experts()
        layer(model(experts=SimpleNamespace())).load_experts()
        self.assertEqual(loads, [2, 2, 2])
        self.assertEqual(len(kept), 1)

    def test_an_experts_plugin_that_loads_a_layer_at_once_gets_each_experts_gate_and_up_apart(self):
        # Experts read as stored go to an experts plugin's load_layer in one call, each expert's gate and up apart
        # (the plugin stacks them as it packs them); a plugin without load_layer gets load() of each expert, its gate
        # and up stacked (expert()), as does a model whose matrices hand no parts (a GGUF's).
        from types import SimpleNamespace
        from crit.models import mounted
        moe = mounted("moe")
        calls = []

        class Matrices:
            def has(self, base):
                return False

            def format(self, base):
                return "nvfp4"

            def expert_parts(self, gate, up, down, device):
                return "nvfp4", (gate, up), down

            def expert(self, gate, up, down, want, device):
                return "nvfp4", f"{gate}+{up}", down

        class Each:
            def load(self, slot, expert, gate_up, down, format="bf16"):
                calls.append(("load", slot, expert, gate_up, down, format))

        class AtOnce(Each):
            def load_layer(self, slot, experts, format="bf16"):
                calls.append(("layer", slot, experts, format))

        def load(experts, matrices=None):
            m = SimpleNamespace(ck=set(), experts=experts, matrices=matrices or Matrices(), layers=2, torch=None,
                                expert_format="nvfp4", expert_want=lambda layer: "nvfp4" if layer == 2 else None)
            found = moe.MoE.__new__(moe.MoE)
            found.m, found.layer, found.slot, found.count = m, 1, 1, 2
            found.prefix, found.interleaved = "layers.1.mlp.experts.", False
            found._load_experts("cpu")
            got = list(calls)
            calls.clear()
            return got

        p = "layers.1.mlp.experts."
        self.assertEqual(load(AtOnce()), [("layer", 1, [((f"{p}0.gate_proj", f"{p}0.up_proj"), f"{p}0.down_proj"),
                                                        ((f"{p}1.gate_proj", f"{p}1.up_proj"), f"{p}1.down_proj")],
                                           "nvfp4")])
        each = [("load", 1, e, f"{p}{e}.gate_proj+{p}{e}.up_proj", f"{p}{e}.down_proj", "nvfp4") for e in (0, 1)]
        self.assertEqual(load(Each()), each)

        class Whole(Matrices):
            expert_parts = None
        self.assertEqual(load(AtOnce(), Whole()), each)


if __name__ == "__main__":
    unittest.main()
