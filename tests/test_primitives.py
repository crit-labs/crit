"""The arithmetic primitives are declared once (crit_plugins/primitives.json): a routed expert block's activation and
a pooled recurrence's update rule, each with its formula on every tier or its absence there stated.

Each tier lists what it computes beside its own code (a literal the test reads without importing the tier, so the
CUDA and C++ tiers are held too), and the torch formulas are run: every tier's list must be the table's, a kernel's
integer ids the table's kernel_id, and the FP64 scalar reference must compute what the table's torch formula does.
A new activation or rule is a table entry plus its formula on each tier, or an absence it states: one that misses a
tier fails here, naming the tier and where its formula lives."""
import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference/core/python"))

from crit_plugins import primitives  # noqa: E402

try:
    import torch
except ImportError:
    torch = None

EXPERTS, RECURRENCE = ROOT / "inference/techniques/experts", ROOT / "inference/techniques/recurrence"
KERNELS = ROOT / "kernels/techniques"

# Where each tier states what it computes: {tier: [(file, the literal's name)]}. A dict literal lists kernel ids.
ACTIVATION_TIERS = {
    "reference": [(EXPERTS / "expert-streamed-prefill/code/reference.py", "ACTIVATIONS")],
    "kernel": [(KERNELS / "experts/grouped-experts/torch-ext/grouped_experts/__init__.py", "ACTIVATIONS")],
    "fallback": [(EXPERTS / "grouped-experts/code/fallback.py", "COMPUTES")],
    "declared": [(EXPERTS / "host-expert-arithmetic/code/declared.py", "COMPUTES"),
                 (KERNELS / "experts/grouped-experts/torch-ext/grouped_experts/__init__.py", "DECLARED")],
    "cpu": [(EXPERTS / "host-expert-tier/code/bundles.py", "COMPUTES")],
    "gguf": [(EXPERTS / "expert-offload/code/gguf_experts.py", "COMPUTES")],
}
RULE_TIERS = {
    "reference": [(RECURRENCE / "recurrent-state-recovery/code/reference.py", "RULES")],
    "torch": [(RECURRENCE / "recurrent-state-recovery/code/device_states.py", "RULES")],
    "kernel": [(KERNELS / "recurrence/recurrent-scans/torch-ext/recurrent_scans/__init__.py", "RULES")],
    "chunked": [(RECURRENCE / "recurrent-state-recovery/code/device_states.py", "CHUNKED_RULES")],
}


def literal(path, name):
    """The value of a module-level `name = <literal>` in `path`, read without importing it."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{path.relative_to(ROOT).as_posix()} states no {name}")


def problems(kind, sources):
    """What the tiers' own lists say against the table: each a sentence naming the tier and its file."""
    found = []
    entries = primitives.table()[kind]["activations" if kind == primitives.ACTIVATIONS else "rules"]
    tiers = primitives.tiers(kind)
    if set(tiers) != set(sources):
        found.append(f"the table's tiers {sorted(tiers)} are not the tiers this test reads {sorted(sources)}")
    for tier, places in sources.items():
        expected = set(primitives.computes(tier, kind)) if tier in tiers else set()
        for path, name in places:
            where = f"{path.relative_to(ROOT).as_posix()} {name}"
            stated = literal(path, name)
            for missing in sorted(expected - set(stated)):
                found.append(f"{kind} {missing!r}: the {tier} tier ({tiers[tier]}) has no formula for it ({where}); "
                             f"add it there, or state why it is absent: primitives.json absent.{tier}")
            for extra in sorted(set(stated) - expected):
                found.append(f"{kind} {extra!r}: the {tier} tier computes it ({where}) but the table "
                             + ("has no such entry" if extra not in entries else "states it absent there"))
            if isinstance(stated, dict):   # a kernel's integer ids
                for item, number in stated.items():
                    if item in entries and number != entries[item]["kernel_id"]:
                        found.append(f"{kind} {item!r}: the {tier} tier numbers it {number}, the table's kernel_id "
                                     f"is {entries[item]['kernel_id']} ({where})")
    return found


def scalar_reference():
    spec = importlib.util.spec_from_file_location("streamed_reference",
                                                  EXPERTS / "expert-streamed-prefill/code/reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TableTests(unittest.TestCase):
    def test_every_tier_computes_what_the_table_says_or_states_why_not(self):
        self.assertEqual(problems(primitives.ACTIVATIONS, ACTIVATION_TIERS), [])
        self.assertEqual(problems(primitives.RULES, RULE_TIERS), [])

    def test_an_entry_names_each_tier_once_and_the_kernel_ids_are_distinct(self):
        for kind in (primitives.ACTIVATIONS, primitives.RULES):
            entries = primitives.table()[kind]["activations" if kind == primitives.ACTIVATIONS else "rules"]
            ids = [e["kernel_id"] for e in entries.values()]
            self.assertEqual(len(ids), len(set(ids)), kind)
            for name, entry in entries.items():
                self.assertLessEqual(set(entry["absent"]), set(primitives.tiers(kind)), name)
                self.assertTrue(entry["formula"], name)
        self.assertEqual(primitives.kernel_ids(), {"silu": 0, "gelu_tanh": 1, "softcapped_silu": 2, "relu2": 3,
                                                   "clamped_silu": 4})
        self.assertEqual((primitives.of_config("swish"), primitives.of_config("gelu_pytorch_tanh"),
                          primitives.of_config("gelu")), ("silu", "gelu_tanh", None))
        self.assertFalse(primitives.gated("relu2"))
        self.assertEqual(primitives.computes("cpu"), ("silu", "relu2"))
        self.assertEqual((primitives.rule({}), primitives.rule_id({"rule": "linear"})), ("delta", 1))
        with self.assertRaisesRegex(ValueError, "a recurrence rule is one of delta, linear, not 'gla'"):
            primitives.rule({"rule": "gla"})

    def test_a_new_activation_without_its_tiers_fails_naming_each_missing_tier(self):
        table = json.loads(json.dumps(primitives.table()))
        table[primitives.ACTIVATIONS]["activations"]["gelu_erf"] = {
            "gated": True, "kernel_id": 4, "caps": 0, "config_names": ["gelu"], "formula": "gelu(gate) * up",
            "absent": {"gguf": "no converter writes it"}}
        with patch.object(primitives, "table", lambda: table):
            found = problems(primitives.ACTIVATIONS, ACTIVATION_TIERS)
            missing = {tier for tier in ACTIVATION_TIERS if tier != "gguf"
                       if any(f"the {tier} tier" in line and "'gelu_erf'" in line for line in found)}
            self.assertEqual(missing, {"reference", "kernel", "fallback", "declared", "cpu"}, found)
            self.assertTrue(any("grouped_experts/__init__.py ACTIVATIONS" in line for line in found), found)
            if torch is not None:   # and the references' torch formula has none either
                with self.assertRaisesRegex(NotImplementedError, "no torch formula for activation 'gelu_erf'"):
                    primitives.gate_product("gelu_erf", torch.zeros(1), torch.zeros(1))
        # a new rule likewise
        rules = json.loads(json.dumps(primitives.table()))
        rules[primitives.RULES]["rules"]["gated_linear"] = {"kernel_id": 2, "formula": "...", "absent": {}}
        with patch.object(primitives, "table", lambda: rules):
            found = problems(primitives.RULES, RULE_TIERS)
            self.assertEqual({t for t in RULE_TIERS if any(f"the {t} tier" in line for line in found)},
                             set(RULE_TIERS), found)

    def test_checks_every_experts_plugin_makes_come_from_the_table(self):
        primitives.check_activation("softcapped_silu", (2.0, 3.0), "x")
        for name, caps, said in (("softcapped_silu", None, "positive caps"), ("silu", (1.0, 1.0), "positive caps"),
                                 ("softcapped_silu", (1.0, -1.0), "positive caps"),
                                 ("clamped_silu", (1.0, 0.0), "positive caps"),
                                 ("gelu", None, "one of silu, gelu_tanh, softcapped_silu, relu2, clamped_silu")):
            with self.subTest(name=name, caps=caps), self.assertRaisesRegex(ValueError, said):
                primitives.check_activation(name, caps, "x")
        with self.assertRaisesRegex(ValueError, "gelu_tanh blocks are not computed on the declared tier"):
            primitives.check_activation("gelu_tanh", None, "grouped-experts", tier="declared")
        primitives.check_activation("relu2", None, "grouped-experts", tier="declared")


@unittest.skipIf(torch is None, "torch")
class FormulaTests(unittest.TestCase):
    def test_the_scalar_reference_computes_the_tables_formula(self):
        """expert-streamed-prefill's FP64 scalar block against the table's torch formula, every activation the
        reference tier computes: one expert, one token."""
        reference = scalar_reference()
        g = torch.Generator().manual_seed(3)
        hidden, inter = 8, 4
        x = torch.randn(1, hidden, generator=g, dtype=torch.float64)
        down = torch.randn(hidden, inter, generator=g, dtype=torch.float64)
        for name in primitives.computes("reference"):
            with self.subTest(activation=name):
                rows = (2 if primitives.gated(name) else 1) * inter
                gate_up = torch.randn(rows, hidden, generator=g, dtype=torch.float64)
                caps = (1.5, 2.0) if primitives.activation(name)["caps"] else None
                found = reference.moe_block(x.tolist(), [[0]], [[1.0]], lambda e: gate_up.tolist(),
                                            lambda e: down.tolist(), inter, activation=name, caps=caps)[0]
                both = gate_up @ x[0]
                h = (primitives.gate_product(name, both[:inter], both[inter:], caps) if primitives.gated(name)
                     else primitives.gate_product(name, None, both))
                expected = (down @ h).tolist()
                self.assertTrue(all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(found, expected)),
                                (found, expected))


if __name__ == "__main__":
    unittest.main()
