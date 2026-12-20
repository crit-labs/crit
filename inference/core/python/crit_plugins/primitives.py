"""The arithmetic primitives plugins share, declared once (primitives.json): a routed expert block's activation and a
pooled recurrence's update rule. Every plugin that computes, stores or checks one reads its name, shape and kernel id
here instead of spelling them itself: the GPU kernel wrappers (whose integer ids are the table's kernel_id), the CPU
tier, the declared host arithmetic, the references, the bundle layout and the model plugins' config names.

Each primitive is computed on several tiers (the table's `tiers`). An entry either has its formula on a tier, or
declares it absent there with the reason (`absent`). A tier lists what it computes beside its own code, and
tests/test_primitives.py holds each tier's list, and each torch tier's formula, to the table: a new activation or
rule is a table entry plus its formula on each tier, or an absence it states; one that misses a tier fails, naming
the tier and where its formula lives.

    activation("relu2")            # {"gated": False, "kernel_id": 3, "caps": 0, ...}; ValueError naming the known
    gated("relu2"), kernel_ids()   # False; {"silu": 0, ...}
    check_activation(name, caps, "an experts plugin")   # the name known and its caps as many as it takes
    computes("cpu"), absent_on("relu2", "gguf")
    of_config("gelu_pytorch_tanh")  # "gelu_tanh": a model config's activation name, or None
    gate_product(name, gate, up, caps)   # the formula in torch, in the inputs' dtype (FP64 for the references)
    rule(geometry), rule_id(geometry)    # a recurrence geometry's update rule ("delta" by default) and its kernel id
"""
import functools
import json
from pathlib import Path

ACTIVATIONS, RULES = "expert_activations", "recurrence_rules"


@functools.cache
def table():
    return json.loads(Path(__file__).with_name("primitives.json").read_text(encoding="utf-8"))


def _entries(kind):
    return table()[kind]["activations" if kind == ACTIVATIONS else "rules"]


def tiers(kind=ACTIVATIONS):
    """{tier: where its formulas live} of a kind of primitive."""
    return dict(table()[kind]["tiers"])


def activation(name):
    """A routed expert block's activation: {gated, kernel_id, caps, config_names, formula, absent}. ValueError naming
    the known ones."""
    found = _entries(ACTIVATIONS).get(name)
    if found is None:
        raise ValueError(f"a routed block's activation is one of {', '.join(_entries(ACTIVATIONS))}, not {name!r}")
    return found


def activations():
    """The activations' names in the table's order."""
    return tuple(_entries(ACTIVATIONS))


def gated(name):
    """Whether a block of this activation has gate rows (relu2's has none: its bundles hold the up rows alone)."""
    return bool(activation(name)["gated"])


def kernel_ids():
    """{activation: the id the experts kernels number it by}."""
    return {name: int(entry["kernel_id"]) for name, entry in _entries(ACTIVATIONS).items()}


def absent_on(name, tier, kind=ACTIVATIONS):
    """Why a primitive has no formula on a tier, or None where it has one."""
    entries = _entries(kind)
    if name not in entries:
        raise ValueError(f"no {kind} entry {name!r} (known: {', '.join(entries)})")
    if tier not in table()[kind]["tiers"]:
        raise ValueError(f"no {kind} tier {tier!r} (tiers: {', '.join(table()[kind]['tiers'])})")
    return entries[name]["absent"].get(tier)


def computes(tier, kind=ACTIVATIONS):
    """The primitives a tier has a formula for, in the table's order."""
    return tuple(name for name in _entries(kind) if absent_on(name, tier, kind) is None)


def check_activation(name, caps=None, who="the experts plugin", tier=None):
    """The checks every experts plugin's activate() makes: a known activation, with as many positive caps as it takes
    (softcapped_silu and clamped_silu: (gate, up)), and one `tier` computes where one is named. ValueError naming `who`."""
    entry = activation(name)
    taken = int(entry["caps"])
    if (taken > 0) != (caps is not None) or (caps is not None and (len(caps) != taken or min(caps) <= 0)):
        takers = [n for n, e in _entries(ACTIVATIONS).items() if e["caps"]]
        raise ValueError(f"{who}: {' and '.join(takers)}, and only {'it' if len(takers) == 1 else 'they'}, "
                         f"take{'s' if len(takers) == 1 else ''} positive caps (gate, up)")
    if tier is not None and absent_on(name, tier):
        raise ValueError(f"{who}: {name} blocks are not computed on the {tier} tier ({absent_on(name, tier)}); it "
                         f"computes {', '.join(computes(tier))}")
    return entry


def of_config(value):
    """The activation a model config's activation name (hidden_act, ...) means, or None where none does."""
    return next((name for name, entry in _entries(ACTIVATIONS).items() if value in entry["config_names"]), None)


def gate_product(name, gate, up, caps=None):
    """The activation's formula over torch tensors, in their dtype: act(gate) * up for a gated block; for an ungated
    one (gate None) relu(up)^2. The references' formula (FP64); a tier whose bits follow another order computes its
    own and is held to this one."""
    import torch
    if name == "silu":
        return torch.nn.functional.silu(gate) * up
    if name == "gelu_tanh":
        return torch.nn.functional.gelu(gate, approximate="tanh") * up
    if name == "softcapped_silu":
        return caps[0] * torch.tanh(gate / caps[0]) * torch.sigmoid(gate) * (caps[1] * torch.tanh(up / caps[1]))
    if name == "clamped_silu":
        return torch.nn.functional.silu(gate.clamp(max=caps[0])) * up.clamp(min=-caps[1], max=caps[1])
    if name == "relu2":
        return torch.relu(up) * torch.relu(up)
    activation(name)   # a known name without a formula here fails the table's test; an unknown one fails now
    raise NotImplementedError(f"no torch formula for activation {name!r} (crit_plugins.primitives.gate_product)")


def rules():
    """The recurrence update rules' names in the table's order."""
    return tuple(_entries(RULES))


def rule(geometry):
    """A pooled recurrence geometry's update rule ({"rule": ...} or an object with .rule; "delta" by default).
    ValueError naming the known ones."""
    found = geometry.get("rule", "delta") if isinstance(geometry, dict) else getattr(geometry, "rule", "delta")
    if found not in _entries(RULES):
        raise ValueError(f"a recurrence rule is one of {', '.join(_entries(RULES))}, not {found!r}")
    return found


def rule_id(geometry):
    """The kernel id of a geometry's update rule (the scan kernels' delta 0, linear 1)."""
    return int(_entries(RULES)[rule(geometry)]["kernel_id"])


__all__ = ["absent_on", "activation", "activations", "check_activation", "computes", "gate_product", "gated",
           "kernel_ids", "of_config", "rule", "rule_id", "rules", "tiers"]
