"""The formats experts are stored in, one interface each (stored()): how an expert is a bundle, which kernel runs the
rows of a slot and what computes them on the CPU. A new format is a class here."""
from crit_plugins import primitives

from . import cpu_bundles, cpu_tier, device_dispatch, gguf_experts
from .decide import CPU_FORMATS
from .slot_sizes import UNIT


class Tensors:
    """An expert's stored tensors (BF16, FP8, NVFP4, INT4, MXFP4): bundles of the CPU tier's layout for the formats it
    computes, so the device and the CPU read the same bytes, and of grouped-experts' for the rest."""

    kernel = "grouped-experts"
    one_order = False   # prompt rows have an arithmetic of their own (prompt_arithmetic)

    def __init__(self, name, code):
        self.name, self.code = name, code
        self.bundles = cpu_bundles if name in CPU_FORMATS else code["grouped_bundles"]

    def content(self):
        """What the bundles hold beside the checkpoint's identity and the experts' geometry, for a store's key."""
        return []

    def layout(self, hidden, inter, gated):
        return self.bundles.layout(self.name, hidden, inter, **({} if gated else {"gated": False}))

    def format_of(self, layer):
        """The format of one layer's experts (None: of the engine's)."""
        return self.name

    def layout_of(self, layout, layer):
        """The layout of one layer's bundles, of the engine's (layout())."""
        return layout

    def pack(self, gate_up, down, layer, layout, gated):
        return self.bundles.pack(gate_up, down, self.name, **({} if gated else {"gated": False}))

    def pieces(self, bundle, layout, layer):
        """[(the store's layer, a slot's bytes)] of one expert's bundle."""
        return [(layer, bundle)]

    def rows(self, offload):
        """The device's rows over bundles in slots, made for one engine."""
        _, _, format, hidden, inter = offload.shape
        return device_dispatch.KernelRoutes(
            offload.kernel, offload.bundle_layout, self.code["grouped_bundles"].kernel_layout, format, hidden, inter,
            a4=offload.a4, scratch=offload.scratch(), activation=offload.activation, caps=offload.caps,
            layouts=self.layouts(offload.bundle_layout))

    def layouts(self, layout):
        """{layer: its bundles' layout} where layers differ, else None."""
        return None

    def tier_gates(self):
        """The gates the CPU tier computes."""
        return primitives.computes("cpu")

    def tier(self, offload):
        """The CPU tier for these bundles; raises where it does not build."""
        _, _, format, hidden, inter = offload.shape
        return cpu_tier.CpuTier(hidden, inter, format, self.code["arithmetic"], self.code["quantized"], native=True,
                                workers=offload.options["workers"], pin=offload.options["pin"], gated=offload.gated)


class Mixed(Tensors):
    """Stored tensors in a format a layer (a checkpoint that keeps some layers' experts wider than the rest): each
    layer's bundles in its own format's layout, the kernel's rows read each layer as it is stored. The slots' memory is
    in rows of the narrowest format's bundle (the layout's `unit`) and a wider bundle takes whole rows of it, so every
    format's matrices keep a stride the kernel's copy engine reads. The CPU tier computes one format, so every miss goes
    over the link, where the cache's slots are of a few sizes (slot_sizes.py)."""

    def __init__(self, code, layers, formats):
        self.name, self.code = "mixed", code
        self.formats = {int(k): str(v) for k, v in dict(formats or {}).items()}
        if sorted(self.formats) != list(range(int(layers))):
            raise ValueError(f"mixed experts take the format of every layer 0 .. {int(layers) - 1}, not of "
                             f"{sorted(self.formats)}")
        self.kinds = {name: Tensors(name, code) for name in sorted(set(self.formats.values()))}

    def content(self):
        return [sorted(self.formats.items())]

    def format_of(self, layer):
        if layer is None:   # the engine's: the 4-bit one its options speak of, where it has one
            return "nvfp4" if "nvfp4" in self.kinds else next(iter(self.kinds))
        return self.formats[int(layer)]

    def layout(self, hidden, inter, gated):
        found = {name: kind.layout(hidden, inter, gated) for name, kind in self.kinds.items()}
        unit = -(-min(int(own["bundle_bytes"]) for own in found.values()) // UNIT) * UNIT
        size = {name: -(-int(own["bundle_bytes"]) // unit) * unit for name, own in found.items()}
        return {"bundle_bytes": max(size.values()), "format": self.name, "hidden": int(hidden), "inter": int(inter),
                "gated": bool(gated), "unit": unit, "formats": dict(self.formats), "layouts": found, "components": {},
                "sizes": {layer: size[name] for layer, name in self.formats.items()}}

    def layout_of(self, layout, layer):
        return layout["layouts"][self.format_of(layer)]

    def layouts(self, layout):
        return {layer: self.layout_of(layout, layer) for layer in self.formats}

    def pack(self, gate_up, down, layer, layout, gated):
        import torch
        own = self.kinds[self.format_of(layer)].pack(gate_up, down, layer, None, gated).view(-1)
        bundle = torch.zeros(int(layout["bundle_bytes"]), dtype=torch.uint8, device=own.device)
        bundle[:own.numel()] = own
        return bundle


class Gguf(Tensors):
    """A GGUF checkpoint's experts as the file stores them, each layer in formats of its own (gguf_experts.py)."""

    kernel = "gguf-rows"
    one_order = True    # gguf-rows' prompt rows are its decode rows' order

    def __init__(self, layers, formats):
        self.name = "gguf"
        self.formats = {int(k): tuple(v) for k, v in dict(formats or {}).items()}
        if sorted(self.formats) != list(range(int(layers))):
            raise ValueError(f"GGUF experts take the formats of every layer 0 .. {int(layers) - 1}, not of "
                             f"{sorted(self.formats)}")

    def content(self):
        return [sorted(self.formats.items())]   # another quantization of the checkpoint is another store

    def layout(self, hidden, inter, gated):
        return gguf_experts.layout(self.formats, hidden, inter)

    def pack(self, gate_up, down, layer, layout, gated):
        return gguf_experts.pack(gate_up, down, layout, layer)

    def pieces(self, bundle, layout, layer):   # an outsized layer's bundle in pieces of a slot each
        return gguf_experts.pieces(bundle, layout, layer)

    def rows(self, offload):
        return gguf_experts.GgufRoutes(offload.kernel, offload.bundle_layout, activation=offload.activation,
                                       caps=offload.caps)

    def tier_gates(self):
        return primitives.computes("gguf")

    def tier(self, offload):   # in torch, gguf-rows' declared order with the kernel's splits on this device
        splits = gguf_experts.tier_splits(offload.kernel, offload.bundle_layout, offload.device)
        return gguf_experts.GgufCpuTier(offload.bundle_layout, offload.shape[1], splits, activation=offload.activation,
                                        caps=offload.caps)


def stored(format, code, layers, formats):
    """The format experts are begun in: a GGUF's with every layer's types, mixed with every layer's format, else the
    tensors' of that name."""
    if format == "gguf":
        return Gguf(layers, formats)
    if format == "mixed":
        return Mixed(code, layers, formats)
    if formats is not None:
        raise ValueError("formats are a GGUF checkpoint's (format gguf) or of experts stored in several (format mixed)")
    return Tensors(format, code)
