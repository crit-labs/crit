"""The slow-but-correct fallback: a stateless block crit has no technique for, run through the checkpoint's own
transformers module inside a crit engine.

A layout names it like any block: "ffn": {"block": "transformers"} for every FFN, or {"block": "auto", "routed":
"transformers"} for the routed layers alone; spec "module" names the module of the decoder layer it runs (default
"mlp"). The module class comes from the checkpoint's config (AutoModelForCausalLM.from_config, built once on the meta
device: no weights allocated), takes the checkpoint's own tensors under the block's prefix by the names the module
declares, in 16 bits on the engine's device, and computes what the reference does in the served dtype: eager
PyTorch, no crit kernel, no plugin slot (an MoE module routes its experts itself). Each block checks itself at load:
seeded probe rows through the module as served and through an FP64 copy on the host, refused past 16-bit rounding,
naming the layer, the module and the error. Stateful mixers (KV, recurrent states, convolution windows) need an
adapter to Core's pools and are not served here (fallback-design.md).

Exactness: the module's products are torch's GEMMs over the rows it is given, whose sums follow the row count. Where
the engine asks more than relaxed (the model's rows_alone) the block calls the module a row at a time, as a decode row
is, so each row's bits are its own and a prompt row has those of the same token decoded (decode row-exact, prompt
exact), at one call a row; else the step's rows in one call (repeatable).

transformers is imported only when a layout names the block: an engine without it never imports it."""

# A probe row's 16-bit result may leave the FP64 module's by this share of the largest value (a few BF16 ulps through
# a block's two or three products); a tensor read under the wrong name or dtype moves it by order one.
PARITY = 3e-2
PROBE_ROWS = 4


def _decoder(model):
    """The transformers model of the checkpoint on the meta device, once per engine, and its decoder's layers."""
    found = model.__dict__.get("_transformers_layers")
    if found is None:
        try:
            import transformers
        except ImportError:
            raise ValueError("model-template: the layout's transformers block runs the checkpoint's own transformers "
                             "module, and transformers is not installed") from None
        folder = getattr(model.ck, "folder", None)
        if folder is None or not (folder / "config.json").is_file():
            raise ValueError("model-template: the transformers block reads the checkpoint folder's config.json (a "
                             "folder of safetensors, not a GGUF)")
        config = transformers.AutoConfig.from_pretrained(str(folder))
        with model.torch.device("meta"):
            whole = transformers.AutoModelForCausalLM.from_config(config)
        found = model._transformers_layers = whole.get_decoder().layers
    return found


class TransformersBlock:
    """A decoder layer's stateless module (spec "module", default mlp) through transformers: forward(h, ctx) -> its
    rows."""

    def __init__(self, model, layer, prefix, spec):
        import copy
        torch = model.torch
        self.m, self.layer, self.name = model, layer, spec.get("module", "mlp")
        source = model.sources[layer] if layer < len(model.sources) else layer
        module = getattr(_decoder(model)[source], self.name, None)
        if module is None:
            raise ValueError(f"model-template: the checkpoint's transformers layer {source} has no module {self.name}")
        module = copy.deepcopy(module).to_empty(device="cpu")
        names = [n for n, _ in module.named_parameters()] + [n for n, _ in module.named_buffers()
                                                              if (prefix + n) in model.ck]
        missing = [prefix + n for n in names if (prefix + n) not in model.ck]
        if missing:
            raise ValueError(f"model-template: layer {layer}'s {self.name} through transformers declares tensors the "
                             f"checkpoint does not store under its names: {', '.join(missing[:4])}"
                             + (f" and {len(missing) - 4} more" if len(missing) > 4 else "")
                             + " (a checkpoint stored otherwise than the module, e.g. experts per expert where the "
                               "module fuses them, needs transformers' conversion mapping)")
        state = {}
        for n in names:
            value = model.ck.get(prefix + n, "cpu")
            if not value.is_floating_point() or value.element_size() > 4:
                raise ValueError(f"model-template: the transformers block reads 16- and 32-bit tensors, and "
                                 f"{prefix + n} is stored {value.dtype}")
            state[n] = value
        module.load_state_dict(state, strict=False)
        reference = copy.deepcopy(module).double().eval()
        self.module = module.to(device=model.device, dtype=torch.bfloat16).eval()
        self._check(reference, layer)

    def _check(self, reference, layer):
        """Block-by-block parity at load: seeded probe rows through the module as served and in FP64 on the host."""
        torch = self.m.torch
        g = torch.Generator().manual_seed(1000 + layer)
        rows = torch.randn(PROBE_ROWS, self.m.hidden, generator=g).bfloat16()
        with torch.no_grad():
            served = _first(self.module(rows.to(self.m.device)[None]))[0].double().cpu()
            expected = _first(reference(rows.double()[None]))[0]
        scale = float(expected.abs().max()) or 1.0
        error = float((served - expected).abs().max()) / scale
        if not error <= PARITY:
            raise ValueError(f"model-template: layer {layer}'s {self.name} through transformers leaves its FP64 copy "
                             f"by {error:.3g} of its largest value (limit {PARITY:g})")
        self.parity = error

    def exactness(self):
        """The level of the module's rows (the module's description: Exactness)."""
        from crit_plugins.arithmetic import ALONE, CALL, kept
        if self.m.rows_alone:
            return kept(ALONE, ALONE)
        return kept(CALL, CALL)

    def forward(self, h, ctx):
        return ctx.compute(self._rows, h)

    def _rows(self, h):
        torch = self.m.torch
        rows = h.to(torch.bfloat16)
        with torch.no_grad():
            if self.m.rows_alone:   # a row at a time, as it is decoded (Exactness)
                out = torch.cat([_first(self.module(rows[i:i + 1][None]))[0] for i in range(rows.shape[0])])
            else:
                out = _first(self.module(rows[None]))[0]
        return out.to(h.dtype)


def _first(out):
    """A module's rows: an MoE block's tuple gives its rows first (its router logits after)."""
    return out[0] if isinstance(out, tuple) else out


BLOCKS = {"transformers": TransformersBlock}
