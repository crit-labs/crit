"""What a checkpoint, its layout and the plugin's options make of the model before any weight is read: Shape.

The layer kinds and each layer's mixer, the decoder's tensor prefix, whether the checkpoint's MTP layer drafts, and the
KV pools the model will make: which layers share a pool (a sliding window's layers apart), each pool's heads, widths,
positions and page type (option kv; auto is FP8 where the checkpoint stores static k_scale and v_scale for every
attention layer, else fp8:row in quality mode speed and BF16 otherwise: precision()), the draft layer's pool (mtp_kv)
and the pools blocks declare beside their layers (an
indexer's keys, a latent attention's rows). ComposedModel is a Shape and makes those pools; the plugin's resolve()
is a Shape alone over the checkpoint's headers, so the KV an engine will take is known before it loads, and Core's
loader holds the load to it.

    shape = Shape(config, options, layout, blocks, checkpoint, context_tokens=None, drafter=False)
    shape.planned_pools()      # [{key, kind, layers, kv_heads, head_dim, value_dim, dtype, tokens, sliding}]
    shape.kv_facts(price)      # {"kv_bytes_per_token": ...}: price, the kv_cache plugin's position_bytes
"""
import json

from crit_plugins.kernels import kv_pages_refused, quality_mode
from crit_plugins.prompt_cache import SHARED
from crit_plugins.steps import CHUNK, CORE

from .blocks import library, seam_blocks
from .loop import loop_of
from .residual import DEFAULT

PAGE = 16             # KV page tokens where the kv_cache plugin states none (its `page`: the model's pools take it)

# The precision options whose auto follows the quality mode the engine states (crit_plugins.kernels.quality_mode):
# in speed the 8- or 4-bit one the mode's arithmetic starts from, otherwise the stored one. kv's auto is resolved
# with the checkpoint (its static scales: Shape), the others here.
SPEED_PRECISION = {"mtp_encode": ("nvfp4", "bf16"), "mtp_kv": ("fp8:row", "bf16")}
# The draft-only re-encodings mtp_encode's auto takes in speed, smallest first: the first one the projections slot's
# plugin says it makes (its fact projections:draft-<encoding>), else the matrices as stored.
DRAFT_ENCODINGS = ("nvfp4", "fp8")


def precision(options, facts=None):
    """options with the draft layer's precision options left on auto resolved by the quality mode (SPEED_PRECISION:
    (speed's, the others')): its matrices NVFP4 and its KV pages fp8:row in speed, as stored and BF16 otherwise. The
    drafter's precision changes no published token, since the target verifies every draft: in speed the smaller
    reads only cost acceptance where they cost any. facts: the selection's facts of a slot (Shape's), whose
    projections facts name the re-encodings its plugin makes; mtp_encode's auto in speed takes the smallest of them
    (DRAFT_ENCODINGS), and stays as stored where the plugin makes none (projections-dense). Without facts every
    re-encoding counts as made."""
    speed = quality_mode() == "speed"
    chosen = dict(SPEED_PRECISION)
    if speed and facts is not None:
        made = set(facts("projections"))
        chosen["mtp_encode"] = (next((e for e in DRAFT_ENCODINGS if f"projections:draft-{e}" in made), "bf16"), "bf16")
    found = {**options, **{name: pick[0] if speed else pick[1] for name, pick in chosen.items()
                           if options.get(name) == "auto"}}
    refused = kv_pages_refused(PAGE_BITS.get(found.get("mtp_kv"), 8), f"mtp_kv {found.get('mtp_kv')}")
    if refused:
        raise ValueError(f"model-template: {refused}")
    return found


PAGE_BITS = {"bf16": 16, "fp16": 16, "fp32": 32}   # the KV page kinds wider than 8 bits a stored key or value


def kv_pages(asked, scales):
    """The target's KV page kind for option kv: auto takes fp8 with the checkpoint's static k_scale / v_scale
    (scales), else fp8:row in quality mode speed and bf16 otherwise; a kind wider than 8 bits is refused in speed with
    exactness relaxed (crit_plugins.kernels.kv_pages_refused), nvfp4 outside speed and fp8 without the scales."""
    kind = ("fp8" if scales else "fp8:row" if quality_mode() == "speed" else "bf16") if asked == "auto" else asked
    refused = kv_pages_refused(PAGE_BITS.get(kind, 8), f"kv {kind}")
    if refused:
        raise ValueError(f"model-template: {refused}")
    if kind == "nvfp4" and quality_mode() != "speed":
        raise ValueError("model-template: nvfp4 KV pages are quality mode speed's (every attention read changes "
                         "more than fp8:row's): state quality speed, or choose kv bf16, int8 or fp8:row")
    if kind == "fp8" and not scales:
        raise ValueError("model-template: fp8 KV pages take the checkpoint's static k_scale and v_scale, which it "
                         "does not store: choose kv bf16, int8 or fp8:row")
    return kind


def _own_price(layers, kv_heads, head_dim, dtype="bf16", value_dim=None):
    """A position's bytes in a pool as the model counts them where the kv_cache plugin prices none: attention-state's
    own pricing of its page types (keys and values at the page type's width, a row-scaled type's FP32 scales beside
    them), the one table of them."""
    from ..rope.pages import position_bytes
    return position_bytes(layers, kv_heads, head_dim, dtype, value_dim)


class Shape:
    page = PAGE   # the KV page tokens: the kv_cache plugin's where it states one (ComposedModel), PAGE before
    loop = None   # loop.Loop: how a looped decoder's passes follow each other; None for a plain decoder

    def __init__(self, config, options, layout, blocks, checkpoint, *, residuals=None, context_tokens=None,
                 drafter=False, steps=None, facts=None):
        """config: the checkpoint's parsed config (crit_core.model.parse_model_config, read with its mechanisms:
        crit_models.config.architecture); options: the plugin's over
        compose's DEFAULTS; checkpoint: its headers (`name in checkpoint`, names()); drafter: whether the selection
        fills the drafter slot; steps: Core's step plan (LoadContext.steps; Core's defaults without a loader), whose
        lanes and waiting places the model sizes for, its options concurrency and pending their bounds; facts: the
        selection's facts of a slot (facts(slot): the loaded parts' at a load, the manifests' in a dry resolve), which a
        block that serves a layer only beside some slot's fact reads (serves: a mixer's `otherwise`)."""
        from crit_models.config import architecture
        config = architecture(config)   # the generic fields and the mechanisms' sections and rules (crit_models)
        self.slot_facts = facts or (lambda slot: ())
        self.options, self.layout = precision(options, facts), layout
        self.instead = {}   # {layer kind: why its mixer runs the layout's `otherwise` block} (_spec)
        options = self.options
        found, joins, drafts = library()   # the model techniques the core mounts, then the model plugin's own
        self.blocks, self.residuals = {**found, **(blocks or {})}, {**joins, **(residuals or {})}
        self.drafters = drafts
        self.config = config
        # The layers a token runs, in order: one a checkpoint layer, or for a looped decoder (the config's layer
        # passes) a looped layer once a pass. `sources[i]` is the checkpoint layer layer i runs: the layers of one
        # source share its weights and keep their own state (KV, convolution windows), each its own layer here.
        self.sources = config.layer_applications()
        kinds = config.layer_kinds()
        self.kinds = tuple(kinds[s] for s in self.sources)
        # The config's own names of its layer types, which a layout may key its mixers by (a name Core's kinds do
        # not know is "other" there).
        types = tuple(config.layer_types) if len(config.layer_types) == len(kinds) else kinds
        self.types = tuple(types[s] for s in self.sources)
        self.layers, self.hidden = len(self.kinds), config.hidden_size
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads or config.num_attention_heads
        self.head_dim = config.effective_head_dim()
        self.eps, self.vocabulary = config.rms_norm_eps or 1e-6, config.vocab_size
        if layout.get("head_rows"):   # a head stored with padded rows: the config key of the rows it predicts
            self.vocabulary = int(self.setting(layout["head_rows"]) or self.vocabulary)
        self.norm_offset = float(layout.get("norm_offset", 0.0))
        res = dict(layout.get("residual") or {"block": DEFAULT})
        if res.get("block") not in self.residuals:
            raise ValueError(f"model-template: no residual {res.get('block')!r} (residuals: "
                             f"{', '.join(sorted(self.residuals))})")
        self.context = int(context_tokens or options["context"])
        from crit_plugins.steps import Steps
        self.step_plan = steps if steps is not None else Steps()
        self.concurrency = self.step_plan.lanes(int(options["concurrency"]))
        self.pending_max = self.step_plan.pending(int(options["pending"]), self.concurrency)
        # The prefill chunk: the configuration's, or left to Core (steps.CORE), the most it may choose until the spans'
        # calibration settles it (ComposedModel._spans): the pools below are sized for it.
        self.chunk_chosen = int(options["prefill_chunk"]) == CORE
        self.chunk = self.step_plan.chunk(int(options["prefill_chunk"]))
        self.sequences = self.concurrency + 1   # every request decoding at once, and a score's
        self.kept = int(options["prompt_cache"])
        self.keep_marks(int(options["prompt_marks"]))
        self.ck = ck = checkpoint
        self.residual = self.residuals[res["block"]](self, res)
        # How a looped decoder's passes follow each other (loop.py: its seam and its later passes' mixers), or None
        self.loop = loop_of(self, layout, seam_blocks())
        draft = layout.get("draft") or {}
        self.draft_prefix = draft.get("prefix")
        kind = draft.get("block", "mtp")
        # stored under its prefix, in a companion folder, or the target's own weights (a technique's of_target)
        given = (self.draft_prefix is not None or bool(draft.get("companion"))
                 or getattr(self.drafters.get(kind), "of_target", False))
        wanted = bool(options["mtp"]) and drafter and given
        self.mtp = wanted and kind == "mtp" and self.residual.draft_stored(self.draft_prefix)
        # A drafter technique's draft block beside the model (DRAFTERS: its own layers and cache, no MTP pool), stored
        # in the checkpoint under the draft prefix or in a companion folder of its own (companion.py)
        self.draft_block = self.draft_companion = None
        self.taps = ()   # the layer applications whose entry rows a drafter technique reads (residual.py)
        # A published hidden-state drafter in the folder option draft_folder names drafts whatever the layout's draft
        # names, through the drafter technique of its format (companion.py: published)
        published = None
        if drafter and options["draft_folder"]:
            from .companion import published as published_in
            formats = layout.get("companions") or {}
            published = published_in(options["draft_folder"], target_layers=len(self.sources))
            if published is not None:
                published.names = (formats.get(published.drafter.format) or {}).get("names")
                if published.drafter.format not in self.drafters:
                    raise ValueError(f"model-template: the draft folder {options['draft_folder']} holds a "
                                     f"{published.drafter.format} drafter, whose arithmetic no mounted drafter "
                                     f"technique gives ({', '.join(sorted(self.drafters)) or 'none'})")
                wanted, self.mtp = False, False
                self.draft_companion = published
                self.draft_block = self.drafters[published.drafter.format](
                    self, None, {"block": published.drafter.format, "companion": published.drafter.format})
        if wanted and kind != "mtp":
            if kind not in self.drafters:
                raise ValueError(f"model-template: the layout drafts from {kind!r}, which no mounted drafter "
                                 f"technique gives ({', '.join(sorted(self.drafters)) or 'none'})")
            if draft.get("companion"):
                from .companion import find
                self.draft_companion = find(draft, getattr(checkpoint, "folder", None), options["draft_folder"],
                                            self.drafters[kind], self)
                if self.draft_companion is not None:
                    self.draft_block = self.drafters[kind](self, self.draft_prefix, draft)
            elif self.drafters[kind].stored(checkpoint, self.draft_prefix):
                self.draft_block = self.drafters[kind](self, self.draft_prefix, draft)
        self.width = int(options["width"]) if self.mtp or self.draft_block is not None else 0
        # The decoder's tensor prefix ("model.language_model.", "model."): where layer 0's anchor tensor is, outside
        # the draft layer, as the checkpoint's view finds it (crit_models.checkpoint; the names are the rules' already)
        from crit_models.checkpoint import CheckpointView
        self.view = CheckpointView(config, ck.names(), draft_prefixes=(self.draft_prefix,))
        try:
            self.prefix = self.view.decoder_prefix(self.residual.anchor())
        except ValueError:
            raise ValueError("model-template: no decoder layer 0 in the checkpoint") from None
        # The attention layers whose keys and values the model's KV pools hold (a mixer may keep its own: keeps_kv),
        # and the pages' type.
        self.full = [i for i, k in enumerate(self.kinds) if k != "linear_attention"
                     and getattr(self._block(self._layer_spec(i)["block"]), "keeps_kv", True)]
        scales = bool(self.full) and all(f"{self.layer_prefix(i)}self_attn.k_scale" in ck for i in self.full)
        self.kv_dtype = kv_pages(options["kv"], scales)
        self.kv_scales = self.kv_dtype == "fp8"
        self.kv_tokens = self.context + int(options["kv_margin"])
        # Each window's layers share a pool, so they share a head shape (a family whose layer kinds differ in shape
        # differs in window too: its full layers a pool, its sliding ones another).
        self.windows = {}
        for i in self.full:
            self.windows.setdefault(self._window(i), []).append(i)
        self.declared = self._declared()
        self.shapes = {}
        for window, layers in self.windows.items():
            found = {self.kv_shape(i, self._layer_spec(i)) for i in layers}
            if len(found) > 1:
                raise ValueError(f"model-template: the attention layers of window {window} have key/value heads x "
                                 f"widths {sorted(found)}: layers that share a KV pool share a head shape")
            self.shapes[window] = found.pop()
        if self.chunk_chosen:   # a ring holds a chunk beside its window for every sequence
            self.chunk = self.step_plan.chunk(held=self.sequences * sum(
                _own_price(len(layers), *self.shapes[window], self.kv_dtype)
                for window, layers in self.windows.items() if window) + self.sequences * sum(
                _own_price(len(d["layers"]), d["heads"], d["dim"], d.get("dtype", "bf16"), 0)
                for d in self.declared if d.get("sliding")))
        while self.chunk_chosen and self.chunk > max(self.context, CHUNK):
            self.chunk //= 2   # no prompt is longer than the context

    def keep_marks(self, marks):
        """The places of a prompt whose recurrent states the prompt cache keeps (prompt_marks), and with them the state
        pools' sequences: the requests', or where that is more a kept prompt's (its end, its marks with one it took over,
        its shared marks) and a new request's."""
        self.prompt_marks = marks
        self.state_sequences = max(self.sequences, marks + SHARED + 3) if self.kept and marks > 2 else self.sequences

    # -- the KV pools ----------------------------------------------------------------------------------------------------
    def planned_pools(self):
        """The KV pools the model makes, in the order it makes them: each window's layers ("kv", or ("kv", window) for
        a sliding window, a ring of pages a sequence), the draft layer's ("mtp", at option mtp_kv) and the pools of
        keys blocks declare (BF16, value_dim 0; `sliding`: a ring of its window; `stride`: one row every so many
        positions). The recurrence's state pools
        are not KV: none is listed."""
        found = []
        held = lambda window: (self.sequences * (window + self.chunk + 2 * self.page) if window  # noqa: E731 - a ring
                               else self.kv_tokens)
        for window, layers in self.windows.items():
            heads, dim = self.shapes[window]
            found.append({"key": ("kv", window) if window else "kv", "kind": "kv", "layers": list(layers),
                          "kv_heads": heads, "head_dim": dim, "value_dim": None, "dtype": self.kv_dtype,
                          "tokens": held(window), "sliding": window, "stride": 1})
        if self.mtp:
            # the draft layer's attention as its spec states it (a latent attention's one head of kv_lora_rank)
            heads, dim = self.kv_shape(self.layers, self._spec("full_attention"))
            found.append({"key": "mtp", "kind": "mtp", "layers": [self.layers], "kv_heads": heads,
                          "head_dim": dim, "value_dim": None, "dtype": self.options["mtp_kv"],
                          "tokens": self.kv_tokens, "sliding": 0, "stride": 1})
        for d in self.declared:
            if d["kind"] == "keys":
                found.append({"key": d["key"], "kind": "keys", "layers": list(d["layers"]), "kv_heads": d["heads"],
                              "head_dim": d["dim"], "value_dim": 0, "dtype": d.get("dtype", "bf16"),
                              "tokens": held(d.get("sliding", 0)), "sliding": d.get("sliding", 0),
                              "stride": d.get("stride", 1)})
        return found

    @staticmethod
    def _price(pool, price):
        return int((price or _own_price)(len(pool["layers"]), pool["kv_heads"], pool["head_dim"], pool["dtype"],
                                         pool["value_dim"])) // pool["stride"]

    def kv_device_bytes(self, price=None):
        """The device bytes the KV pools take, whole pages (the placement plan's "kv"): price, the kv_cache plugin's
        position_bytes, else the model's own count of a position."""
        return sum(self._price(pool, price) * -(-pool["tokens"] // self.page) * self.page
                   for pool in self.planned_pools())

    def kv_facts(self, price):
        """The KV facts the engine's kv_cache plugin will state of the pools made (its facts()), priced by its own
        position_bytes: kv_bytes_per_token over every pool but a sliding window's (a ring a sequence, whatever its
        length), and kv_elements_per_token, the same pools' elements a token; and kv_ring_bytes, the device bytes of
        the sliding windows' rings (whole pages, as kv_device_bytes and the placement plan count them), which do not
        grow with the context (a price: crit Eval adds it to the fixed state it sizes a context by)."""
        pools = self.planned_pools()
        grown = [pool for pool in pools if not pool["sliding"]]
        rings = sum(self._price(pool, price) * -(-pool["tokens"] // self.page) * self.page
                    for pool in pools if pool["sliding"])
        return {"kv_bytes_per_token": sum(self._price(pool, price) for pool in grown), "kv_ring_bytes": rings,
                # the same pools' elements a token (keys and values, a pool of keys only its keys): a price
                # (crit_plugins.assemble.PRICES) crit Eval multiplies by its protocol's KV precision
                "kv_elements_per_token": sum(len(pool["layers"]) * pool["kv_heads"]
                                             * (pool["head_dim"] + (pool["head_dim"] if pool["value_dim"] is None
                                                                    else pool["value_dim"])) // pool["stride"]
                                             for pool in grown)}

    def layer_prefix(self, layer):
        """The tensor prefix of the checkpoint layer that layer `layer` runs (its source)."""
        return f"{self.prefix}layers.{self.sources[layer]}."

    # -- draft trees -----------------------------------------------------------------------------------------------------
    def state_kinds(self):
        """The states the model keeps across steps (crit_core.model.config STATE_KINDS): kv where a layer keeps keys
        and values, recurrent where a layer is linear attention, window where a block keeps a convolution's window."""
        kinds = ["kv"] if self.full else []
        if "linear_attention" in self.kinds:
            kinds.append("recurrent")
        if any(d["kind"] == "window" for d in self.declared):
            kinds.append("window")
        return kinds

    def check_trees(self, drafter, attention, attention_facts, head=None, token_window=None, mixers=None):
        """Refuse draft trees (the drafter plugin `drafter`) where the model cannot verify them: ValueError naming every
        reason, the one text at load (ComposedModel._check_trees, over the blocks made) and before it (the plugin's
        resolve(), from the layout and the config alone: the reasons the blocks' classes and the layer kinds give).
        head: why the draft head drafts one chain (known at load). Recurrent states and convolution windows, which
        follow one chain a row, are the drafter's declared supports (draft-trees' manifest), which Core holds the
        model's state kinds to (state_kinds) before this runs; token_window:
        whether a block reads each token's window of ids (known at load); mixers: [(mixer class, sliding window)] a
        layer (default: each layer's block class and window from the layout)."""
        if mixers is None:
            mixers = [(self._block(self._layer_spec(i)["block"]), self._window(i)) for i in range(self.layers)]
        # A linear-attention layer's mixer is the drafter's declared supports' to refuse (its layer kind)
        mixers = [mixer for mixer, kind in zip(mixers, self.kinds) if kind != "linear_attention"]
        found = [head] if head else []
        if "attention:tree" not in attention_facts:
            found.append(f"the attention plugin {attention} provides no attention:tree")
        if token_window:
            found.append("its blocks read each token's window of ids, which follows one chain a row")
        chain = sorted({cls.__name__ for cls, window in mixers if not cls.__dict__.get("trees", False) or window})
        if chain:
            found.append(f"its layers' mixers ({', '.join(chain)}) read no ancestor masks (attention without a "
                         "sliding window does)")
        if found:
            raise ValueError(f"model-template verifies draft trees ({drafter}) over attention layers alone: "
                             f"{'; '.join(found)}")

    # -- the layout ------------------------------------------------------------------------------------------------------
    def _spec(self, kind, name=None, over=None):
        """The layout's mixer of a layer kind (Core's: full_attention, sliding_attention, linear_attention), looked up
        first by the config's own name of the layer type where it has another; `over`: fields that stand over its own
        (a looped layer's later passes: loop.py)."""
        mixers = self.layout.get("mixers") or {}
        spec = mixers.get(name) if name else None
        spec = mixers.get(kind) if spec is None else spec
        if spec is None:
            raise ValueError(f"model-template: the layout has no block for {name or kind} layers (its mixers: "
                             f"{', '.join(sorted(mixers)) or 'none'})")
        spec = {**spec, **(over or {}), "kind": kind}
        # A block that serves a layer only where the checkpoint or a slot's fact calls for it (its class's
        # serves(shape, spec): None, or why not) gives way to the layout's `otherwise` block there.
        otherwise = spec.pop("otherwise", None)
        serves = getattr(self.blocks.get(spec.get("block")), "serves", None)
        if otherwise and callable(serves):
            why = serves(self, spec)
            if why:
                self.instead[name or kind] = f"{otherwise}, not {spec['block']}: {why}"
                spec["block"] = otherwise
        return spec

    def _layer_spec(self, layer):
        kind, name = self.kinds[layer], self.types[layer]
        return self._spec(kind, name, self.loop.fields(layer, kind, name) if self.loop is not None else None)

    def setting(self, key):
        """The config's value of `key`, else what the family's reference assumes where config.json is silent (the
        layout's `defaults`)."""
        found = self.config.get(key)
        return (self.layout.get("defaults") or {}).get(key) if found is None else found

    def _before_layers(self, spec):
        """The layers (numbered from 1, as configs list them) a `before` block runs ahead of."""
        layers = spec["layers"]
        return set(self.config.get(layers) or ()) if isinstance(layers, str) else set(layers)

    def _before(self, layer):
        return [spec for spec in self.layout.get("before") or []
                if self.sources[layer] + 1 in self._before_layers(spec)]

    def _declared(self):
        """The pools the layout's blocks keep beside their layers' (a block class's pools(model, spec, layers)): one
        declaration a key, for the layers that run the block; the draft layer's mixer declares its own."""
        groups = {}
        for i in range(self.layers):
            spec = self._layer_spec(i)
            groups.setdefault(json.dumps(spec, sort_keys=True), (spec, []))[1].append(i)
        groups = list(groups.values())
        for spec in self.layout.get("before") or []:
            layers = [i for i in range(self.layers) if spec in self._before(i)]
            if layers:
                groups.append((spec, layers))
        if self.mtp:
            groups.append(({**self._spec("full_attention"), "window": 0, "pool": "mtp"}, [self.layers]))
        found = {}
        for spec, layers in groups:
            declare = getattr(self._block(spec["block"]), "pools", None)
            for d in (declare(self, spec, layers) if declare is not None else []):
                if d["key"] in found or d["key"] in ("kv", "states", "mtp") or d["kind"] not in ("keys", "window"):
                    raise ValueError(f"model-template: block {spec['block']} declares the pool {d['key']!r} "
                                     f"({d['kind']}), which is taken or of no kind (keys, window)")
                found[d["key"]] = d
        return list(found.values())

    def kv_shape(self, layer, spec):
        """(key/value heads, head width) of a layer's attention: what the config states for the layer itself (its
        per_layer_config entry, by the layer's number or its type), else the config keys the mixer's spec names
        (`kv_heads`, `head_dim`), else the model's."""
        per = self.config.get("per_layer_config") or {}
        source = self.sources[layer] if layer < len(self.sources) else layer
        own = per.get(str(source)) or per.get(self.types[layer] if layer < len(self.types) else None) or {}
        kv_heads = own.get("num_key_value_heads") or (self.setting(spec["kv_heads"]) if spec.get("kv_heads") else None)
        head_dim = own.get("head_dim") or (self.setting(spec["head_dim"]) if spec.get("head_dim") else None)
        return int(kv_heads or self.kv_heads), int(head_dim or self.head_dim)

    def _block(self, name):
        found = self.blocks.get(name)
        if found is None:
            raise ValueError(f"model-template: no block {name!r} (blocks: {', '.join(sorted(self.blocks))}); an engine "
                             "passes its own to compose()")
        return found

    def _window(self, layer):
        return self.window_of(self._layer_spec(layer))

    def window_of(self, spec):
        """The positions a mixer entry's layer attends (0: every one): its `window`, a number or the config key that
        holds it, else a sliding layer's sliding_window."""
        window = spec.get("window")
        if isinstance(window, str):   # the config key that holds it
            key, window = window, self.setting(window)
            if window is None:
                raise ValueError(f"model-template: the layout's window is the config's {key}, which neither the config "
                                 "nor the layout's defaults hold")
        if window is None and spec.get("kind") == "sliding_attention":
            window = self.config.sliding_window
        return int(window or 0)
