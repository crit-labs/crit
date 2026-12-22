"""Routed SwiGLU experts over expert bundles in the experts slot. The host form is expert-streamed-prefill's FP64 block
(as experts-reference's), on the expert_source slot's weights. The device form keeps each expert as one bundle in its
stored format (code/bundles.py: bf16, fp8:channel, fp8:block, nvfp4, int4, mxfp4, int4_zp:<group> from AWQ and
GPTQ experts) and runs a layer's routes over its
own loaded bundles (forward) or over a residency cache's slot store and slot table (forward_bundles): through crit's
kernel grouped-experts (BF16 tensor cores, every format, the routes grouped by expert on the device; built on this GPU,
tuned or default knobs), or, where it does not build, through the same arithmetic in torch (code/fallback.py). Either
way a route's bits do not depend on the rows beside it, on chunking or on decode against prompt, and a call at a fixed
token count captures in a CUDA graph (after one eager call at that count); every workspace a capture used is kept for
the plugin's life. In a captured prompt chunk (prompts:experts) the padding's routes, ids -1 as the model masks them,
read no expert and add nothing. With activations nvfp4 each NVFP4 layer runs as its stored matrices declare: W4A4
where they carry input_scale, W4A16 where they do not (the facts name each layer's)."""
import inspect
import json
import threading
from pathlib import Path

from crit_plugins.primitives import gated

from .grouped import bundles, fallback
from .prefill import reference

HERE = Path(__file__).resolve().parent
KERNEL = "grouped-experts"
ANY_EXPERT = (1 << 30) - 1   # the id bound of a combine without a slot table
PROMPT_KEEP = 2              # workspaces of prompt-sized calls kept, besides decode shapes and those a capture used
DECLARED = ("nvfp4", "int4")  # the formats crit's integer block order computes (W4A4, W4A8)
# The arithmetics on the formats' own tensor cores: (formats, what they need of the GPU)
ROW_SCALED = ("fp4-row", "fp4-row2")   # nvfp4 on the FP4 tensor cores at each route's own scale: 1 or 2 terms
TENSOR_CORES = {"fp4": (("nvfp4",), "block-scaled FP4 tensor cores (the sm_120 family)"),
                "fp4-row": (("nvfp4",), "block-scaled FP4 tensor cores (the sm_120 family)"),
                "fp4-row2": (("nvfp4",), "block-scaled FP4 tensor cores (the sm_120 family)"),
                "fp8": (("fp8:channel", "fp8:block"), "E4M3 tensor cores (8.9 on)")}
WRITES_QUEUED = 3            # stores keep() has copied to the host and not yet written, at most
MAX_ITEMS = 65535            # route items in one kernel call (the kernel's MAX_ITEMS)
PLAN_BYTES = 40              # a route's plan temporaries above 1,024 routes (sort keys and order, counts)
KNOWN = tuple(f for f in bundles.FORMATS if f != "int4_zp") + ("int4_zp:<group>",)


# The code a kept store's bytes come from, hashed into its name (_store_code): the bundles' layout and packing
# (code/bundles.py) and the methods that load, pack, stack and write a layer's bundles. The rest of the plugin (its
# kernels, its forward calls) does not change a store's bytes, so a change there reopens the stores as they are.
STORE_FORMAT = 2
STORE_METHODS = ("pack", "_refuse", "_declare", "load", "load_layer", "_own", "keep", "_restored")
_STORE_CODE = []


def _store_code():
    """The code a kept store is made by (STORE_FORMAT, code/bundles.py, the STORE_METHODS of GroupedExperts as
    written in plugin.py), read once a process."""
    if not _STORE_CODE:
        import ast
        text = (HERE / "plugin.py").read_text(encoding="utf-8")
        cls = next(node for node in ast.parse(text).body
                   if isinstance(node, ast.ClassDef) and node.name == "GroupedExperts")
        methods = {node.name: ast.get_source_segment(text, node) for node in cls.body
                   if isinstance(node, ast.FunctionDef) and node.name in STORE_METHODS}
        _STORE_CODE.append(json.dumps({"format": STORE_FORMAT, "methods": methods,
                                       "bundles": (HERE / "code" / "bundles.py").read_text(encoding="utf-8")},
                                      sort_keys=True).encode("utf-8"))
    return _STORE_CODE[0]


def check_routes(x, ids, weights):
    if len(ids) != len(x) or len(weights) != len(x):
        raise ValueError("one ids row and one weights row per token")
    top = len(ids[0]) if ids else 0
    if any(len(row) != top for row in ids) or any(len(row) != top for row in weights):
        raise ValueError("every token has the same number of routes and one weight per route")
    return top


def _rows(tensor, part):
    """A part's rows of a [tokens]... tensor, or None."""
    return None if tensor is None else tensor[part]


def capturing():
    """Whether the current CUDA stream is capturing a graph."""
    import torch
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class GroupedExperts:
    packs_on_host = True   # load() packs host tensors on the host; _own sends a layer's store to the device whole
    packs_later = True     # load_layer(later=True) packs on a thread of its own until settle()
    _writes = None         # keep()'s writes (disk_cache.Writes), from the first store kept
    _packing = None        # load_layer(later=True)'s packing thread: {"layer", "thread", "failure"} until settle()

    def __init__(self, context, options, parts):
        self.source = parts.get("expert_source")
        from crit_plugins.kernels import quality_mode
        speed = quality_mode() == "speed"
        # auto: by the quality mode the engine states, the stored activations (W4A4 where the matrices carry their
        # input scales) and each format's own tensor cores in speed (own_cores: the arithmetic a layer takes where
        # its format, activations and shape allow, else tensor's BF16 tensor cores), 16-bit ones and tensor otherwise.
        self.activations = options["activations"] if options["activations"] != "auto" else (
            "nvfp4" if speed else "bf16")
        self.arithmetic, self.own_cores, self.chosen = options["arithmetic"], frozenset(), {}
        self.prompt_chosen = {}   # layer -> the arithmetic its prompt rows ran where it may differ (prompt_arithmetic)
        # prompt rows' arithmetic where it differs (the calls a model marks prompt: decode rows keep `arithmetic`);
        # auto in speed lets an NVFP4 layer without input scales take fp4-row for prompt rows where the engine asks
        # its prompt rows no more than row-exact (their bits then their own, not the decoded route's)
        self.prompt_arithmetic = options.get("prompt_arithmetic", "auto")
        if self.prompt_arithmetic == self.arithmetic and self.arithmetic != "auto":
            self.prompt_arithmetic = "same"
        self.speed = speed
        # FP4 prompt calls' items: fp4-prompt's 32 routes, fp4-tile's 64 (the block tile), fp4-wide's 128, or auto: the
        # fastest in the engine's sweep report on this device, by the routes an expert where there is none (_prompt_items)
        self.prompt_items = options.get("prompt_items", "auto")
        if self.prompt_items not in PROMPT_ITEMS:
            raise ValueError(f"grouped-experts: prompt_items is one of {', '.join(PROMPT_ITEMS)}, not "
                             f"{self.prompt_items!r}")
        # prompt calls' route rows until the combine: auto, in 16 bits where _half allows it; fp32
        self.prompt_routes, self.half_routes = options.get("prompt_routes", "auto"), False
        self.items_chosen = {}   # (hidden, inter, tokens) -> the structure an FP4 prompt call's items run, and why
        self.activation, self.caps = "silu", None   # the blocks' gate (activate)
        self.workspace_bytes = int(options["workspace_mib"]) << 20
        # fused calls (crit_plugins.fused's experts' epilogues): auto, a decode or prompt call's combine finishes its
        # rows with the gated add after them where the model asks (fuses()); off, the model launches it apart
        self.fusion = options.get("fusion", "auto") == "auto"
        self.device = getattr(context, "device", None)
        # The folder kept stores go in (restore, keep): the host's cache for files a plugin builds again
        self.cache = getattr(context, "cache", None)
        self.kept = {}           # layer -> how its store came: "restored" from the cache, "kept" into it, or why not
        # restore()'s and _own()'s host buffers, locked with the driver, two at most: [size, tensor, the event of its
        # last copy to the device, an Event set while keep() has no write of it pending]
        self._staging = []
        # restore_ahead()'s reads: layer -> {"path", "done", "found": {"meta", "store", "event"} or None}
        self._ahead, self._ahead_ready, self._ahead_thread = {}, None, None
        self.layers = {}         # layer -> {"format", "bytes", "bundles": {expert: uint8}, "store", "captured"}
        self.workspaces = {}
        self.prompt_shapes = []  # evictable prompt-sized workspace keys, oldest first
        self.captured = set()    # workspace keys a CUDA graph capture used: kept for the plugin's life
        self.declared = {}       # nvfp4 layer -> True (its stored matrices carry input scales: W4A4) or False (W4A16)
        self.paths = {}          # (layer, store) -> W4A4 or not, read from the store's bundles at its first eager call
        self.kernel = None
        if options["kernel"] and self._cuda():
            from crit_plugins.kernels import load_kernel
            self.kernel = load_kernel(KERNEL, folder=HERE)
            self.half_routes = "half" in inspect.signature(self.kernel.Workspace.__init__).parameters
        if "auto" in (self.arithmetic, self.prompt_arithmetic) and speed and self.kernel is not None:
            # fp4-row and fp4-row2 run on the FP4 MMAs
            self.own_cores = frozenset(a for a in TENSOR_CORES if getattr(
                self.kernel, a.split("-")[0] + "_available", lambda device: False)(self.device))
        for name, asked in (("arithmetic", self.arithmetic), ("prompt_arithmetic", self.prompt_arithmetic)):
            if asked not in TENSOR_CORES:
                continue
            probe = getattr(self.kernel, asked.split("-")[0] + "_available", None) if self.kernel is not None else None
            if probe is None or not probe(self.device):
                raise ValueError(f"grouped-experts: {name} {asked} runs only on crit's kernel {KERNEL} on a GPU with "
                                 f"{TENSOR_CORES[asked][1]}, which is not here")
        if self.prompt_arithmetic in ("declared",):
            raise ValueError("grouped-experts: prompt_arithmetic declared would give prompt rows the CPU tier's bits "
                             "and decode rows others: set arithmetic declared")
        if self.arithmetic == "declared" and self.kernel is None:
            raise ValueError(f"grouped-experts: arithmetic declared runs only on crit's kernel {KERNEL}, which is "
                             f"not here ({self._no_kernel(options)}); it exists to give the CPU expert tier's bits, which "
                             "the torch arithmetic does not")

    def _cuda(self):
        try:
            import torch
        except ImportError:
            return False
        device = self.device
        return torch.cuda.is_available() and (device is None or str(device).startswith("cuda"))

    def _no_kernel(self, options):
        if not options["kernel"]:
            return "option kernel is false"
        if not self._cuda():
            return "no CUDA device"
        from crit_plugins.kernels import loaded
        return loaded().get(KERNEL, {}).get("reason") or "it did not load"

    def activate(self, name, caps=None):
        """The gate of the blocks' product, act(gate) * up: silu (SwiGLU, the default), gelu_tanh, softcapped_silu or
        clamped_silu with caps (gate, up), or relu2, an ungated block (experts:activations), for every layer; before the
        first forward. The declared arithmetic computes those the table's declared tier does (crit_plugins.primitives)."""
        from crit_plugins.primitives import check_activation
        check_activation(name, caps, "grouped-experts" + (" arithmetic declared" if self.arithmetic == "declared"
                                                          else ""),
                         tier="declared" if self.arithmetic == "declared" else None)
        self.activation, self.caps = name, None if caps is None else (float(caps[0]), float(caps[1]))

    # -- host form ------------------------------------------------------------------------------------------------------
    def run(self, layer, x, ids, weights):
        check_routes(x, ids, weights)
        used = [e for row in ids for e in row if e >= 0]
        if not used:
            return [[0.0] * len(row) for row in x]
        cache = {}

        def matrices(expert):
            if expert not in cache:
                cache[expert] = self.source.matrices(layer, expert)
            return cache[expert]

        return reference.moe_block(x, ids, weights, lambda e: matrices(e)[0], lambda e: matrices(e)[1],
                                   len(matrices(used[0])[0]) // (2 if gated(self.activation) else 1),
                                   activation=self.activation, caps=self.caps)

    # -- bundles --------------------------------------------------------------------------------------------------------
    def layout(self, format, hidden, inter):
        """The experts:bundles layout of one expert (code/bundles.py's layout, the one definition): {bundle_bytes,
        format, hidden, inter, components: {name: (offset, dtype, shape)}}."""
        return bundles.layout(format, hidden, inter, gated(self.activation))

    def pack(self, gate_up, down, format, layer=None):
        """One expert's bundle (uint8 [bundle_bytes] on the tensors' device) for a store this plugin will read: refused
        as load() refuses it. With `layer`, the bundle declares that layer's activations as a load does (W4A4 where the
        stored matrices carry input_scale), and a store forward_bundles reads for the layer must match it."""
        w4a4 = self._refuse(bundles.bundle_format(gate_up, down, format), gate_up, down)
        if layer is not None and w4a4 is not None:
            self._declare(layer, w4a4)
        return bundles.pack(gate_up, down, format, gated=gated(self.activation))

    def _refuse(self, format, gate_up, down):
        """Refuses what this plugin does not compute; for an nvfp4 expert under activations nvfp4, whether it runs W4A4
        (both matrices carry input_scale, as the checkpoint declares them) or W4A16 (neither does), else None."""
        if not bundles.known(format):
            raise ValueError(f"grouped-experts computes {', '.join(KNOWN)}, not {format!r}")
        if self.arithmetic == "declared" and format not in DECLARED:
            raise ValueError(f"grouped-experts: arithmetic declared computes {' and '.join(DECLARED)} experts, not "
                             f"{format}")
        if self.arithmetic == "fp8" and format not in TENSOR_CORES["fp8"][0]:
            raise ValueError(f"grouped-experts: arithmetic fp8 runs FP8 experts W8A8 ({', '.join(TENSOR_CORES['fp8'][0])}), "
                             f"not {format}")
        if self.arithmetic == "fp4" and (format != "nvfp4" or self.activations != "nvfp4"):
            raise ValueError("grouped-experts: arithmetic fp4 runs NVFP4 experts W4A4: nvfp4 bundles with activations "
                             f"nvfp4, not {format} with activations {self.activations}")
        if self.arithmetic == "declared" and format == "nvfp4" and self.activations != "nvfp4":
            raise ValueError("grouped-experts: arithmetic declared runs NVFP4 experts W4A4: set activations nvfp4")
        if self.activations != "nvfp4" or format != "nvfp4":
            return None
        carried = [bundles.input_scale(stored) is not None for stored in (gate_up, down)]
        if carried[0] != carried[1]:
            raise ValueError("grouped-experts: an nvfp4 expert's gate/up and down matrices both carry input_scale (W4A4) "
                             "or neither does (W4A16), not one of them")
        if self.arithmetic == "fp4" and not carried[0]:
            raise ValueError("grouped-experts: arithmetic fp4 runs NVFP4 experts W4A4, which needs each matrix's "
                             "input_scale")
        if self.arithmetic == "declared" and not carried[0]:
            raise ValueError("grouped-experts: arithmetic declared runs NVFP4 experts W4A4, which needs each matrix's "
                             "input_scale")
        return carried[0]

    def _declare(self, layer, w4a4):
        """A layer's activations, as its experts' stored matrices declare them: every expert of a layer alike."""
        known = self.declared.setdefault(layer, w4a4)
        if known != w4a4:
            raise ValueError(f"grouped-experts: layer {layer} mixes nvfp4 experts with input_scale (W4A4) and without "
                             "(W4A16): one kernel call runs a layer one way")

    def load(self, layer, expert, gate_up, down, format="bf16"):
        """An expert's gate/up and down matrices (bfloat16 tensors, or the stored tensors by role) as one bundle on the
        engine's device. A load after the layer's first forward writes the bundle into the layer's store in place.
        awq and gptq matrices (format awq or gptq, the checkpoint's tensors; gate/up one matrix or a (gate, up) pair)
        load as int4_zp:<group> bundles, the layer's format from then on."""
        self.settle()
        stored = format
        format = bundles.bundle_format(gate_up, down, format)
        w4a4 = self._refuse(format, gate_up, down)
        if w4a4 is not None:
            self._declare(layer, w4a4)
        first = gate_up[0] if isinstance(gate_up, (tuple, list)) else gate_up
        weight = first.get("weight", first.get("qweight")) if isinstance(first, dict) else first
        device = self.device if self.device is not None else weight.device
        # Host tensors for a device's store (packs_on_host) are packed on the host: _own then sends the layer's store
        # to the device whole, where each expert's dozen tensors crossed the link one at a time.
        on_host = getattr(weight, "device", None) is not None and weight.device.type == "cpu" and \
            str(device).startswith("cuda")
        bundle = bundles.pack(gate_up, down, stored, "cpu" if on_host else device, gated=gated(self.activation))
        if layer not in self.layers:
            # A new layer's first load: the layers loaded before it become their stores now, while the device still
            # has the room for one layer's copy (built at its first forward, the copy would meet the engine's KV).
            for other, found in self.layers.items():
                if found["store"] is None and found["bundles"]:
                    self._own(other)
        entry = self.layers.setdefault(layer, {"format": format, "bytes": bundle.numel(), "bundles": {}, "store": None,
                                               "captured": False})
        if entry["format"] != format or entry["bytes"] != bundle.numel():
            raise ValueError(f"layer {layer} holds {entry['format']} experts of {entry['bytes']} bytes, not {format} "
                             f"of {bundle.numel()}")
        expert = int(expert)
        store = entry["store"]
        if store is not None and expert < store.shape[0]:
            store[expert].copy_(bundle)   # in place: the store, and any graph that captured it, keep their memory
            return
        if entry["captured"]:
            raise ValueError(f"layer {layer}'s store is in a captured CUDA graph: load its experts before the capture")
        entry["bundles"][expert] = bundle
        entry["store"] = None

    def load_layer(self, layer, experts, format="bf16", later=False):
        """Every expert of `layer` at once, expert e's (gate_up, down) as load() takes them in experts[e]. A layer not
        loaded yet whose experts are host tensors for a device's store is packed straight into the locked buffer _own
        sends to the device whole, each expert's bytes written once: a bundle of each, stacked after, copied each
        byte three times (a MoE model's 432 MB layers took 0.3 s each, 12 s of its first start). Otherwise load() of
        each expert. later: that packing and its copy to the device run on a thread of the plugin's while the caller
        goes on (the model's next layer's other matrices), so the experts' tensors stay as given until settle(), which
        the plugin's next load, restore, forward or close calls first (keep() writes the store once it is packed)."""
        import torch
        self.settle()
        gate_up, down = experts[0]
        first = gate_up[0] if isinstance(gate_up, (tuple, list)) else gate_up
        weight = first.get("weight", first.get("qweight")) if isinstance(first, dict) else first
        staged = None
        if layer not in self.layers and format not in bundles.STORED_INT4 and self.device is not None and \
                str(self.device).startswith("cuda") and getattr(weight, "device", None) is not None and \
                weight.device.type == "cpu":
            found = bundles.bundle_layout(gate_up, down, format, gated(self.activation))
            for other, loaded in self.layers.items():   # as load() does at a new layer's first expert
                if loaded["store"] is None and loaded["bundles"]:
                    self._own(other)
            staged = self._stage(len(experts) * found["bundle_bytes"])
        if staged is None:
            for e, (gate_up, down) in enumerate(experts):
                self.load(layer, e, gate_up, down, format)
            return
        host = staged[1].view(len(experts), found["bundle_bytes"])
        for gate_up, down in experts:
            w4a4 = self._refuse(format, gate_up, down)
            if w4a4 is not None:
                self._declare(layer, w4a4)
        store = torch.empty_like(host, device=self.device)
        stream, activation = torch.cuda.current_stream(store.device), gated(self.activation)

        def pack():
            for e, (gate_up, down) in enumerate(experts):
                bundles.pack(gate_up, down, format, gated=activation, out=host[e])
            with torch.cuda.stream(stream):   # the caller's stream: its later work there sees the store
                store.copy_(host, non_blocking=True)
                staged[2].record(stream)
        self.layers[layer] = {"format": format, "bytes": found["bundle_bytes"], "store": store, "captured": False,
                              "bundles": {e: store[e] for e in range(store.shape[0])},
                              "host": (host, staged[3])}   # keep()'s bytes, as _own leaves them
        if not later:
            pack()
            return
        packing = self._packing = {"layer": layer, "failure": None}

        def run():
            try:
                pack()
            except BaseException as failure:  # noqa: BLE001 - raised by settle()
                packing["failure"] = failure
        packing["thread"] = threading.Thread(target=run, name="grouped-experts-pack", daemon=True)
        packing["thread"].start()

    def settle(self):
        """Waits for load_layer(later=True)'s packing; raises where it failed (the layer's store is then dropped)."""
        packing, self._packing = self._packing, None
        if packing is None:
            return
        packing["thread"].join()
        if packing["failure"] is not None:
            self.layers.pop(packing["layer"], None)
            raise RuntimeError(f"grouped-experts: layer {packing['layer']}'s experts were not packed: "
                               f"{packing['failure']}") from packing["failure"]

    def _own(self, layer, device=None):
        """The layer's loaded bundles as a store [experts][bytes], expert e in slot e, on `device` (the activations'):
        built once after its loads (and moved once, when the experts were loaded where the engine names no device);
        the loaded bundles then live on as its rows."""
        import torch
        self.settle()
        entry = self.layers.get(layer)
        if entry is None:
            raise KeyError(f"no experts of layer {layer} are loaded")
        store = entry["store"]
        if store is None or (device is not None and store.device != torch.device(device)):
            if store is None:
                found = entry["bundles"]
                count = max(found) + 1
                missing = sorted(set(range(count)) - set(found))
                if missing:
                    raise KeyError(f"layer {layer} lacks experts {missing[:8]}")
                rows = [found[e] for e in range(count)]
                target = device if device is not None else self.device
                staged = self._stage(count * rows[0].numel()) if (
                    rows[0].device.type == "cpu" and target is not None and str(target).startswith("cuda")) else None
                if staged is not None:   # packed on the host: stacked into locked memory, sent to the device whole
                    host = staged[1].view(count, rows[0].numel())
                    torch.stack(rows, out=host)
                    store = torch.empty_like(host, device=target)
                    store.copy_(host, non_blocking=True)
                    staged[2].record()
                    entry["host"] = host, staged[3]   # keep()'s bytes: the buffer is used again once they are written
                else:
                    store = torch.stack(rows)
            if device is not None and store.device != torch.device(device):
                store = store.to(device)
            entry["store"] = store
            entry["bundles"] = {e: store[e] for e in range(store.shape[0])}   # views: no second copy
        if not entry["captured"] and capturing():
            entry["captured"] = True
        return store, entry["format"]

    # -- kept stores ----------------------------------------------------------------------------------------------------
    # A layer's store is a function of the stored matrices it was packed from and of this plugin's code: the model
    # plugin names the first (`key`: the tensors' files and spans, the format it asked for), the plugin adds the second.
    # keep() writes the store into the host's cache once its loads are done; restore() reads it back at the next load
    # instead of the checkpoint's per-expert tensors, which a layer of hundreds of experts reads and packs one expert at
    # a time. Bytes as packed: a restored store is the store the loads would build.
    def _kept_path(self, key):
        if not self.cache:
            return None
        import hashlib
        h = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode())
        h.update(_store_code())   # this plugin's code, its bundles' layout and packing among it
        h.update(json.dumps({"activation": self.activation, "activations": self.activations}, sort_keys=True).encode())
        return Path(self.cache) / "grouped-experts" / f"{h.hexdigest()[:32]}.store"

    def restore_ahead(self, items):
        """Start reading the kept stores of `items` ([(layer, key)], in the order the model restores them) into the
        device on a thread of their own: a layer's file is read into locked host memory while the layer before it
        crosses the link on a stream of the thread's, and restore(layer, key) takes the layer's store as read (waiting
        for it where it is not there yet), so the model's other loads go on meanwhile instead of after each read.
        Returns how many layers were started: none without a cache folder or a CUDA device."""
        import torch
        if not self.cache or not self._cuda() or self.device is None or torch.device(self.device).type != "cuda":
            return 0
        planned = [(layer, path, {"path": path, "done": False, "found": None}) for layer, key in items
                   for path in [self._kept_path(key)]
                   if path is not None and layer not in self.layers and layer not in self._ahead]
        if not planned:
            return 0
        self._ahead_ready = self._ahead_ready or threading.Condition()
        for layer, _, entry in planned:
            self._ahead[layer] = entry
        index = torch.device(self.device).index
        self._ahead_thread = threading.Thread(target=self._read_ahead, name="grouped-experts-restore", daemon=True,
                                              args=(planned, torch.cuda.current_device() if index is None else index))
        self._ahead_thread.start()
        return len(planned)

    def _read_ahead(self, planned, index):
        """restore_ahead()'s thread: each layer's store read and sent to the device in turn, through two locked host
        buffers (the older one reused once its copy is done); a layer that does not read whole is left to restore()."""
        import torch
        from crit_plugins.files import read_into
        from crit_plugins.memory import lock_host, unlock_host
        torch.cuda.set_device(index)
        device, stream, buffers = torch.device("cuda", index), torch.cuda.Stream(index), []
        try:
            for layer, path, entry in planned:
                found = None
                try:
                    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                    size = meta["experts"] * meta["bytes"]
                    if path.stat().st_size != size:
                        raise ValueError("size")
                    buffer = buffers.pop(0) if len(buffers) == 2 else None
                    if buffer is not None:
                        buffer[1].synchronize()
                        if buffer[0].numel() < size:
                            unlock_host(buffer[0])
                            buffer = None
                    if buffer is None:
                        tensor = torch.empty(size, dtype=torch.uint8)
                        if not lock_host(tensor):
                            raise ValueError("no locked host memory")
                        buffer = [tensor, torch.cuda.Event()]
                    buffers.append(buffer)
                    host = buffer[0][:size]
                    read_into([(str(path), 0, size)], host.numpy(), cached=False)   # its bytes go to the device
                    with torch.cuda.stream(stream):
                        store = torch.empty(size, dtype=torch.uint8, device=device)
                        store.copy_(host, non_blocking=True)
                        done = torch.cuda.Event()
                        done.record(stream)
                        buffer[1].record(stream)
                    found = {"meta": meta, "store": store, "event": done}
                except (OSError, ValueError, KeyError, RuntimeError):
                    found = None
                with self._ahead_ready:   # the entry itself: restore() may have taken it from _ahead already
                    entry.update(done=True, found=found)
                    self._ahead_ready.notify_all()
        finally:
            for tensor, event in buffers:
                event.synchronize()
                unlock_host(tensor)
            with self._ahead_ready:
                for _, _, entry in planned:
                    entry["done"] = True
                self._ahead_ready.notify_all()

    def _taken_ahead(self, layer, path):
        """restore_ahead()'s store of the layer read from `path`, waited for and ready on the current stream:
        (meta, store), or None where none was read ahead for it."""
        ahead = self._ahead.pop(layer, None)
        if ahead is None:
            return None
        with self._ahead_ready:
            while not ahead["done"]:
                self._ahead_ready.wait()
        found = ahead["found"]
        if found is None or ahead["path"] != path:
            return None
        import torch
        current = torch.cuda.current_stream(found["store"].device)
        current.wait_event(found["event"])
        found["store"].record_stream(current)
        return found["meta"], found["store"]

    def close(self):
        """The reads ahead and the writes keep() queued end before the plugin goes: their threads are waited for, the
        stores read ahead dropped, and restore()'s locked buffers let go where no forward() did."""
        self.settle()
        self.kept_written()
        thread, self._ahead_thread = self._ahead_thread, None
        if thread is not None:
            thread.join()
        self._ahead = {}
        if self._staging:
            self._drop_staging()

    def restore(self, layer, key):
        """The layer's store as keep() wrote it for `key` (what the model read the layer's experts from), read into the
        device; returns the facts keep() was given with it, or None where none is kept (no cache, another key, or a
        file that does not read whole), and the model then loads the layer's experts. A store restore_ahead() read
        is taken as it read it."""
        self.settle()
        path = self._kept_path(key)
        if path is None or layer in self.layers:
            return None
        ahead = self._taken_ahead(layer, path) if self._ahead else None
        if ahead is not None:
            meta, store = ahead
            for other, found in self.layers.items():   # as a new layer's first load: the layers before it become stores
                if found["store"] is None and found["bundles"]:
                    self._own(other)
            return self._restored(layer, path, meta, store.view(meta["experts"], meta["bytes"]))
        try:
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if path.stat().st_size != meta["experts"] * meta["bytes"]:
                raise ValueError("size")
        except (OSError, ValueError, KeyError):
            return None
        import torch
        from crit_plugins.files import read_into
        for other, found in self.layers.items():   # as a new layer's first load: the layers before it become stores
            if found["store"] is None and found["bundles"]:
                self._own(other)
        size = meta["experts"] * meta["bytes"]
        on_device = self.device is not None and torch.device(self.device).type == "cuda"
        host = self._stage(size) if on_device else None
        store = host[1] if host is not None else torch.empty(size, dtype=torch.uint8)
        try:   # in pieces read at once, past the page cache once read: the bytes go to the device
            read_into([(str(path), 0, size)], store.numpy(), cached=False)
        except (OSError, ValueError):
            return None
        if host is not None:   # one transfer from locked memory, while the next layer's file is read into the other
            device = torch.empty(size, dtype=torch.uint8, device=self.device)
            device.copy_(store, non_blocking=True)
            host[2].record()
            store = device
        elif self.device is not None:
            store = store.to(self.device)
        return self._restored(layer, path, meta, store.view(meta["experts"], meta["bytes"]))

    def _restored(self, layer, path, meta, store):
        if meta.get("declared") is not None:
            self._declare(layer, bool(meta["declared"]))
        self.layers[layer] = {"format": meta["format"], "bytes": meta["bytes"], "store": store, "captured": False,
                              "bundles": {e: store[e] for e in range(store.shape[0])}}
        from crit_plugins import disk_cache
        disk_cache.touch(path, [path.with_suffix(".json")])
        self.kept[layer] = "restored"
        return meta.get("facts") or {}

    def _stage(self, size):
        """A host buffer of `size` bytes locked with the driver for restore() and _own(), the older of two (its last copy
        and keep()'s write of it done first), so a layer's file is read, or a layer packed, while the layer before it
        goes to the device; [size, buffer, the event of its copy, keep()'s Event] or None where the driver locks
        no memory (restore then reads into pageable memory). The buffers go with the first forward()."""
        import torch
        from crit_plugins.memory import lock_host
        if any(entry[0] < size for entry in self._staging):   # a larger layer: new buffers
            self._drop_staging()
        if len(self._staging) == 2:
            entry = self._staging.pop(0)
            entry[3].wait()   # keep()'s write of the bytes packed into it
            entry[2].synchronize()
            self._staging.append(entry)
            return [entry[0], entry[1][:size], entry[2], entry[3]]
        tensor = torch.empty(size, dtype=torch.uint8)
        if not lock_host(tensor):
            return None
        written = threading.Event()
        written.set()
        entry = [size, tensor, torch.cuda.Event(), written]
        self._staging.append(entry)
        return list(entry)

    def _drop_staging(self):
        from crit_plugins.memory import unlock_host
        for _, tensor, event, written in self._staging:
            written.wait()
            event.synchronize()
            unlock_host(tensor)
        self._staging = []

    def keep(self, layer, key, facts=None):
        """Write the layer's store, all its experts loaded, into the host's cache for `key` (restore's), with the
        model's `facts` about it (JSON) beside it; a store the cache cannot take (no cache, the disk cache's cap or
        free-space floor) is not kept and the next load packs it again. Returns whether it was kept."""
        path = self._kept_path(key)
        if path is None or layer not in self.layers:
            self.kept[layer] = "no cache folder (the host's)" if path is None else "not loaded"
            return False
        packing = self._packing if self._packing is not None and self._packing["layer"] == layer else None
        if packing is not None:   # packed on the plugin's thread (load_layer later): written once it is packed
            store, format = self.layers[layer]["store"], self.layers[layer]["format"]
        else:
            store, format = self._own(layer)
        host, written = self.layers[layer].pop("host", (None, None))
        from crit_plugins import disk_cache
        meta = path.with_suffix(".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        admitted, reason = disk_cache.admit(path, store.numel(), [meta])
        if not admitted:
            self.kept[layer] = reason
            return False
        described = json.dumps({"experts": store.shape[0], "bytes": store.shape[1], "format": format,
                                "declared": self.declared.get(layer), "facts": facts or {}}, sort_keys=True)
        # The bytes are written on a thread of their own (disk_cache.Writes), so the load goes on meanwhile: from the
        # staging buffer the layer was packed into, which _stage() then gives out again once they are written (a copy
        # of them, a MoE model's 40 stores of 432 MB, took its first start 10 s), or a host copy of a device's store.
        if host is not None:
            written.clear()
        data = host if host is not None else store.cpu()

        def write(temporary):
            if packing is not None:
                packing["thread"].join()
                if packing["failure"] is not None:
                    raise RuntimeError(f"not packed: {packing['failure']}")
            data.numpy().tofile(temporary)
            meta.write_text(described, encoding="utf-8")

        def failed(error):
            self.kept[layer] = f"not written: {error}"
        if self._writes is None:
            self._writes = disk_cache.Writes("grouped-experts-keep", WRITES_QUEUED)
        self._writes.put(path, write, done=None if host is None else written.set, failed=failed)
        self.kept[layer] = "kept"
        return True

    def kept_written(self):
        """Waits until every store keep() queued is written (close() does too)."""
        if self._writes is not None:
            self._writes.close()
            self._writes = None

    # -- device form ----------------------------------------------------------------------------------------------------
    def fuses(self, layer, hook, prompt=False):
        """Whether forward() takes the epilogue `hook` (crit_plugins.fused's EXPERT_HOOKS) and does it in its combine's
        launch: gated_add, on crit's kernel where it has the combine's add (COMBINE_ADDS), unless option fusion is off.
        The fused call gives the separate gated_add's bits (the kernel core's gated_add). routes (a decode call, the
        same kernel): forward() hands the routes over uncombined (crit_plugins.fused's Routes), which the norm after
        the block combines with the combine's bits."""
        if not self.fusion or self.kernel is None or not hasattr(self.kernel, "COMBINE_ADDS"):
            return False
        return hook == "gated_add" or (hook == "routes" and not prompt)

    @property
    def takes_routes(self):
        """Whether forward() takes route= (the router's logits, routed in the experts' own launch where the call allows
        it): crit's kernel with routes_in_layer, unless option fusion is off."""
        return self.fusion and self.kernel is not None and hasattr(self.kernel, "routes_in_layer")

    def forward(self, layer, x, ids, weights, prompt=None, rows=None, epilogue=None, route=None):
        """out [tokens][hidden] FP32: the routed SwiGLU block over the layer's loaded bundles. prompt: whether the rows
        are a prompt chunk's (experts:phases: the model calls decode rows and prompt rows apart), which
        prompt_arithmetic computes where it is set; rows: not read (an expert cache's per-row counts). epilogue: a
        hook fuses() took, ("gated_add", rows, activation, out_dtype): the block's rows finished in the combine's
        launch, out [tokens][hidden] out_dtype (crit_plugins.fused); ("routes", ...) the same arguments: a Routes
        instead where the call runs as one (else the gated_add's rows). route (where takes_routes; ids and weights then
        None): (logits, bias, rule, top, select), the router's logits [tokens][experts], its bias, its rule as
        topk-routing's (softmax, before, renormalize, epsilon, floor, scaling, round) and a callable giving (ids,
        weights) as the router slot's select() does: a decode call that runs the kernel's one-launch layer routes its
        tokens there (the route launch's bits: the kernel core's route_row), any other call through select()."""
        if self._packing is not None:
            self.settle()
        if self._staging:   # the load is over: restore()'s buffers go
            self._drop_staging()
        store, format = self._own(layer, x.device)
        if route is not None:
            ids, weights, route = self._routes(layer, x, store, format, bool(prompt), route)
        return self.forward_bundles(layer, x, ids, weights, store, None, format, prompt=bool(prompt),
                                    epilogue=epilogue, route=route)

    def _routes(self, layer, x, store, format, prompt, route):
        """(ids, weights, the kernel's route= or None) of forward's route: output buffers the one-launch layer writes
        where the call runs it (routes_in_layer), else select()'s routes."""
        import torch
        logits, bias, rule, top, select = route
        if self.takes_routes and x.is_cuda and not prompt:
            format = self._named_format(layer, format)
            hidden = x.shape[1]
            inter = bundles.inter_of(format, hidden, store.shape[1], gated(self.activation))
            found = bundles.layout(format, hidden, inter, gated(self.activation))
            experts = store.shape[0]
            a4 = self._a4(layer, store, None, found)
            arithmetic = self._arithmetic(format, a4, hidden, inter, prompt)
            tokens = x.shape[0]
            if (logits.shape == (tokens, experts) and
                    tokens <= self._step(top, hidden, inter, experts, a4, arithmetic, format) and
                    self.kernel.routes_in_layer(self._workspace(tokens, top, experts, hidden, inter, x.device,
                                                                arithmetic), arithmetic)):
                ids = torch.empty(tokens, top, dtype=torch.int64, device=x.device)
                weights = torch.empty(tokens, top, dtype=torch.float32, device=x.device)
                return ids, weights, (logits, bias, rule, weights)
        ids, weights = select()
        return ids, weights, None

    def _named_format(self, layer, format):
        """A store's bundle format: awq and gptq stand for the int4_zp:<group> bundles the layer's loads packed."""
        if format in bundles.STORED_INT4:
            entry = self.layers.get(layer)
            if entry is None or not str(entry["format"]).startswith("int4_zp"):
                raise ValueError(f"grouped-experts: {format} experts are int4_zp:<group> bundles: name the bundles' "
                                 "format (bundles.bundle_format), or load the layer's experts first")
            return entry["format"]
        return format

    def forward_bundles(self, layer, x, ids, weights, store, slots, format, prompt=False, epilogue=None, route=None):
        """out [tokens][hidden] FP32: the routed SwiGLU block over a store [S][bundle_bytes] of `format` bundles, each
        expert in its slot (slots [experts] int32; None: expert e in slot e); routes to negative slots skipped. A long
        prompt chunk runs in parts (route_outputs' parts), each part's routes combined into its tokens' rows as it
        goes, so no call holds every route's row at once (a token's sum is over its own routes in route order: the
        same bits whole or in parts). epilogue: forward's. route: route_outputs' (a call of one part)."""
        import torch
        format = self._named_format(layer, format)
        tokens = ids.shape[0]
        step = self._part_tokens(layer, x, ids, store, slots, format, prompt)
        if tokens > step:
            if route is not None:
                raise ValueError("grouped-experts: a call in parts routes its tokens apart (forward's route)")
            out = add = None
            for t0 in range(0, tokens, step):
                part = slice(t0, t0 + step)
                y = self.route_outputs(layer, x[part], ids[part], store, slots, format, prompt=prompt)
                if add is None:   # the rows to add, once the routes before them are queued (a branch's join)
                    add = self._add(epilogue)
                    out = torch.empty(tokens, x.shape[1], dtype=torch.float32 if add is False else add[3],
                                      device=x.device)
                found = self.combine(y, ids[part], weights[part], slots,
                                     add=None if add is False else (add[0][part], _rows(add[1], part), add[2]),
                                     out_dtype=None if add is False else add[3])
                out[part] = found
            return out
        y = self.route_outputs(layer, x, ids, store, slots, format, prompt=prompt, route=route)
        add = self._add(epilogue)
        if add is not False and epilogue[0] == "routes" and y.is_cuda:
            return self._handed(y, ids, weights, slots, add)
        if add is False:
            return self.combine(y, ids, weights, slots)
        return self.combine(y, ids, weights, slots, add=add[:3], out_dtype=add[3])

    def _handed(self, y, ids, weights, slots, add):
        """The routes of a single call handed over uncombined (crit_plugins.fused's Routes): the combine's operands as
        combine() passes them to the kernel, and the combine itself as join()."""
        import torch
        from crit_plugins.fused import Routes
        weights = weights if weights.dtype == torch.float32 and weights.is_contiguous() else weights.float().contiguous()
        ids = ids.contiguous()
        s = None if slots is None else (slots if slots.dtype == torch.int32 else slots.int()).contiguous()
        experts = slots.numel() if slots is not None else ANY_EXPERT
        rows, gate, activation, out_dtype = add
        out_dtype = out_dtype or rows.dtype
        return Routes(y, ids, weights, s, experts, rows, gate, activation, out_dtype,
                      lambda: self.combine(y, ids, weights, slots, add=(rows, gate, activation), out_dtype=out_dtype))

    def _add(self, epilogue):
        """An epilogue's gated add as (rows, gate, activation, out_dtype), its rows asked for now; False without one."""
        if epilogue is None:
            return False
        name, rows, activation, out_dtype = epilogue
        if name not in ("gated_add", "routes") or not self.fuses(None, name):
            raise ValueError(f"grouped-experts: an epilogue it does not take ({name!r}): ask fuses() first")
        y, gate = rows()
        return y, gate, activation, out_dtype

    def _part_tokens(self, layer, x, ids, store, slots, format, prompt=False):
        """Tokens per part of a call of these routes over this store (_step's)."""
        if not bundles.known(format):
            raise ValueError(f"grouped-experts computes {', '.join(KNOWN)}, not {format!r}")
        hidden = x.shape[1]
        inter = bundles.inter_of(format, hidden, store.shape[1], gated(self.activation))
        found = bundles.layout(format, hidden, inter, gated(self.activation))
        experts = slots.numel() if slots is not None else store.shape[0]
        a4 = self._a4(layer, store, None if slots is None else slots.int().contiguous(), found)
        arithmetic = self._arithmetic(format, a4, hidden, inter, prompt)
        return self._step(ids.shape[1], hidden, inter, experts, a4, arithmetic, format)

    def _arithmetic(self, format, a4, hidden, inter, prompt=False):
        """The arithmetic a call over a layer of `format` runs: prompt_arithmetic for prompt rows where it names one,
        else arithmetic where it names one; auto, the format's own tensor cores where own_cores has them (speed mode on
        a GPU that has them: fp4 for W4A4 NVFP4 experts, fp8 for FP8 ones, hidden and inter multiples of 128, as those
        take), and for an NVFP4 layer without input scales fp4-row on prompt rows where _prompts_may_split allows it (decode
        rows, bound by their weights' bytes, keep tensor: FP4 operands save them nothing), else tensor. A row-scaled FP4
        arithmetic computes nvfp4 bundles of hidden and inter multiples of 128, other layers tensor."""
        fits = hidden % 128 == 0 and inter % 128 == 0
        asked = self.prompt_arithmetic if prompt and self.prompt_arithmetic not in ("same", "auto") else self.arithmetic
        if asked in ROW_SCALED:
            return asked if format == "nvfp4" and fits else "tensor"
        if asked != "auto":
            return asked
        own = "fp4" if format == "nvfp4" and a4 else "fp8" if format in TENSOR_CORES["fp8"][0] else None
        if own in self.own_cores and fits:
            return own
        if (prompt and self.prompt_arithmetic == "auto" and format == "nvfp4" and fits and "fp4-row" in self.own_cores
                and self._prompts_may_split()):
            return "fp4-row"
        return "tensor"

    def route_outputs(self, layer, x, ids, store, slots, format, prompt=False, route=None):
        """Each route's unweighted output row, [tokens * top][hidden] FP32 (a workspace: valid until the next call of
        the shape); routes with id -1 or a negative slot keep the rows they had. prompt: a prompt chunk's rows
        (prompt_arithmetic). route: the kernel's (logits, bias, rule, weights), ids and weights then its outputs
        (forward's route, where _routes found the one-launch layer)."""
        import torch
        format = self._named_format(layer, format)
        if not bundles.known(format):
            raise ValueError(f"grouped-experts computes {', '.join(KNOWN)}, not {format!r}")
        tokens, top = ids.shape
        hidden = x.shape[1]
        inter = bundles.inter_of(format, hidden, store.shape[1], gated(self.activation))
        found = bundles.layout(format, hidden, inter, gated(self.activation))
        experts = slots.numel() if slots is not None else store.shape[0]
        declared = self.arithmetic == "declared"
        if declared and format not in DECLARED:
            raise ValueError(f"grouped-experts: arithmetic declared computes {' and '.join(DECLARED)} experts, not "
                             f"{format}")
        slots = None if slots is None else (slots if slots.dtype == torch.int32 else slots.int()).contiguous()
        a4 = self._a4(layer, store, slots, found)
        arithmetic = self._arithmetic(format, a4, hidden, inter, prompt)
        if arithmetic == "fp4" and not a4:
            raise ValueError("grouped-experts: arithmetic fp4 runs NVFP4 experts W4A4: this layer's bundles carry no "
                             "input scales (fp4-row takes each route's own scale)")
        if self.arithmetic == "auto" and not prompt:
            self.chosen[layer] = arithmetic
        elif prompt and (self.prompt_arithmetic not in ("same", "auto") or self.arithmetic == "auto"):
            self.prompt_chosen[layer] = arithmetic
        step = self._step(top, hidden, inter, experts, a4, arithmetic, format)
        if tokens > step:   # a long prompt chunk in parts: every route keeps its bits whatever part it falls in
            y = torch.empty(tokens * top, hidden, device=x.device,
                            dtype=torch.bfloat16 if self._half(arithmetic, prompt) else torch.float32)
            for t0 in range(0, tokens, step):
                part = self.route_outputs(layer, x[t0:t0 + step], ids[t0:t0 + step], store, slots, format,
                                          prompt=prompt)
                y[t0 * top:(t0 + step) * top] = part
            return y
        ws = self._workspace(tokens, top, experts, hidden, inter, x.device, arithmetic, self._half(arithmetic, prompt))
        if self.kernel is not None and x.is_cuda:
            xb = x if x.dtype == torch.bfloat16 and x.is_contiguous() else x.to(torch.bfloat16).contiguous()
            return self.kernel.route_outputs(xb, ids if route is not None else ids.contiguous(), store, slots,
                                             bundles.kernel_layout(found, self.activation, self.caps), ws,
                                             a4 and arithmetic not in ROW_SCALED, arithmetic,
                                             **({} if route is None else {"route": route}))
        if route is not None:
            raise ValueError("grouped-experts: a call routes its tokens itself on crit's kernel alone")
        if declared or arithmetic in ROW_SCALED:
            raise ValueError(f"grouped-experts: arithmetic {arithmetic} runs on crit's kernel {KERNEL}: CUDA "
                             f"activations, not {x.device}")
        return fallback.route_outputs(x, ids, store, slots, found, a4, ws.y, self.activation, self.caps)

    def combine(self, y, ids, weights, slots=None, add=None, out_dtype=None):
        """out [tokens][hidden] FP32: each token's routes in route order, fmaf(weight, row, sum), over the routes with
        id >= 0 (and a slot >= 0 when slots are given). add (rows, gate, activation): the sums finished by the kernel
        core's gated add in the same launch (fused-norms' gated_add's bits), out out_dtype (rows' by default)."""
        import torch
        weights = weights if weights.dtype == torch.float32 and weights.is_contiguous() else weights.float().contiguous()
        if self.kernel is not None and y.is_cuda:
            experts = slots.numel() if slots is not None else ANY_EXPERT
            s = None if slots is None else (slots if slots.dtype == torch.int32 else slots.int()).contiguous()
            if add is None:
                return self.kernel.combine(y, ids.contiguous(), weights, s, experts, True)
            out = torch.empty(ids.shape[0], y.shape[1], dtype=out_dtype or add[0].dtype, device=y.device)
            return self.kernel.combine(y, ids.contiguous(), weights, s, experts, True, out=out, add=add)
        if add is not None:
            raise ValueError("grouped-experts: a combine's gated add runs on crit's kernel alone (fuses())")
        return fallback.combine(y, ids, weights, slots)

    def _a4(self, layer, store, slots, found):
        """Whether a call over `store` runs the layer W4A4 (activations nvfp4 and nvfp4 bundles that carry their input
        scales) or W4A16. The first eager call over a (layer, store) reads the input scales of the bundles its slot table
        names: all of them carry theirs or none does, and a layer whose loads or packs declared its activations gets
        bundles that match (a W4A4 layer's bundles packed without their scales would give zeros). Captures replay
        what that eager call decided."""
        if self.activations != "nvfp4" or found["format"] != "nvfp4":
            return False
        key = (layer, store.data_ptr(), tuple(store.shape), str(store.device))
        if key in self.paths:
            return self.paths[key]
        known = self.declared.get(layer)
        if capturing():
            if known is None:
                raise ValueError(f"grouped-experts: layer {layer}'s activations are not known inside a capture: run one "
                                 "eager call over its store first")
            return known
        named, carrying = bundles.input_counts(store, found, slots)
        if 0 < carrying < named:
            raise ValueError(f"grouped-experts: layer {layer}'s bundles mix input scales ({carrying} of the {named} "
                             "its slot table names carry them): one kernel call runs a layer W4A4 or W4A16")
        if named == 0:   # nothing routed through this store yet: no bundle to read
            return bool(known)
        carried = carrying == named
        if known is not None and known != carried:
            raise ValueError(f"grouped-experts: layer {layer}'s experts declare "
                             f"{'input scales (W4A4)' if known else 'no input scales (W4A16)'}, but the store's bundles "
                             f"{'lack' if known else 'carry'} them: pack the layer's bundles from its stored tensors")
        self.paths[key] = carried
        return carried

    def _step(self, top, hidden, inter, experts, a4, arithmetic, format):
        """Tokens per part of a long call in `arithmetic`: the route rows workspace_mib holds and at most MAX_ITEMS
        kernel items, whole multiples of 256."""
        per_route = hidden * 4 + inter * 2 + (hidden * 2 if a4 else 0) + PLAN_BYTES   # y FP32, h BF16, W4A4 operands
        if arithmetic == "declared":   # quantized inputs and scales, gate/up rows FP32, the quantized intermediate
            block = 32 if format == "int4" else 16
            per_route += hidden + hidden // block * 4 + 8 * inter + inter + inter // block * 4
        if arithmetic == "fp4":   # the inputs' and the intermediate's codes and scale bytes
            per_route += (hidden + inter) // 2 + (hidden + inter) // 16
        if arithmetic in ROW_SCALED:   # each term's codes and scale bytes, and the routes' 1 / g
            terms = 2 if arithmetic == "fp4-row2" else 1
            per_route += terms * ((hidden + inter) // 2 + (hidden + inter) // 16) + 8
        if arithmetic == "fp8":   # the inputs' and the intermediate's codes and FP32 group scales
            per_route += (hidden + inter) + (hidden + inter) // 32
        by_bytes = self.workspace_bytes // (per_route * top)
        by_items = max(0, MAX_ITEMS - experts) * 8 // top   # items: ceil(routes / width) + min(experts, routes)
        return max(256, min(by_bytes, by_items) // 256 * 256)

    def _prompt_items(self, tokens, top, experts, hidden, inter, arithmetic):
        """(width, tile) of a call's items: None, False (the kernel's width_for) but for an FP4 prompt-sized call
        (8 routes an expert or more, an FP4 tensor-core arithmetic), whose items prompt_items picks: fp4-prompt
        (32), fp4-tile (64 through the block tile), fp4-wide (128, on the experts it takes: _wide; others run
        fp4-tile), or auto: the one the engine's sweep report on this device timed fastest at the call's tokens over
        both passes (crit_kernels.select.fastest). Without a report of them all: fp4-wide from WIDE_ROUTES routes an
        expert (on an RTX 5090, 2,048 x 512, 0.96-1.01x fp4-tile's time at 16, 0.90-0.93x at 64, 0.72-0.76x at 128),
        else fp4-tile (0.73-0.99x fp4-prompt's from 128 to 8,192 tokens at 2,560 x 640 and 2,048 x 768)."""
        if arithmetic not in FP4_MMA or tokens * top < 8 * experts:
            return None, False
        chosen, why = self.prompt_items, "the prompt_items option"
        if chosen == "auto":
            wide = self._wide(hidden, inter, arithmetic)
            names = ["fp4-prompt", "fp4-tile"] + (["fp4-wide"] if wide else [])
            chosen = "fp4-wide" if wide and tokens * top >= WIDE_ROUTES * experts else "fp4-tile"
            why = "no sweep report of every structure on this device"
            report = _report(self.device)
            if report is not None:
                from crit_kernels import select

                def both(structure):
                    passes = [select.times(report, structure, {"gate_up": g, "hidden": hidden, "inter": inter})
                              for g in (1, 0)]
                    return {r: passes[0][r] + passes[1][r] for r in set(passes[0]) & set(passes[1])}
                found = select.fastest([(name, both(name)) for name in names], tokens, default=None)
                if found is not None:
                    chosen, why = found, "the sweep report's fastest at these tokens"
        elif chosen == "fp4-wide" and not self._wide(hidden, inter, arithmetic):
            chosen, why = "fp4-tile", "fp4-wide does not take these experts"
        self.items_chosen[(hidden, inter, tokens)] = {"structure": chosen, "by": why}
        return PROMPT_WIDTHS[chosen]

    def _wide(self, hidden, inter, arithmetic):
        """Whether the kernel's fp4-wide items take a call: W4A4 at the experts' input scales, on bundles it reads
        (grouped_experts.wide_fits, as wide_fits reads a kernel layout)."""
        if arithmetic != "fp4" or not hasattr(self.kernel, "wide_fits") or hidden % 256 or inter % 256:
            return False
        parts = self.layout("nvfp4", hidden, inter)["components"]
        return all(offset % 16 == 0 for offset, *_ in parts.values())

    def _workspace(self, tokens, top, experts, hidden, inter, device, arithmetic=None, half=False):
        """The kept workspace of a call's shape, made at its first call, its items as _prompt_items gives the call's
        arithmetic. The key holds the items (width, tile) too: an FP4 prompt call's items (64-route tiles) and
        another arithmetic's of the same shape (a W4A16 MTP layer beside W4A4 trunk layers) are other buffers, and a
        call on a workspace made for other items reads and writes past them. A call outside a capture never runs in
        a workspace a capture made: the capture's buffers live in the graph memory pool the engine's captures share,
        theirs for the replays alone, and an eager call of a captured shape (a score of a bucket's tokens) reading and
        writing them faulted on an RTX 5090 (an illegal address in fp4_inputs, the items' count read back as
        28,949,309 at a 512-token score of a 512-token bucket's engine). Such a call runs in a kept prompt workspace's
        leading rows where one fits, else in one of its own for that call alone (kept, it would hold step memory
        past the step: Core's step arena)."""
        cuda = self.kernel is not None and str(device).startswith("cuda")
        items = self._prompt_items(tokens, top, experts, hidden, inter, arithmetic) if cuda else (None, False)
        items = (*items, bool(half and cuda))
        key = (tokens, top, experts, hidden, inter, str(device), items)
        if key in self.captured and not capturing():
            found = self._within(tokens, key, arithmetic) if tokens * top > 1024 else None
            if found is None:
                found = self._made(tokens, top, experts, hidden, inter, device, items, cuda)
            return found
        found = self.workspaces.get(key)
        if found is None and tokens * top > 1024 and not capturing():
            # A prompt-sized call of fewer tokens than a kept prompt workspace of its shape runs in that one's buffers
            # (the leading rows; its items' capacity and width cover it), so a chunk and its MTP pass, or a part and the
            # last part, keep one workspace rather than one each.
            found = self._within(tokens, key, arithmetic)
        if found is None:
            found = self.workspaces[key] = self._made(tokens, top, experts, hidden, inter, device, items, cuda)
            if tokens * top > 1024:
                self.prompt_shapes.append(key)
        if key not in self.captured and capturing():
            self.captured.add(key)   # a graph replays into it: never dropped
            if key in self.prompt_shapes:
                self.prompt_shapes.remove(key)
        while len(self.prompt_shapes) > PROMPT_KEEP:
            self.workspaces.pop(self.prompt_shapes.pop(0), None)
        return found

    def _made(self, tokens, top, experts, hidden, inter, device, items, cuda):
        """A new workspace of a call's shape and items."""
        if cuda:
            width, tile, half = items
            return self.kernel.Workspace(tokens, top, experts, hidden, inter, device, width=width, tile=tile,
                                         **({"half": True} if half else {}))
        return _TorchWorkspace(tokens, top, hidden, device)

    def _within(self, tokens, key, arithmetic=None):
        """A view of the smallest kept prompt workspace of key's shape with at least `tokens` tokens, or None."""
        top, experts = key[1], key[2]
        fits = sorted((k for k in self.prompt_shapes if k[1:] == key[1:] and k[0] >= tokens), key=lambda k: k[0])
        for k in fits:
            parent = self.workspaces.get(k)
            if parent is None:
                continue
            if isinstance(parent, _TorchWorkspace):
                return _TorchWorkspace.within(parent, tokens * top)
            width, tile = self._prompt_items(tokens, top, experts, key[3], key[4], arithmetic)
            width = width or self.kernel.width_for(tokens * top, experts)
            if (width, tile) != (parent.width, getattr(parent, "tile", False)):
                continue
            return _KernelWithin(parent, tokens)
        return None

    def facts(self):
        """The plugin's work, each layer's included: {layer: {format, activations}} (nvfp4 or bf16 activations) for every
        layer it has loaded, packed for or read a store of."""
        layers = {}
        for layer, entry in self.layers.items():
            layers[str(layer)] = {"format": entry["format"], "activations": self._named(entry["format"], layer)}
        for layer, w4a4 in self.declared.items():
            layers.setdefault(str(layer), {"format": "nvfp4", "activations": "nvfp4" if w4a4 else "bf16"})
        for (layer, *_), w4a4 in self.paths.items():
            layers.setdefault(str(layer), {"format": "nvfp4", "activations": "nvfp4" if w4a4 else "bf16"})
        for layer, arithmetic in self.chosen.items():   # what arithmetic auto ran each layer in
            layers.setdefault(str(layer), {})["arithmetic"] = arithmetic
        for layer, arithmetic in self.prompt_chosen.items():   # ... and its prompt rows, where they may differ
            if arithmetic != self.chosen.get(layer, arithmetic) or self._prompts_apart():
                layers.setdefault(str(layer), {})["prompt_arithmetic"] = arithmetic
        return {"experts": {"arithmetic": self.arithmetic, "activations": self.activations, "layers": layers,
                            **({"prompt_arithmetic": self.prompt_arithmetic} if self._prompts_apart() else {}),
                            # what FP4 prompt calls' items ran (prompt_items), by hidden x inter @ tokens, and why
                            **({"prompt_items": {f"{h}x{i}@{t}": v for (h, i, t), v in sorted(self.items_chosen.items())}}
                               if self.items_chosen else {}),
                            "path": "kernel" if self.kernel is not None else "torch",
                            "row_invariance": {"rows": True, "prompt_rows": True}}}

    def _half(self, arithmetic, prompt):
        """Whether a call keeps its routes' rows in BF16 until the combine (prompt_routes): a prompt chunk's on the fp4 and fp8
        arithmetics, where the engine asks its prompt rows row-exact or less (a decoded token's rows stay FP32, so the two
        phases' bits part) and the kernel has them. Decided by the phase, never the chunk's length: a token's bits stay
        its own."""
        from crit_plugins.kernels import asks
        return bool(prompt and self.prompt_routes == "auto" and self.speed and arithmetic in ("fp4", "fp8")
                    and asks("prompt") in ("row-exact", "repeatable") and self.half_routes)

    def _halves(self):
        """Whether a layer the plugin has runs its prompt rows' routes in BF16 (_half)."""
        if self.arithmetic != "auto":
            return self._half(self.arithmetic, True)
        nvfp4 = any(self.declared.values()) or any(self.paths.values())
        fp8 = any(entry["format"] in TENSOR_CORES["fp8"][0] for entry in self.layers.values())
        return any(has and a in self.own_cores and self._half(a, True) for a, has in (("fp4", nvfp4), ("fp8", fp8)))

    def _prompts_may_split(self):
        """Whether auto may give prompt rows another arithmetic than decode rows': in quality mode speed where the
        engine asks its prompt rows no more than row-exact (the engine's policy, active around each call)."""
        from crit_plugins.kernels import asks
        return self.speed and asks("prompt") in (None, "row-exact", "repeatable")

    def _prompts_apart(self):
        """Whether prompt rows run another arithmetic than decode rows: prompt_arithmetic names one, or auto gives
        fp4-row to an NVFP4 layer without input scales (_prompts_may_split)."""
        if self.prompt_arithmetic not in ("same", "auto"):
            return True
        return (self.prompt_arithmetic == "auto" and self._prompts_may_split() and "fp4-row" in self.own_cores and
                (any(not w4a4 for w4a4 in self.declared.values()) or
                 any(v in ROW_SCALED for v in self.prompt_chosen.values())))

    def exactness(self):
        """The level its rows keep (crit_plugins.exactness; Core compares it with the level the configuration asks).
        arithmetic declared is crit's integer block order, the CPU expert tier's bits, for every row. arithmetic
        tensor: decode rows row-exact and a prompt row the bits of the same route decoded (exact). On the kernel the
        prompt structures have the decode structure's bits; the torch arithmetic is one computation for both, which
        keeps a route's bits at every row count. None for both phases before a layer is loaded, packed for or read."""
        if not (self.layers or self.declared or self.paths):
            return {"decode": None, "prompt": None}   # no rows computed yet
        if self.arithmetic == "declared":
            return {"decode": "declared", "prompt": "declared"}
        if self._prompts_apart() or self._halves():   # a prompt row's bits its own, not the decoded route's
            return {"decode": "row-exact", "prompt": "row-exact"}
        return {"decode": "row-exact", "prompt": "exact"}   # tensor and fp4: prompt structures with the decode's bits

    def _named(self, format, layer):
        if format != "nvfp4" or self.activations != "nvfp4":
            return "bf16"
        return "nvfp4" if self.declared.get(layer) else "bf16"


class _KernelWithin:
    """The kernel's Workspace for `tokens` tokens over the leading rows of a larger one's buffers: the same
    items (capacity covers fewer routes at the same width), h, y, ones, the W4A4 operands sliced to its routes and the
    one-launch layer's ints."""

    def __init__(self, parent, tokens):
        self.parent, self.tokens, self.top = parent, int(tokens), parent.top
        self.experts, self.routes = parent.experts, self.tokens * parent.top
        self.width, self.capacity, self.tile = parent.width, parent.capacity, getattr(parent, "tile", False)
        self.half = getattr(parent, "half", False)
        self.item_slot, self.item_routes, self.item_count = parent.item_slot, parent.item_routes, parent.item_count
        self.h, self.y = parent.h[:self.routes], parent.y[:self.routes]
        self.ones = parent.ones[:self.routes] if parent.ones is not None else None
        self.hidden, self.inter, self.device = parent.hidden, parent.inter, parent.device
        self._xa = None

    @property
    def xa(self):
        if self._xa is None and self.parent.xa is not None:
            return self.parent.xa[:self.routes]
        return self._xa

    @xa.setter
    def xa(self, value):
        self._xa = value

    def declared(self, layout):
        return {k: v[:self.routes] for k, v in self.parent.declared(layout).items()}

    def fp4(self):
        return {k: v[:self.routes] for k, v in self.parent.fp4().items()}

    def fp4_rows(self, terms):
        return {k: v[:self.routes] for k, v in self.parent.fp4_rows(terms).items()}

    def fp8(self):
        return {k: v[:self.routes] for k, v in self.parent.fp8().items()}

    def layer_sync(self):   # the kernel's one-launch layer (runs_layer): the parent's ints, zero between calls
        return self.parent.layer_sync()


class _TorchWorkspace:
    def __init__(self, tokens, top, hidden, device):
        import torch
        self.y = torch.zeros(tokens * top, hidden, dtype=torch.float32, device=device)

    @classmethod
    def within(cls, parent, routes):
        found = cls.__new__(cls)
        found.y = parent.y[:routes]
        return found


PROMPT_ITEMS = ("auto", "fp4-prompt", "fp4-tile", "fp4-wide")
PROMPT_WIDTHS = {"fp4-prompt": (32, False), "fp4-tile": (64, True), "fp4-wide": (128, False)}   # (width, tile)
WIDE_ROUTES = 16   # routes an expert from which an untimed prompt call takes fp4-wide
FP4_MMA = ("fp4", "fp4-row", "fp4-row2")   # the arithmetics on the FP4 tensor cores (prompt_items' structures)
_REPORTS = {}


def _report(device):
    """The sweep report of grouped-experts beside the engine's tuning (crit kernels sweep writes <id>.json and
    <id>.report.json side by side) where it was swept on this device's model, else None."""
    from crit_plugins.kernels import tuning_file
    path = tuning_file(KERNEL)
    if path is None:
        return None
    if str(path) not in _REPORTS:
        try:
            _REPORTS[str(path)] = (json.loads(path.read_text(encoding="utf-8")),
                                   json.loads(path.with_name(f"{KERNEL}.report.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            _REPORTS[str(path)] = None
    found = _REPORTS[str(path)]
    if found is None:
        return None
    import torch
    swept = found[0].get("device")
    here = torch.cuda.get_device_name(device) if device is not None and torch.cuda.is_available() else None
    return found[1] if swept in (None, here) else None


def create(context, options, parts):
    return GroupedExperts(context, options, parts)
