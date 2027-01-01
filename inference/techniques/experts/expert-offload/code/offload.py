"""expert-offload's engine: one object that decides where a mixture of experts' routed experts live and who computes
each route, and runs a routed layer in one call.

The decision tree, at begin() (sizes) and open() (after the model's own pools, with the device's free memory then):

    tier      device  every expert fits on the device beside the model's own needs: one store per layer, no cache
              ram     host memory holds every bundle: a mapped bundle store the device reads, a device expert cache
                      in every byte left
              disk    host memory does not: a store file read on the host at a queue depth, a host tier of the
                      memory that is free holding what the device cache evicts, the cache in front of both
    misses    cpu     the CPU tier computes every miss beside the device (on the host's pool, posted and joined in
                      the stream: Core's crit_plugins.host) while the link copies it into the cache beside the
                      round: it serves from the next round, in the slot of the expert routed longest ago (policy
                      recent). The device's rows then take the CPU's integer order
              link    every miss copied into a cache slot before its layer reads it (the clock picks the slot), the
                      device's rows in the kernel's tensor arithmetic
    short     a prompt chunk of fewer routes than a layer has experts, where the CPU tier computes decode misses
    prompts   and prompt rows keep its order: its missed routes on the CPU tier where they cost less there than
              their experts over the link (both measured at open()), else copied into the ring as below
    prompts   a prompt chunk stages its layer's non-resident experts through the cache's ring and runs in the tensor
              arithmetic (prompt_arithmetic) or the CPU's order. A staged layer serves every chunk that reads it: a
              model that runs a span of a prompt layer by layer (stages_prompts tells it to) brings each layer's
              experts over the link once for the span, however many chunks and steps it takes

The parts it runs, each behind one interface, and where a new one goes:

    a store      expert_store.Store: BundleStore (the ram tier), file_store.FileStore (the disk tier)
    a residency  device_residency.POLICIES: what the cache (expert_cache.ExpertCache) keeps
    a format     formats.stored(): the tensors of a checkpoint, or a GGUF's rows as the file has them; each names its
                 bundles, its kernel's rows (grouped-experts, gguf-rows) and its CPU tier, which
                 device_dispatch.DeviceDispatch posts to and joins

decide.py holds the decisions made from numbers alone, pricing.py the times they are made from, store_files.py where
a store file is kept. Nothing here is new arithmetic."""
import hashlib
import json
import os
from pathlib import Path

from crit_plugins import primitives
from crit_plugins.arithmetic import ALONE, DECLARED, kept
from crit_plugins.memory import COPIES   # the cache's rank in the device's eviction order: copies, whose loss costs speed

from . import cpu_bundles, device_dispatch, expert_cache, expert_store, pricing, store_files
from .decide import CPU_WINS, GIB, MISS_FORMATS, cache_slots, choose_misses, choose_tier, diagnosis
from .file_store import FileStore
from .formats import stored

PROFILE_KIND = "expert-offload-routing"


def host_available_bytes():
    """Host memory available now, as Core reads it (crit_plugins.host): 0 where the OS does not say."""
    from crit_plugins.host import memory_bytes
    return memory_bytes()["available"]


class ExpertOffload:
    """The experts slot's device form for experts of any size against the device: load() every expert as for experts
    that fit, open() once the model's pools are made, forward() per routed layer."""

    # Its bundles are packed on the host, whatever the tier: a model plugin hands load() host tensors (an expert
    # read onto the device first crossed the link twice on its way to host memory, 25,000 times a load).
    host_loads = True

    def __init__(self, source, placement, options, code, context):
        self.source, self.placement, self.options, self.code = source, placement, dict(options), code
        self.context = context
        self.settings = self._settings()
        from crit_plugins.kernels import asks, quality_mode
        self.asked = asks("prompt")   # the level the engine asks of its prompt rows, None where it asks nothing
        self.items_chosen = {}   # tokens of an FP4 prompt call -> the structure its items run, and why
        self.speed = quality_mode() == "speed"   # the device rows on the format's own tensor cores (_tensor)
        self.kernel, self.kernel_reason = None, "no CUDA device"
        self.shape = None          # (layers, experts, format, hidden, inter)
        self.tier = None
        self.misses = None
        self.miss_times = None     # {"cpu": us, "link": us} a missed expert, measured at open() where misses is auto
        self.miss_source = None    # "measured" in this process, or "recorded" in the package's decisions
        self.miss_trials = None    # the host's prices of the whole layers those come from, microseconds
        self.link_us = None        # microseconds the link takes a bundle, measured at open() (a mapped store on CUDA)
        self.link_trials = None    # each timed batch's microseconds a bundle over the link, the uncounted first included
        self.activation = "silu"   # the blocks' gate (activate): silu; gelu_tanh, softcapped_silu or clamped_silu
        self.caps = None           # (caps) in the tensor arithmetic
        self.reasons = {}
        self.bundle_layout = None
        self.padded = None         # (the checkpoint's inter, the wider one the device tier's bundles store: begin())
        self.stored = None         # the experts' stored format (formats.stored), from begin()
        self.a4 = None             # nvfp4: the routed layers' experts carry their input scales (W4A4)
        self.a4_layers = {}        # nvfp4 layer -> whether its experts carry input scales (W4A4) or not (W4A16)
        self.resident = {}         # layer -> device store [experts][bundle_bytes]: layers kept whole on the device
        self.link_layers = []      # W4A16 layers beside W4A4 ones: the cache's link layers (their misses over the link)
        self.top = None            # the routes a decode row takes (begin)
        self.decode_routes = None  # the most routes a decode round makes in a layer (begin: decode_rows x top)
        self.stores = {}           # device tier: layer -> device store [experts][bundle_bytes]
        self.store = None          # ram / disk tier: the host store
        self.cache = self.dispatch = self.part = None
        self.policy = None         # the cache's residency: recent or ranked beside the CPU tier, clock over the link
        self.core = []             # the pinned core's keys: experts held on the device alone (the pinned option)
        self._scratch = None     # a scratch of its own, where no engine gives one (a test, a bench)
        self.memory = None       # the device's memory (crit_plugins.memory): the ledger the cache is a giver of
        self.shrinks = 0
        self.loaded = 0
        self._prompt_open = False
        self._last_layer = None
        self._ahead = None       # the decode layer routed before its rows: (layer, ids, slot table, slots withdrawn)
        self.device = None

    # -- the host form: the reference block over the expert_source's matrices ----------------------------------------
    def run(self, layer, x, ids, weights):
        reference = self.code["reference"]
        used = [e for row in ids for e in row if e >= 0]
        if not used:
            return [[0.0] * len(row) for row in x]
        cache = {}

        def matrices(expert):
            if expert not in cache:
                cache[expert] = self.source.matrices(layer, expert)
            return cache[expert]
        return reference.moe_block(x, ids, weights, lambda e: matrices(e)[0], lambda e: matrices(e)[1],
                                   len(matrices(used[0])[0]) // (2 if self.gated else 1),
                                   activation=self.activation, caps=self.caps)

    @property
    def gated(self):
        """Whether the blocks have gate rows (every activation but an ungated block's: crit_plugins.primitives)."""
        return primitives.gated(self.activation)

    def activate(self, name, caps=None):
        """The gate of the blocks' product, act(gate) * up: silu (SwiGLU, the default), gelu_tanh, or softcapped_silu
        or clamped_silu with caps (gate, up) (experts:activations), before open(). The CPU tier computes SwiGLU blocks
        alone, so a block gated otherwise has its misses copied over the link and every row in the kernel's tensor
        arithmetic (GGUF experts: silu, gelu_tanh and clamped_silu, on the device and in the CPU tier)."""
        primitives.check_activation(name, caps, "expert-offload")
        if self.part is not None:
            raise ValueError("the blocks' activation is set before open()")
        if self.shape is not None and primitives.gated(name) != self.gated:
            raise ValueError(f"an ungated block's activation ({name}) is set before begin(): its bundles have no gate "
                             "rows")
        self.activation, self.caps = name, None if caps is None else (float(caps[0]), float(caps[1]))

    # -- sizes and the tier -----------------------------------------------------------------------------------------
    def _settings(self):
        """A tuned settings file (crit plugins offload's offload.json) from the package, or {}."""
        name = self.options.get("settings") or ""
        if not name:
            return {}
        path = Path(name)
        if not path.is_absolute() and getattr(self.context, "package", None) is not None:
            path = Path(self.context.package) / path
        value = json.loads(path.read_text(encoding="utf-8"))
        return value.get("options", {}).get("expert-offload", value)

    def _option(self, name):
        return self.settings.get(name, self.options[name])

    def begin(self, layers, experts, format, hidden, inter, device_bytes=0, identity=None, device="cuda",
              formats=None, decode_rows=None, top=None, host_bytes=0):
        """Before the loads: the routed experts' geometry (layers counts every layer whose experts load(), a draft
        layer's included), the device bytes the model will still allocate (its KV, state and prompt pools), and the
        checkpoint's identity for a store file. Format "gguf" (a GGUF checkpoint's experts as stored) takes each
        layer's formats, {layer: (gate_up type, down type)}; format "mixed" (a checkpoint whose layers' experts are
        stored in several formats) each layer's format, {layer: name}. decode_rows and top: the most rows one decode round runs
        through a layer, every plan of the round counted (a captured round lists its victims once, at its start), and
        the routes a row takes: they bound the slots a link layer's misses take a round (link_reserve()). host_bytes:
        the host memory the model will still take beside the experts (lookup tables it places off the device, in host
        memory or read in place from their files), which the host memory available now does not count yet. Decides
        the tier and makes its store."""
        import torch
        from crit_plugins.memory import of
        if self.shape is not None:
            raise ValueError("begin() once, before the first load()")
        self.top = int(top) if top else None
        if decode_rows and top:
            self.decode_routes = int(decode_rows) * int(top)
        self.stored = stored(format, self.code, layers, formats)
        self.device = torch.device(device)
        self.memory = of(self.device)
        self.shape = (int(layers), int(experts), format, int(hidden), int(inter))
        self.bundle_layout = self.stored.layout(hidden, inter, self.gated)
        size = int(self.bundle_layout["bundle_bytes"])
        sizes = self.bundle_layout.get("sizes") or {layer: size for layer in range(int(layers))}
        total = int(experts) * sum(sizes.values())
        margin = int(self._option("reserve_mib")) << 20
        free = self.memory.free(release=True)
        wide = self._padded_inter(format, hidden, inter)
        # A store kept from the engine before this one (the source's kept_bytes) is host memory this one has.
        kept = int(getattr(self.source, "kept_bytes", lambda: 0)())
        # What the host has for the experts: its available memory (and a kept store's), less what the model's own
        # tables will hold there after this (begin(host_bytes)).
        host_bytes = max(0, int(host_bytes))
        host_available = host_available_bytes() + kept
        self.tier = choose_tier(total, free, int(device_bytes), host_available - host_bytes, margin,
                                int(self._option("ram_headroom_mib")) << 20, self._option("tier"))
        self.reasons["tier"] = (f"{total / 1e9:.1f} GB of experts; device free {free / 1e9:.1f} GB with "
                                f"{device_bytes / 1e9:.1f} GB still to come" if free is not None else
                                f"{total / 1e9:.1f} GB of experts") + (
            f"; {host_available / 1e9:.1f} GB of host memory available") + (
            f", {host_bytes / 1e9:.1f} GB of it still to come for the model's tables" if host_bytes else "")
        if kept and self.tier != "ram":   # the kept store is not this engine's: its memory goes first
            getattr(self.source, "drop_kept", lambda: None)()
        if self.tier == "device" and wide != inter:
            padded = self.stored.layout(hidden, wide, self.gated)
            if free is None or int(experts) * int(layers) * int(padded["bundle_bytes"]) + int(device_bytes) + margin <= free:
                self.padded = (int(inter), wide)
                self.shape, self.bundle_layout = (*self.shape[:4], wide), padded
                size = int(padded["bundle_bytes"])
                sizes = {layer: size for layer in range(int(layers))}
                self.reasons["padded"] = (f"experts {inter} wide are stored {wide} wide, with zeros: the FP4 tensor "
                                          "cores take whole blocks of 128")
        if self.tier == "device":
            widths = {layer: sizes[layer] for layer in range(int(layers))}   # each layer's own, no slot's
            if self.placement is not None and free is not None:
                self.placement.plan({"expert_stores": int(experts) * sum(widths.values())}, {"device": free, "host": 0})
            for layer, width in widths.items():
                self.stores[layer] = torch.zeros(int(experts), width, dtype=torch.uint8, device=self.device)
            return self.tier
        path = self._store_path(identity)
        if self.tier == "ram":
            # Kept for the next engine built for the model in this host (the source's open_store kept=): an ablation's
            # variant or Eval's next engine gets the store sealed and skips the loads, as from a complete store file.
            self.store = self.source.open_store(self.bundle_layout, self.store_layers, int(experts),
                                                str(self.device), path=path,
                                                identity=self._identity(identity) if path else None,
                                                kept=self._content(identity) + [store_files.code_digest(self.context)])
            if self.store.kept and self.store.sealed:
                self.reasons["store"] = "kept in host memory from the engine built before this one for the model"
        else:
            if path is None:
                raise ValueError("the disk tier keeps the experts in a file: give expert-offload a store_dir")
            given = int(self._option("host_tier_mib"))
            room = max(0, host_available_bytes() - host_bytes - (int(self._option("ram_headroom_mib")) << 20))
            self.store = FileStore(self.bundle_layout, self.store_layers, experts, path,
                                   host_bytes=room if given < 0 else given << 20, identity=self._identity(identity))
            self.reasons["host_tier"] = (
                f"{self.store.slots} of {self.store.keys} experts kept in host memory between the file and the "
                "device cache, each expert held once" if self.store.retains
                else "no host tier: the OS's page cache holds what was read from the file")
        return self.tier

    def _identity(self, identity):
        if identity is not None:
            return identity
        config = getattr(self.context, "config", None) or {}
        return {"config": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                "model": str(getattr(self.context, "model", ""))}

    def _padded_inter(self, format, hidden, inter):
        """The inter width experts held whole on the device are stored at: wider than the checkpoint's where their
        rows then run on the FP4 tensor cores (speed mode, a kernel and a device that have them)."""
        wide = self.code["grouped_bundles"].padded_inter(format, hidden, inter) if self.speed and self.gated else inter
        if wide == inter or self.device.type != "cuda":
            return inter
        self._load_kernel()
        return wide if getattr(self.kernel, "fp4_available", lambda device=None: False)(self.device) else inter

    def _store_bytes(self, layout):
        """The bytes of a store file of this engine's experts on its tier."""
        if self.tier == "disk":
            return self.store_layers * self.shape[1] * FileStore.pitch_of(int(layout["bundle_bytes"]))
        return expert_store.host_bytes(layout, self.store_layers, self.shape[1])

    def _store_path(self, identity):
        given = self._option("store_path")
        if given:
            disk = self.tier == "disk"
            layout = self.bundle_layout if disk else expert_store.store_layout(self.bundle_layout,
                                                                               getattr(self.source, "csf", None))
            want = (FileStore if disk else expert_store.BundleStore).index(layout, self.store_layers, self.shape[1],
                                                                           self._identity(identity))
            store_files.check_named(Path(given).expanduser(), want, self._store_bytes(layout), self.reasons["tier"])
            return str(Path(given).expanduser())
        parts = self._content(identity) + (["disk tier"] if self.tier == "disk" else [])   # a layout of its own

        def key(parts):
            return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]
        folder = self._option("store_dir")
        if folder:
            Path(folder).expanduser().mkdir(parents=True, exist_ok=True)   # a folder named and not there yet
            return str(Path(folder).expanduser() / f"experts-{key(parts)}.bin")
        # No folder named: the host's cache for files a plugin can build again (context.cache: crit run gives every
        # run one), so the loads after the first reopen the store instead of building it from the checkpoint again.
        cache = getattr(self.context, "cache", None)
        if cache is None:
            return None
        path = Path(cache) / "expert-offload" / f"experts-{key(parts + [store_files.code_digest(self.context)])}.bin"
        kept, self.reasons["store"] = store_files.keep_at(path, self._store_bytes(self.bundle_layout))
        return str(path) if kept else None

    def _content(self, identity):
        """What the store's bundles hold, beside the plugin code that packs them: the checkpoint and the experts'
        geometry and format."""
        layers, experts, format, hidden, inter = self.shape
        parts = [self._identity(identity), layers, experts, format, hidden, inter]
        return parts + self.stored.content()

    @property
    def store_layers(self):
        """The store's layers: the model's, and for GGUF experts the extra layers an outsized layer's pieces take."""
        return int((self.bundle_layout or {}).get("store_layers") or self.shape[0])

    def outsized(self):
        """The layers whose bundles are larger than the slot (GGUF experts in a wider format): kept whole on the
        device at their own size, outside the cache (gguf_experts.layout)."""
        return sorted((self.bundle_layout or {}).get("pieces") or ())

    # -- loads ------------------------------------------------------------------------------------------------------
    def layout(self, format, hidden, inter):
        found = self.stored if self.stored is not None else stored(format, self.code, 0, None)
        return found.layout(hidden, inter, self.gated)

    def pack(self, gate_up, down, format, layer=None):
        if self.padded is not None:
            gate_up, down = self.code["grouped_bundles"].padded(gate_up, down, self.padded[1])
        found = self.stored if self.stored is not None else stored(format, self.code, 0, None)
        return found.pack(gate_up, down, layer, self.bundle_layout, self.gated)

    def read_ahead(self):
        """Starts reading a complete store file into host memory on a thread (BundleStore.read_ahead), for the model to call once its own reads from the drive are done: the store's read
        then runs beside the model's other loads (its matrices onto the device) instead of at open(), and does not
        contend with the model's reads (beside the trunk's read ahead, a warm start took 94 to 170 s instead of 55).
        Returns whether it started."""
        return self.store is not None and bool(self.store.read_ahead())

    @property
    def complete(self):
        """A store file reopened whole, or a kept store an earlier engine sealed: the loads may be skipped (the model
        still calls begin() and open())."""
        return self.store is not None and bool(self.store.complete or self.store.sealed)

    def load(self, layer, expert, gate_up, down, format="bf16"):
        """One expert's stored tensors, as the experts slot's load() takes them: its bundle into the tier's store."""
        if self.shape is None:
            raise ValueError("call begin(layers, experts, format, hidden, inter) before the first load()")
        if format != self._format(layer):
            raise ValueError(f"the experts{f' of layer {layer}' if self.shape[2] == 'mixed' else ''} were begun as "
                             f"{self._format(layer)}, not {format}")
        if self.cache is not None:
            raise ValueError("experts load before open()")
        if format == "nvfp4":   # a layer's experts carry their input scales (W4A4) or none does (W4A16)
            carries = all(isinstance(m, dict) and m.get("input_scale") is not None for m in (gate_up, down))
            if self.a4_layers.setdefault(int(layer), carries) != carries:
                raise ValueError(f"layer {layer}'s nvfp4 experts mix W4A4 and W4A16: each carries its input scales "
                                 "or none does")
        bundle = self.pack(gate_up, down, format, layer)
        if self.tier == "device":
            row = self.stores[int(layer)][int(expert)]
            row.copy_(bundle.to(self.device).view(-1)[:row.numel()])
        elif not self.complete:
            for where, piece in self.stored.pieces(bundle, self.bundle_layout, int(layer)):
                self.store.put(where, int(expert), piece)
        self.loaded += 1
        if not self.loaded % 64:
            self._working("expert store: experts packed", self.loaded, self.shape[0] * self.shape[1])

    def _working(self, what, done=None, total=None):
        """What a long step of the load is doing, for whoever serves the engine (LoadContext.working: crit serve
        prints it, and does not time out a load whose work advances)."""
        report = getattr(self.context, "working", None)
        if callable(report):
            report(what, done, total)

    # -- open: the cache and the CPU tier ---------------------------------------------------------------------------
    def spare_bytes(self, pool_bytes):
        """The spare bytes to make the model's KV pool with, so the cache takes its own slots there and also borrows
        the pool's pages no sequence holds (open(lend=pool)): every byte the device has free past the pool's own
        `pool_bytes` and reserve_mib, whole bundles plus the scratch slot. 0 for the device tier."""
        if self.tier == "device" or self.shape is None:
            return 0
        size = int(self.bundle_layout["bundle_bytes"])
        free = self.memory.free(release=True) - int(pool_bytes)
        slots = min(cache_slots(free, int(self._option("reserve_mib")) << 20, size), self.shape[0] * self.shape[1])
        return (slots + 1) * size if slots > 0 else 0

    def open(self, lend=None):
        """After the model's own pools: the device kernel, and for the ram and disk tiers the cache in every byte left
        (or the spare bytes of `lend`, a KV pool made with spare bytes) and the CPU tier."""
        import torch
        if self.shape is None:
            raise ValueError("begin() and load() the experts before open()")
        if self.part is not None:
            return self
        layers, experts, format, hidden, inter = self.shape
        self._load_kernel()
        self._declared_by_store()
        a4 = set(self.a4_layers.values())   # of the nvfp4 layers
        self.a4 = True in a4
        if self.tier == "device":
            self.misses = "device"
            self.part = self._part(format, hidden, inter)
            return self
        size = int(self.bundle_layout["bundle_bytes"])
        if lend is not None:
            first, end = lend.lendable()["spare"]
            slots = max(1, (end - first) // size - 1)
        else:
            free = self.memory.free(release=True)
            reserve = int(self._option("reserve_mib")) << 20
            slots = min(int(self.settings.get("slots") or 0) or cache_slots(free, reserve, size), layers * experts)
            ceiling = self._max_slots(lend)
            if ceiling <= slots:
                # A cache that keeps its size (it cannot be elastic here, or it holds every expert) cannot give memory
                # back: the pools the model made in elastic ranges (KV sized for the whole context, backed as
                # sequences grow) keep the bytes they may still back. An elastic cache takes them meanwhile and gives
                # them back as the pools ask (the ledger's need); so does one that holds fewer experts for the pools'
                # sake where it can be elastic.
                later = self._pools_unbacked()
                if later:
                    free = max(0, free - later)
                    slots = min(slots, cache_slots(free, reserve, size))
                    if ceiling <= slots:
                        self.reasons["pools"] = (f"{later / GIB:.2f} GiB left free for the model's pools, which "
                                                 "back their pages as sequences grow: this cache keeps its size")
            if self.placement is not None and ceiling <= slots:   # an elastic cache is no allocation: a giver's bytes
                self.placement.plan({"expert_cache": (slots + 1) * size}, {"device": free, "host": 0})
        # Weight-only (W4A16) layers beside W4A4 ones (a draft layer's experts, say): the CPU's order is W4A4, so
        # where the CPU tier may compute misses it never computes theirs. Under recent residency they are the cache's
        # link layers: in the cache with the others, each miss admitted at once from a reserve of the round's victims
        # and copied over the link before it is read (what a decode round routes in a layer: decode_routes). Under
        # another policy beside the CPU tier they stay on the device whole, outside the cache and the tier. Where
        # every miss goes over the link (a file tier, misses pinned to the link) every row is the kernel's tensor
        # arithmetic, which reads each layer as it is stored: they are cached as the others.
        split = ([layer for layer, carries in self.a4_layers.items() if not carries]
                 if format == "nvfp4" and a4 == {True, False} and self._cpu_possible(format) else [])
        self.link_layers = split if self._option("policy") == "recent" else []
        whole = [layer for layer in split if layer not in self.link_layers]
        # GGUF layers stored wider than the slot (outsized) are kept whole too, at their own size: the slot is sized
        # for the rest, and no slot is padded to theirs.
        outsized = self.outsized()
        whole = whole + outsized
        if whole:
            own = self.bundle_layout.get("sizes") or {}
            held = sum(experts * max(size, int(own.get(layer, size))) for layer in whole)
            slots = max(1, slots - -(-held // size) - 1)
        self.store.working = self._working   # the store's seal reads a store file in: it says how far it is
        self.core = self._leave(slots, whole)   # before anything reads the store's region: that seals it
        for layer in whole:
            at = [layer] + list(self.bundle_layout.get("pieces", {}).get(layer, ()))
            rows = torch.empty(experts, len(at) * size, dtype=torch.uint8)
            for i, where in enumerate(at):
                piece = torch.empty(experts, size, dtype=torch.uint8)
                self.store.read([where * experts + e for e in range(experts)], piece)
                rows[:, i * size:(i + 1) * size] = piece
            own = int((self.bundle_layout.get("sizes") or {}).get(layer, size))
            self.resident[layer] = rows[:, :max(own, size)].contiguous().to(self.device)
        if outsized:
            gib = sum(self.resident[layer].numel() for layer in outsized) / GIB
            self.reasons["outsized"] = (f"layers {', '.join(map(str, outsized))} are stored wider than the slot "
                                        f"({size:,} bytes, the size most layers need): kept whole on the device "
                                        f"({gib:.2f} GiB), no slot padded to their size")
        self.slots = slots
        # The link is timed once, here: before the CPU tier exists (its threads take the processor the copies' host
        # side runs on) and before the cache takes the device's memory. Its time sizes the plan (link_us, the miss
        # times), so it is kept like a decision (crit_plugins.decisions): a package that carries its record reads it
        # instead of timing a second of copies and the store's first pages at every start.
        from crit_plugins import decisions
        device_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu"
        self.link_trials = decisions.settle(
            "expert-offload", "link", key={"device": device_name, "bundle_bytes": size},
            measure=lambda: pricing.link_trials(self, size), decide=lambda found: found)
        self.link_us = min(self.link_trials[1:]) if self.link_trials else None
        cpu_ready = self._cpu(format, hidden, inter)
        # Over the link every miss takes a slot, so a plan keeps a layer's experts beside the prompt ring's: a cache
        # with fewer slots serves prompts only with the CPU tier computing the misses, whatever the link's time.
        link_slots = 2 * experts + (1 if self._max_slots(lend) > slots else 0)   # an elastic cache: one more
        small = slots < link_slots
        # What a miss costs each side sizes the plan wherever the CPU tier serves, so its times are kept like a
        # decision too: under the misses decision where the timing chooses the side, as times of their own where it
        # does not.
        times_key = {"device": device_name, "format": format, "hidden": hidden, "inter": inter, "bundle_bytes": size,
                     "workers": self.options["workers"]}

        def timed_misses():
            decisions.settle("expert-offload", "miss_times", key=times_key,
                             measure=lambda: pricing.miss_times(self, layers, experts, hidden, size) or {},
                             decide=lambda found: None)
            row = decisions.settled("expert-offload", "miss_times")
            return row["measurement"] or None, (row["source"] if row["measurement"] else None)
        if cpu_ready and self._option("misses") == "auto" and small and format in MISS_FORMATS:
            self.misses = "cpu"
            self.miss_times, self.miss_source = timed_misses()
            self.reasons["misses_small"] = (
                f"every miss on the CPU tier: the cache's {slots:,} slots hold no prompt ring of a layer's {experts} "
                f"experts beside the {experts} a decode plan keeps when misses go over the link ({link_slots:,} slots)")
        elif cpu_ready and self._option("misses") == "auto":
            # Who computes a miss changes the device rows' arithmetic, so the timed choice is a decision
            # (crit_plugins.decisions): a package that carries its record decides the same in every process.
            self.misses = decisions.settle(
                "expert-offload", "misses", key=times_key,
                measure=lambda: pricing.miss_times(self, layers, experts, hidden, size) or {},
                decide=lambda found: choose_misses(format, True, "auto", found or None))
            row = decisions.settled("expert-offload", "misses")
            self.miss_times, self.miss_source = row["measurement"] or None, row["source"]
        else:
            self.misses = choose_misses(format, cpu_ready, self._option("misses"))
            if self.misses == "cpu":   # pinned to the CPU tier: timed all the same, for a short prompt chunk's misses
                self.miss_times, self.miss_source = timed_misses()
        if self.miss_times:
            times = self.miss_times
            parts = (f" ({times['compute']:.0f} for one more of the layer, {times['handoff']:.0f} once a layer)"
                     if "handoff" in times else "")
            self.reasons["misses"] = (
                f"a missed expert adds {times['cpu']:.0f} us{parts} to its layer on the CPU tier and "
                f"{times['link']:.0f} us over the link here ({self.miss_source}): "
                + ("every miss on the CPU tier; the link copies it into the cache beside the round"
                   if self.misses == "cpu" else "every miss copied over the link"))
        if self.misses == "link" and self.dispatch is not None:
            self.dispatch.close()
            self.dispatch.tier.close()
            self.dispatch = None
        self.part = self._part(format, hidden, inter, declared=self.misses == "cpu")
        # Beside the CPU tier the cache follows the routing (recent, or ranked); over the link every miss is copied
        # on the step's path and the clock picks its slot.
        self.policy = self._option("policy") if self.misses == "cpu" else "clock"
        if self.core and self.policy != "recent":
            raise RuntimeError("the pinned core's experts are held on the device alone and only the recent policy "
                               f"beside the CPU tier keeps them there; here the misses go to the {self.misses} "
                               f"({self.reasons.get('misses', 'no reason given')}): set pinned to 0")
        swaps = int(self._option("swaps"))
        # (the store's layers: an outsized GGUF layer's extra pieces are keys no plan reads)
        if self.misses != "cpu":
            self.link_layers = []   # over the link every layer is cached alike
        reserve = self.link_reserve()
        if self.link_layers:
            bound = (f"the {self.decode_routes:,} routes one decode round makes in a layer (decode rows x top)"
                     if self.decode_routes and self.decode_routes < experts else f"a layer's {experts} experts")
            self.reasons["link_layers"] = (
                f"layers {', '.join(map(str, self.link_layers))} carry no input scales (W4A16) beside W4A4 ones, and "
                f"the CPU tier's integer order is W4A4: they are in the cache, each miss admitted at once from a "
                f"reserve of {reserve:,} slots a round ({bound}) and copied over the link before the layer reads it; "
                "the CPU tier computes the other layers' misses")
        self.cache = expert_cache.ExpertCache(
            self.store_layers, experts, self.bundle_layout, slots, self.device, self.store, lend, policy=self.policy,
            cpu_tier=self.misses == "cpu", record_routes=int(self._option("record_routes")),
            period=int(self._option("swap_period")), max_swaps=swaps, burst_swaps=4 * swaps,
            fill_blocks=int(self._option("fill_blocks")), side_swaps=bool(self._option("side_swaps")),
            rows=int(self._option("round_rows")), max_slots=self._max_slots(lend), owner="expert-offload",
            ring_slots=self.settings.get("ring_slots"),   # 0 in a settings file: a decode-only cache (tests)
            link_layers=self.link_layers, link_slots=reserve,
            victims=self._option("victims") if self.policy == "recent" else "recent")
        self.slots = self.cache.backed_slots()
        if self.cache.geometry is not None:
            kinds = self.cache.geometry.sizes
            self.reasons["slot_sizes"] = (
                f"slots of {len(kinds)} sizes ({', '.join(f'{b:,}' for b in kinds)} bytes) for layers whose experts are "
                f"stored in several: {self.slots:,} slots at the start where slots of one size would be {slots:,}")
        if self._elastic():
            # A giver: the device keeps its headroom and a prompt step's room (crit_plugins.memory's step frames).
            self.memory.give(f"expert-offload:{id(self)}", self._release, self._regrow, rank=COPIES,
                             hungry=lambda: self.cache.backed_slots() < len(self.cache.own))
        if self.core:
            self.cache.pin(self.core)
        profile = self._profile_path(self._option("profile"))
        saved = self._profile_path(self._option("profile_save"))
        start = saved if saved is not None and saved.is_file() else profile
        if start is not None:
            self.cache.warm(self._read_profile(start))
            self.reasons["profile"] = f"cache started from {start.name}"
        return self

    def link_reserve(self):
        """The slots a round keeps for the link layers' misses: the routes one decode round makes in a layer
        (begin()'s decode_rows x top), at most a layer's experts; a layer's experts where begin() was not told. 0
        without link layers."""
        if not self.link_layers:
            return 0
        experts = self.shape[1]
        return min(experts, self.decode_routes or experts)

    def _leave(self, slots, whole=()):
        """Each expert in one place, decided before the store is sealed: the pinned core (the `pinned` share of the
        cache's `slots` at open(), the experts the `profile` option's file ranks hottest; never profile_save's,
        which follows whatever was served last) and the layers kept `whole` on the device are left out of host
        memory, where the store can read them from its file again (leave()). Returns the core's keys, none where
        nothing is pinned (reasons["pinned"] says why)."""
        layers, experts = self.shape[0], self.shape[1]
        size = int(self.bundle_layout["bundle_bytes"])
        share, core, why = float(self._option("pinned")), [], None
        path = self._profile_path(self._option("profile"))
        if share > 0:
            if not 0 < share <= 0.9:
                raise ValueError(f"pinned is a share of the cache's slots up to 0.9, not {share}")
            if self._option("misses") != "cpu" or self._option("policy") != "recent":
                why = ("a pinned core is asked for with misses: cpu and the recent policy (misses: auto times the "
                       "CPU tier on the store, which is sealed by then)")
            elif path is None or not path.is_file():
                why = "no profile names the experts to pin"
            elif not self.store.mapped or self.store.path is None:
                why = "the store has no file to read a pinned expert from: every expert stays in host memory"
            else:
                ranked = self._read_profile(path)
                if not isinstance(ranked, dict):
                    ranked = {"keys": expert_cache.residency_profile_keys(ranked, layers, experts)}
                gone = set(whole)
                room = slots - expert_cache.ring_for(slots, experts, 0, bool(self._option("elastic"))) - 1
                core = [int(k) for k in ranked["keys"]
                        if int(k) // experts not in gone][:max(0, min(int(share * slots), room))]
                if not core:
                    why = f"the cache's {slots:,} slots hold no core beside its prompt ring"
        if core or whole:
            pieces = (self.bundle_layout or {}).get("pieces") or {}
            stored = [where for layer in whole for where in [layer] + list(pieces.get(layer, ()))]
            left = self.store.leave(core + [where * experts + e for where in stored for e in range(experts)])
            if core and not set(core) <= left:
                core, why = [], "the store was sealed before the core was decided: every expert stays in host memory"
        if core:
            why = (f"the {len(core):,} experts {path.name} ranks hottest are held on the device alone, in slots no "
                   f"plan takes: {len(core) * size / 2**30:.1f} GiB of host memory the store does not hold")
        if why:
            self.reasons["pinned"] = why
        return core

    def _declared_by_store(self):
        """A store reopened whole needs no load(): each nvfp4 layer's activations (W4A4 where its bundles carry their
        input scales, else W4A16) are read from its first expert's bundle, as a load() of it would declare them."""
        layers, experts, format, hidden, inter = self.shape
        if not self.complete:
            return
        for layer in range(layers):
            if self._format(layer) == "nvfp4" and layer not in self.a4_layers:
                first = self.store.peek(layer, 0)    # from the file: the store is not sealed by it
                gate_up, down = cpu_bundles.globals_of(first if first is not None else self.store.bundle(layer, 0),
                                                   self.stored.layout_of(self.bundle_layout, layer))
                self.a4_layers[layer] = gate_up > 0 and down > 0

    def _profile_path(self, name):
        if not name:
            return None
        path = Path(name).expanduser()
        if not path.is_absolute() and getattr(self.context, "package", None) is not None:
            path = Path(self.context.package) / path
        return path

    def _read_profile(self, path):
        """The keys a profile names, hottest first: a saved routing profile ({"keys"}), or a residency profile file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") == PROFILE_KIND:
            layers, experts = self.shape[0], self.shape[1]
            if (data.get("layers"), data.get("experts")) != (layers, experts):
                raise ValueError(f"the profile {path} is of {data.get('layers')} x {data.get('experts')} experts, "
                                 f"not {layers} x {experts}")
            return {"keys": data["keys"]}
        return str(path)

    def save_profile(self, path=None):
        """The routing this engine counted, hottest key first (decode routes since open, the resident keys breaking
        ties), written to `path` or the profile_save option: the next open() starts the cache from it."""
        path = Path(path) if path is not None else self._profile_path(self._option("profile_save"))
        if path is None or self.cache is None or not self.cache.directory.route_counts.numel():
            return None
        import torch
        d = self.cache.directory
        counts = d.route_counts[:d.keys].double()
        resident = (d.key_slot[:d.keys] >= 0).double()
        order = torch.argsort(counts * 2 + resident, descending=True, stable=True)
        keys = [int(k) for k, c in zip(order.tolist(), (counts * 2 + resident)[order].tolist()) if c > 0]
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        part.write_text(json.dumps({"kind": PROFILE_KIND, "layers": self.shape[0], "experts": self.shape[1],
                                    "routes": int(d.route_counts[:d.keys].sum()), "keys": keys}), encoding="utf-8")
        os.replace(part, path)
        return path

    def _pools_unbacked(self):
        """The device bytes other plugins' paged elastic ranges (crit_plugins.memory: a KV pool's pages, backed as
        sequences come to hold them) have reserved and not backed yet."""
        return sum(max(0, found.size - found.mapped - getattr(found, "host_mapped", 0))
                   for key, found in self.memory.ranges.items()
                   if getattr(found, "planes", None) and not key.startswith("expert-offload/"))

    def _max_slots(self, lend):
        """The slots an elastic cache reserves address space for (every expert), 0 when it cannot be elastic here
        (a KV pool lends its memory instead, or the driver's virtual memory API is not reachable)."""
        if lend is not None or not self._option("elastic"):
            return 0
        if not self.memory.elastic_ranges:
            self.reasons["elastic"] = "no elastic range here: the cache keeps its size from open()"
            return 0
        return self.shape[0] * self.shape[1]

    # -- the device's memory: the cache is every byte the requests in flight do not need ------------------------------
    def _elastic(self):
        return self.cache is not None and getattr(self.cache, "elastic", None) is not None

    def _release(self, nbytes):
        """The ledger's call (the device memory's need()): give back `nbytes` or more, the coldest experts first.
        Backing goes back by whole granules, so a granule more is asked of the slots."""
        elastic = self.cache.elastic
        before, held = self.cache.backed_slots(), elastic.mapped
        after = self.cache.give(int(nbytes) + elastic.gran)
        self.slots, self.shrinks = after, self.shrinks + (after < before)
        return held - elastic.mapped

    def _regrow(self, room):
        """The ledger's call (the device memory's settle(), which does nothing while the engine loads: reserve_mib
        stays free for what the load still makes; then the device keeps its headroom and a step's room): grow into
        `room` free bytes, never past them (backing comes by
        whole granules, so a granule less is asked for the slots)."""
        elastic = self.cache.elastic
        before, held = self.cache.backed_slots(), elastic.mapped
        self.slots = self.cache.take(int(room) - elastic.gran)
        if self.slots > before and "fill" not in self.reasons:   # the first growth: Core's serve() after the load
            self.reasons["fill"] = (f"{before:,} -> {self.slots:,} slots once the load was over "
                                    f"({room / 2**30:.2f} GiB were free past what the device keeps: the headroom "
                                    f"and a {self.memory.arena / 2**30:.2f} GiB step arena)")
        return elastic.mapped - held

    def end_step(self, prompts_open=False):
        """Core's step frame: the step returned. A prompt step's staged experts go back to the cache once no prompt
        is in flight; while one goes on (prompts_open) the ring and the layer staged in it stay (a span run layer by
        layer takes many steps, and its layer's experts cross the link once), and the ring goes back also when the
        prompt that held it ended without another step (a cancel). The cache grows back once the device says so
        (crit_plugins.memory's end_step, Core's frame after this one)."""
        if self.cache is not None and (self._prompt_open or self.cache.holding):
            self.cache.end_prompt(hold=bool(prompts_open))
        self._prompt_open, self._last_layer = False, None

    def _load_kernel(self):
        if self.kernel is not None or self.device.type != "cuda":
            return
        name = self.stored.kernel
        try:
            from crit_plugins.kernels import load_kernel
            self.kernel, self.kernel_reason = load_kernel(name, folder=self.code["folder"]), None
        except Exception as error:  # noqa: BLE001 - the plugin refuses below, with the reason
            self.kernel, self.kernel_reason = None, str(error).splitlines()[0] if str(error) else type(error).__name__
        if self.kernel is None:
            raise RuntimeError(f"expert-offload runs on crit's {name} kernel, which is not here "
                               f"({self.kernel_reason or 'it does not build on this machine'})")

    def _part(self, format, hidden, inter, declared=False):
        part = self.stored.rows(self)
        part.decode_arithmetic = "declared" if declared else " and ".join(
            sorted({self._tensor(layer) for layer in self._apart()}))
        return part

    def _format(self, layer=None):
        """The format a layer's experts are stored in (None: the engine's)."""
        return self.stored.format_of(layer) if self.stored is not None else self.shape[2]

    def _apart(self):
        """The layers whose rows' arithmetic may differ: every one of experts stored in several formats, else [None]
        (the engine's)."""
        return range(self.shape[0]) if self.shape[2] == "mixed" else [None]

    def scratch(self):
        """Scratch for the rows of a call: the engine's (Core's), which the prompt chunk sizes a server meets grow to
        the largest call's, not a set each, and every other plugin's calls compute in too; else one of its own."""
        found = getattr(self.context, "scratch", None)
        if found is None:
            found = self._scratch = self._scratch or self.memory.scratch("expert-offload")
        return found

    def _cpu_possible(self, format):
        """Whether the CPU tier may compute this engine's misses at all: a format it computes, misses not pinned to
        the link, a store it reads bundles of in place (mapped, in the slot layout)."""
        return (format in MISS_FORMATS and self._option("misses") != "link" and self.store.mapped
                and not self.store.compressed
                and self.activation in self.stored.tier_gates())

    def _cpu(self, format, hidden, inter):
        """Whether the CPU tier and its in-stream join are built here (then self.dispatch holds them)."""
        o = self.options
        if format == "nvfp4" and not self.a4:
            self.reasons["misses"] = "the CPU tier's integer order is W4A4: these nvfp4 experts carry no input scales"
            return False
        if not self._cpu_possible(format):
            self.reasons["misses"] = (
                "the CPU tier computes nvfp4, int4 and GGUF experts" if format not in MISS_FORMATS
                else (f"the CPU tier computes {' and '.join(primitives.computes('cpu'))} blocks, and these are "
                      f"{self.activation}'s") if self.activation not in primitives.computes("cpu")
                else "misses pinned to the link" if self._option("misses") == "link"
                else "a file tier's misses are read on the host" if not self.store.mapped
                else "the store keeps scale components compressed (the expert source's csf_scales), which the CPU "
                     "tier does not read in place")
            if self._option("misses") == "cpu" and self.store.compressed:
                raise ValueError("misses: cpu over a store that keeps its scales compressed (the expert source's "
                                 "csf_scales): the CPU tier reads bundles in place in the slot layout. Leave "
                                 "csf_scales empty, or let the misses go over the link")
            return False
        try:
            tier = self.stored.tier(self)
        except Exception as error:  # noqa: BLE001 - misses over the link, in facts' reasons
            self.reasons["misses"] = f"the native CPU tier does not build: {str(error).splitlines()[0]}"
            return False
        layers, experts = self.shape[0], self.shape[1]
        left = self.store.left   # held on the device alone: never a miss, and not in host memory
        # The layers kept whole on the device (W4A16 beside W4A4) are never the tier's: it computes W4A4 experts, and
        # those layers' bundles carry no input scales.
        served = [layer for layer in range(layers) if layer not in self.resident and layer not in self.link_layers]
        try:
            for layer in served:
                for expert in range(experts):
                    if layer * experts + expert in left:
                        continue
                    tier.add(layer * experts + expert, self.store.bundle(layer, expert))
        except Exception as error:   # an expert the tier does not take: the misses go over the link, with the reason
            tier.close()
            if self._option("misses") == "cpu":
                raise
            self.reasons["misses"] = f"the CPU tier does not take these experts: {str(error).splitlines()[0]}"
            return False
        ext, reason = device_dispatch.extension() if tier.native else (None, None)
        if ext is None and tier.native:
            tier.close()
            self.reasons["misses"] = f"the in-stream join does not build: {reason}"
            return False
        part = self._part(format, hidden, inter, declared=True)
        self.dispatch = device_dispatch.DeviceDispatch(
            self.device, hidden, inter, format, tier, part, ext, experts, set(served),
            max_tokens=int(o["max_tokens"]), prompt_arithmetic=self._asked_arithmetic(),
            owner="expert-offload")
        if not tier.native:
            self.reasons["misses"] = ("every miss on the CPU tier (GGUF experts in torch, gguf-rows' declared order: "
                                      "joined after a synchronization, rounds with it not captured); the link copies "
                                      "it into the cache beside the round")
            return True
        # The CPU tier is ready: open() times a missed expert on it and over the link and takes the sooner
        # (choose_misses), unless misses pins one.
        self.reasons["misses"] = "every miss on the CPU tier; the link copies it into the cache beside the round"
        return True

    def prompts(self):
        """What a prompt costs these experts, from what was measured here: whether a chunk brings its layers'
        experts to the device (stages_prompts()), the link's rate, and a sweep, the bytes and seconds of bringing
        every expert the cache does not hold to the device once. A long chunk run through every layer pays a sweep;
        a span run layer by layer pays one for all its chunks. {} where every expert is on the device."""
        if self.cache is None:
            return {}
        size = int(self.bundle_layout["bundle_bytes"])
        cached = (self.shape[0] - len(self.resident)) * self.shape[1] - len(self.core)
        away = max(0, cached - (self.cache.backed_slots() - len(self.cache.ring_slots) - len(self.core)))
        found = {"staged": self.stages_prompts(), "sweep_bytes": away * size}
        if self._short_on_cpu():
            times = self.miss_times
            found["short"] = ("a short chunk's missed routes on the CPU tier where they cost under "
                              f"{CPU_WINS:g} of their experts' copies: {times.get('compute', times['cpu']):.0f} us "
                              f"a route there, {times['link']:.0f} us a bundle over the link")
            found["short_cpu_routes"] = self.cache.prompt_cpu_routes
        link = self.link_us or (self.miss_times or {}).get("link")
        if link:
            found.update(link_us=round(link, 1), link_gib_s=round(size / link * 1e6 / GIB, 2),
                         sweep_seconds=round(away * link / 1e6, 3))
        return found

    # -- the routed layer -------------------------------------------------------------------------------------------
    def route_ahead(self, layer, ids, rows=None):
        """The routes of a decode layer whose rows the model computes later (experts:ahead): a model that knows a
        layer's routes before the work in front of the layer calls this as soon as it has them, and forward() with the
        same ids afterwards, no other routed layer in between. The layer is planned now and the experts the cache misses
        come over the link beside that work, where forward() alone would wait for them. The same plan in the same order,
        so the same slots and bits. Nothing where no copy is waited for: experts on the device, or misses the CPU tier
        computes (it needs the rows)."""
        self._ahead = None
        if self.part is None:
            self.open()
        layer = int(layer)
        if self.tier == "device" or layer in self.resident or (self.dispatch is not None
                                                               and layer not in self.link_layers):
            return
        slots = self._planned(layer, self._kept(ids), rows, ahead=True)
        self._ahead = (layer, ids, slots, self.cache.directory.withdrawn)

    def _kept(self, routes):
        """Each token's routes (or their weights) the keep_routes option leaves: the router's first ones."""
        keep = int(self.options.get("keep_routes") or 0)
        return routes[:, :keep].contiguous() if keep and routes.dim() == 2 and routes.shape[1] > keep else routes

    def _planned(self, layer, ids, rows, ahead=False):
        """A decode layer's slot table where every miss comes over the link."""
        if self._prompt_open:
            self.end_step(False)   # a prompt step no frame closed: this decode call ends it
        if layer in self.link_layers and self._eager_after_others():
            # A step decodes eagerly, the decoder's layers before the draft layer in one round: their hits and the
            # CPU tier's copies can take every victim the round listed. A captured round plans the draft layer first
            # (the drafter before the verify); eagerly its plan starts a round of its own, with the whole list.
            self.cache.start_round(None)
        return self.cache.plan(layer, ids, rows=rows, ahead=ahead)

    def forward(self, layer, x, ids, weights, rows=None, *, prompt):
        """out [tokens][hidden] FP32: the routed SwiGLU block of each token over its routes. prompt (required, the
        rows' phase, experts:phases): True, a prompt chunk of any length (stages the layer's misses, admits nothing);
        False, decode rows. rows: the batch's row of each token in a captured round (its per-row reads and hits)."""
        if self.part is None:
            self.open()
        layer = int(layer)
        ahead, self._ahead = self._ahead, None
        if ahead is not None and (prompt or ahead[0] != layer or ahead[1].data_ptr() != ids.data_ptr()
                                  or ahead[1].shape != ids.shape
                                  or ahead[3] != self.cache.directory.withdrawn):
            # Planned anew: a step ended before the layer it routed ahead, or the work since took slots of the cache
            # (an elastic cache gives the device's memory back where a first call needs it).
            ahead = None
        # keep_routes is an approximation of the model, asked for: each token's routes past the router's first ones are
        # left out (not renormalized), in every tier and for decode rows and prompt chunks alike, so a row's result
        # stays a function of its own routes and never of what the cache holds.
        ids, weights = self._kept(ids), self._kept(weights)
        if self.tier == "device":
            return self._rows(layer, x, ids, weights, self.stores[layer], None, self._tensor(layer, prompt), prompt)
        if layer in self.resident:
            return self._rows(layer, x, ids, weights, self.resident[layer], None, self._tensor(layer, prompt), prompt)
        if prompt:
            if self._prompt_open and self._last_layer is not None and layer < self._last_layer:
                self.end_step(True)   # the next prompt step began without a frame from Core
            self._prompt_open, self._last_layer = True, layer
            # The device part's rows first: a shape's first call grows the scratch, which takes device memory the
            # cache gives by releasing slots, and the chunk's experts must not be staged in them yet.
            self._a4(layer)
            # A link layer's rows are the kernel's tensor arithmetic, as a layer held whole on the device: the CPU
            # tier's order never computes its experts.
            link = layer in self.link_layers
            arithmetic = self._tensor(layer, True) if link else self._prompt_arithmetic(layer)
            self.part.prepare(ids.shape[0], ids.shape[1], self.shape[1], x.device, arithmetic,
                              **self._items(layer, ids.shape[0], ids.shape[1], self.shape[1], arithmetic))
            if self._short_on_cpu() and not link:
                # A short chunk where the CPU tier computes misses in the rows' own order: its missed routes go
                # where they cost less by what open() measured, the CPU tier or the link.
                # (a chunk's many routes share one way to the host and back: a route costs its computing alone)
                times = self.miss_times
                slots = self.cache.prompt_cpu(layer, ids, times.get("compute", times["cpu"]), times["link"], CPU_WINS)
                if slots is not None:
                    return self.dispatch.forward(layer, x, ids, weights, self.cache.store, slots, prompt=True)
            store, slots = self.cache.prompt(layer, ids)
            return self._rows(layer, x, ids, weights, store, slots, arithmetic, prompt=True)
        if self.dispatch is not None and layer not in self.link_layers:
            if self._prompt_open:
                self.end_step(False)   # as _planned's
            self.part.a4 = True
            decided = (lambda table: self.dispatch.post(layer, x, ids, table))
            slots = self.cache.plan(layer, ids, rows=rows, decided=decided)
            return self.dispatch.forward(layer, x, ids, weights, self.cache.store, slots, prompt=False)
        slots = self._planned(layer, ids, rows) if ahead is None else ahead[2]
        self.cache.land()
        return self._rows(layer, x, ids, weights, self.cache.store, slots, self._tensor(layer))

    def _eager_after_others(self):
        """Whether a decode plan now runs outside a capture after other plans of the cache's round."""
        import torch
        if not self.cache.residency.mid_round():
            return False
        return not (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing())

    def _short_on_cpu(self):
        """Whether a short prompt chunk's misses may go to the CPU tier: it computes decode misses, prompt rows keep
        its order (declared: who computes a route then never changes a bit), and open() timed both ways."""
        return (self.dispatch is not None and self.misses == "cpu" and bool(self.miss_times)
                and self._prompt_arithmetic() == "declared")

    def _asked_arithmetic(self):
        """The prompt_arithmetic option, declared or tensor (fp4-row too: _row_prompts). auto is the faster one that
        keeps the level the engine asks of its prompt rows (crit_plugins.kernels.asks, the configuration's exactness): tensor where it asks
        repeatable or row-exact (the kernel's tensor cores: a row's bits its own at every row count, not the decode
        rows'), declared where it asks exact or declared (the CPU's integer order, the decode rows' bits) and where it
        asks nothing, as before the option had auto."""
        chosen = self._option("prompt_arithmetic")
        if self.stored is not None and self.stored.one_order:
            return "declared"   # its prompt rows are its decode rows' order: the CPU tier's
        if chosen == "auto":
            chosen = "tensor" if self.asked in ("repeatable", "row-exact") else "declared"
        return "tensor" if chosen == "fp4-row" else chosen

    def _prompt_arithmetic(self, layer=None):
        """A prompt chunk's rows: the CPU's order only where the CPU computes decode misses and the option keeps it,
        else the kernel's (_tensor)."""
        chosen = self._asked_arithmetic() if self.misses == "cpu" else "tensor"
        return self._tensor(layer, True) if chosen == "tensor" else chosen

    def _row_prompts(self, layer=None):
        """Whether prompt rows of (the layer's) NVFP4 experts without input scales run fp4-row (W4A4 at each route's own scale on the
        FP4 tensor cores): where prompt_arithmetic names it, crit's kernel has those cores here and hidden and inter are
        multiples of 128. Their bits are then their own, not the decoded route's. Decode rows, bound by their weights'
        bytes, keep tensor."""
        if self._option("prompt_arithmetic") != "fp4-row" or self.kernel is None or self.shape is None:
            return False
        _, _, _, hidden, inter = self.shape
        return (self._format(layer) == "nvfp4" and hidden % 128 == 0 and inter % 128 == 0
                and getattr(self.kernel, "fp4_available", lambda device=None: False)(self.device))

    def _tensor(self, layer=None, prompt=False):
        """The kernel's arithmetic for device rows that are not the CPU tier's order: tensor (BF16 tensor cores), or
        in quality mode speed the experts' own tensor cores where crit's kernel has them on this device and the layer
        takes them, as grouped-experts' arithmetic auto chooses: fp4 for W4A4 NVFP4 experts (their bundles carry
        input scales), fp8 for FP8 ones, hidden and inter multiples of 128. Decode and prompt rows of a layer take
        the same one, so a prompt row keeps the bits of the same route decoded; but a prompt row of an NVFP4 layer
        without input scales takes fp4-row where the option names it (_row_prompts; its bits then its own)."""
        a4 = self.a4_layers.get(layer, self.a4) if layer is not None else self.a4
        if prompt and not a4 and self._row_prompts(layer):
            return "fp4-row"
        if not self.speed or self.kernel is None or self.shape is None:
            return "tensor"
        _, _, _, hidden, inter = self.shape
        format = self._format(layer)
        own = "fp4" if format == "nvfp4" and a4 else "fp8" if format in ("fp8:channel", "fp8:block") else None
        here = own is not None and getattr(self.kernel, own + "_available", lambda device=None: False)(self.device)
        return own if here and hidden % 128 == 0 and inter % 128 == 0 else "tensor"

    def exactness(self):
        """The level its rows keep once open() decided who serves a miss (crit_plugins.exactness; Core compares it
        with the level the configuration asks). Where the CPU computes decode misses every decode row is the CPU's
        integer order (declared) and a prompt row is that order too, or with prompt_arithmetic tensor the kernel's
        tensor arithmetic: the same bits at every row count, not the decode rows' (row-exact). With misses over the
        link, or every expert on the device, every row is the kernel's tensor arithmetic: decode rows row-exact, a
        prompt row the bits of the same route decoded (exact). Before open() its rows are the host form's (run(): the
        reference block a token at a time in Python floats, a prompt token as its decode): row-exact and exact."""
        if self.misses is None:
            return kept(ALONE, ALONE)
        if self.misses == "cpu":
            return kept(DECLARED, DECLARED if self._prompt_arithmetic() == "declared" else ALONE)
        apart = self._row_prompts() and (not self.a4 or False in self.a4_layers.values())   # fp4-row prompt rows
        apart = apart or any(self._half(self._tensor(layer, True)) for layer in self._apart())   # or their routes
        # rounded to BF16
        return kept(ALONE, ALONE._replace(order="the prompt rows'") if apart else ALONE)

    def _items(self, layer, tokens, top, slots, arithmetic):
        """{"items": (width, tile, half)} of a layer's prompt call of FP4 or FP8 rows, as grouped-experts runs it: the items its
        code/prompt_items.py chooses, the route rows in BF16 where the engine's prompt rows may be row-exact. {} for
        the kernel's own."""
        choice = self.code["prompt_items"]
        _, _, format, hidden, inter = self.shape
        if self.stored.one_order or not self.speed:
            return {}
        wide = choice.takes_wide(self.kernel, self.stored.layout_of(self.bundle_layout, layer), hidden, inter, arithmetic)
        chosen, why = choice.choose("auto", tokens, top, slots, hidden, inter, arithmetic, wide, self.device)
        half = self._half(arithmetic)
        if chosen is None:
            return {"items": (None, False, True)} if half else {}
        self.items_chosen[tokens] = {"structure": chosen, "by": why}
        return {"items": (*choice.WIDTHS[chosen], half)}

    def _half(self, arithmetic):
        """Whether prompt rows of `arithmetic` keep their routes in BF16 until the combine."""
        choice = self.code["prompt_items"]
        return self.speed and choice.half_rows(arithmetic, self.asked) and choice.has_half(self.kernel)

    def _rows(self, layer, x, ids, weights, store, slots, arithmetic, prompt=False):
        if slots is None:
            slots = self._identity_slots(store.shape[0])
        self._a4(layer)
        items = self._items(layer, ids.shape[0], ids.shape[1], slots.numel(), arithmetic) if prompt else {}
        y = self.part.route_outputs(layer, x, ids, store, slots, arithmetic, **items)
        return self.part.combine(y, ids, weights)

    def _a4(self, layer):
        """The device part reads `layer` as its experts are stored: W4A4 where its nvfp4 bundles carry input scales."""
        if self._format(layer) == "nvfp4":
            self.part.a4 = self.a4_layers.get(layer, self.a4)
        elif self.shape[2] == "mixed":
            self.part.a4 = False

    def _identity_slots(self, n):
        import torch
        found = getattr(self, "_identity_table", None)
        if found is None or found.numel() != n:
            found = self._identity_table = torch.arange(n, dtype=torch.int32, device=self.device)
        return found

    def stages_prompts(self):
        """Whether a prompt chunk brings its layers' experts to the device (the ram and disk tiers: a long chunk every
        expert of every layer that is not resident, over the link). A model plugin then runs a prompt's spans layer
        by layer, every chunk of a span through one layer before the next layer: the layer's experts are staged once
        for the span (the cache serves the layer's later chunks from what its first staged), where chunk by chunk
        every layer's would cross the link again for each chunk. False for experts that fit on the device, and
        before open()."""
        return self.cache is not None and bool(self.cache.ring_slots)

    # -- rounds -----------------------------------------------------------------------------------------------------
    @property
    def round_counters(self):
        """The round counters its cache adds each row's expert reads and hits to (crit_plugins.rounds.Rounds gives a
        round the counters its parts name); none where every expert is on the device, which counts nothing."""
        return self.cache.round_counters if self.cache is not None else ()

    def start_round(self, view):
        if self.cache is not None:
            self.cache.start_round(view)

    def count_round(self, view):
        if self.cache is not None:
            self.cache.count_round(view)

    def round_problems(self, prompt=False):
        """prompt: the reasons a prompt chunk's rows cannot run inside a captured graph (prompts:experts): a cache
        stages each chunk's missed experts from the host."""
        if self.part is None:
            return ["open() the experts before capturing rounds"]
        if prompt:
            return [] if self.cache is None else [f"the {self.tier} tier stages a prompt chunk's missed experts from the "
                                                  "host"]
        found = self.cache.round_problems() if self.cache is not None else []
        if self.dispatch is not None and not self.dispatch.in_stream:
            found.append("the CPU tier computes these misses in torch on the host: their rows join the device's after "
                         "a synchronization, outside a capture")
        return found

    # -- what serves, and how it runs -------------------------------------------------------------------------------
    def routes(self):
        """The recorded decode routes (record_routes), the trace crit plugins offload --trace replays."""
        return self.cache.routes() if self.cache is not None else []

    def facts(self):
        if self.shape is None:
            return {"expert_offload": {"tier": None}}
        layers, experts, format, hidden, inter = self.shape
        out = {"tier": self.tier, "misses": self.misses, "format": format, "layers": layers, "experts": experts,
               "bundle_bytes": int(self.bundle_layout["bundle_bytes"]), "reasons": dict(self.reasons),
               "prompt_arithmetic": self._prompt_arithmetic() if self.misses is not None else None,
               "decode_arithmetic": getattr(self.part, "decode_arithmetic", None)}
        if format == "mixed":   # {format: the layers stored in it}
            out["formats"] = {name: [layer for layer in range(layers) if self._format(layer) == name]
                              for name in sorted(self.stored.kinds)}
        if self.items_chosen:
            out["prompt_items"] = {str(t): v for t, v in sorted(self.items_chosen.items())}
        if int(self.options.get("keep_routes") or 0):
            out["keep_routes"] = int(self.options["keep_routes"])
            out["reasons"]["keep_routes"] = (f"each token keeps the router's first {out['keep_routes']} routes: an "
                                             "approximation of the model, which the run's drift budget judges")
        if self.cache is not None:
            out.update({"slots": self.slots, "elastic": getattr(self.cache, "elastic", None) is not None,
                        "shrinks": self.shrinks,
                        "policy": self.policy, "settings": bool(self.settings), "prompts": self.prompts()})
        return {"expert_offload": out}

    def telemetry(self):
        out = {"tier": self.tier, "misses": self.misses}
        if self.miss_times:
            out["miss_times_us"] = {k: round(v, 1) for k, v in self.miss_times.items()}
            out["miss_times_from"] = self.miss_source
            if self.miss_trials:
                out["miss_trials_us"] = self.miss_trials
        if self.cache is not None:
            out["expert_cache"] = self.cache.telemetry()
            out["prompts"] = self.prompts()
            if self._elastic():   # the cache's size now and the times it gave memory back, beside what the device
                # keeps free (crit_plugins.memory: the headroom and the step arena)
                steps = self.memory.steps()
                out["elastic"] = {"slots": self.cache.backed_slots(), "shrinks": self.shrinks,
                                  "headroom_bytes": steps["headroom"], "arena_bytes": steps["arena"]}
        if self.store is not None and self.store.left:    # experts in one place: what the host store does not hold
            out["host_store"] = {"left": len(self.store.left), "left_bytes": int(self.store.left_bytes)}
        if self.tier == "disk":   # the host tier's hits, the file's reads
            out["file_store"] = self.store.stats()
        if self.dispatch is not None:
            out["cpu_routes"] = self.dispatch.status()
            out["cpu_tier"] = self.dispatch.tier.stats()
        device = self._device_shares()
        if device is not None:
            out["device"] = device
        out["diagnosis"] = diagnosis(out)
        self.save_trace()
        return {"expert_offload": out}

    def save_trace(self):
        """With trace_path, write the recorded decode routes there: at every telemetry() call and when the engine
        closes, so a serve stopped without its telemetry read (Ctrl+C after a corpus) still leaves its trace."""
        trace = self._option("trace_path")
        if trace and self.cache is not None:
            Path(trace).write_text(json.dumps(self.routes()), encoding="utf-8")

    def _device_shares(self):
        """Who holds the device's memory now, from Core's reading of it (crit_plugins.memory), in bytes: the
        cache's slots, torch's allocator beside them (the model's weights, pools and workspaces; `holders`: the
        three plugins that hold most of it, and `tensors`: its three largest tensors, each by shape, dtype and
        plugin, both by the census Core takes when the load is over), what is free; and a bundle's bytes. None
        without a cache on a device whose memory can be read."""
        report = self.memory.report() if self.cache is not None and self.memory is not None else None
        if report is None:
            return None
        reserved = report["torch"]["reserved"]
        if self._elastic():   # the slots are an elastic range, beside torch's allocator
            cache, model = self.cache.elastic.mapped, reserved
        else:                 # the slots are a torch allocation (the cache's own, or a KV pool's spare bytes)
            cache = int((self.cache.backed_slots() + 1) * self.cache.slot_bytes())
            model = max(0, reserved - cache)
        holders = sorted((report.get("plugins") or {}).items(), key=lambda item: -item[1])[:3]
        return {"total": report["total"], "cache": int(cache), "model": int(model), "free": report["free"],
                "bundle": int(self.cache.slot_bytes()), "holders": [[plugin, int(held)] for plugin, held in holders],
                "tensors": (report.get("tensors") or [])[:3]}

    def close(self):
        for save in (self.save_profile, self.save_trace):
            try:
                save()
            except Exception as error:  # noqa: BLE001 - a profile or trace never keeps the engine from closing; said
                import sys
                print(f"expert-offload: {save.__name__} failed at close ({type(error).__name__}: {error})",
                      file=sys.stderr)
        if self._elastic():
            self.memory.ungive(f"expert-offload:{id(self)}")
        if self.dispatch is not None:
            self.dispatch.close()
            self.dispatch.tier.close()
            self.dispatch = None
        self.part = None
        scratch, self._scratch = self._scratch, None
        if scratch is not None:
            scratch.close()
        if self.cache is not None:
            self.cache.close()
            self.cache = None
        if self.store is not None:
            if self.store.kept:   # its keeper's: it stays for the next engine
                self.store.working = None
            else:
                self.store.close()
            self.store = None
