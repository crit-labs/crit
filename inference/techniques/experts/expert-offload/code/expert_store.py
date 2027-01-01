"""The host store the expert cache fills its slots from (BundleStore): one bundle per (layer, expert) key, in key order,
in host memory a device reads; and the scale encoding a store may keep its bundles in (CSF: csf_encode, csf_layout)."""
import ctypes
import json
import os
from pathlib import Path


BUNDLES = "crit-bundle-store"


# The decode of ModelOpt's CSF scales is Core's (crit_plugins.device): a model plugin that loads a checkpoint's
# compressed scales into plain matrices decodes by the same rule as a store builder here and a fill on the device.
from crit_plugins.device import csf_decode  # noqa: E402,F401
from crit_plugins.host import mapped  # noqa: E402


def csf_stack(parts):
    """The CSF of matrices stacked by rows (a checkpoint's gate and up scales into the bundle's gate_up scales): parts
    [(fixed, exceptions)] of [rows_i][groups] each (rows_i multiples of 16, one group count for all); the fixed slabs
    follow each other and each part's exception positions move by the rows before it."""
    import torch
    fixed, words, row = [], [], 0
    width = parts[0][0].shape[-1]
    groups = (width // 16 - 1) * 2
    for part_fixed, part_words in parts:
        if part_fixed.shape[-1] != width:
            raise ValueError("stacked CSF matrices have one group count")
        slabs = part_fixed.reshape(-1, width).to(torch.uint8)
        fixed.append(slabs)
        if part_words is not None and part_words.numel():
            w = part_words.reshape(-1).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            pos = (w & 0xFFFFFF) + row * groups
            if int(pos.max()) >= 1 << 24:
                raise ValueError("stacked CSF positions pass the 24 bits an exception word holds")
            moved = pos | (w & 0xFF000000)
            words.append((moved - (moved >= 1 << 31).to(torch.int64) * (1 << 32)).to(torch.int32))
        row += slabs.shape[0] * 16
    out = torch.cat(words) if words else torch.zeros(0, dtype=torch.int32)
    return torch.cat(fixed).contiguous(), out


def csf_encode(scales):
    """(fixed, exceptions) of E4M3 scale bytes [rows][groups] in the CSF layout csf_decode reads: each row's base its
    smallest byte, 4-bit codes above it, an exception word for every byte more than 15 above (an encoder for stores
    built from plain scales, and for tests; ModelOpt's encoder chooses its bases its own way)."""
    import torch
    scales = scales.to(torch.uint8).cpu()
    rows, groups = scales.shape
    if rows % 16 or groups % 2:
        raise ValueError("CSF encodes [rows][groups] with rows a multiple of 16 and groups even")
    base = scales.min(1).values
    codes = scales.to(torch.int32) - base.to(torch.int32)[:, None]
    far = codes > 15
    where = far.nonzero()
    words = (where[:, 0] * groups + where[:, 1]) | (scales[far].to(torch.int64) << 24)
    codes = torch.where(far, torch.zeros_like(codes), codes).to(torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).reshape(rows // 16, 16 * (groups // 2))
    fixed = torch.cat([base.reshape(rows // 16, 16), packed], 1).contiguous()
    return fixed, (words - (words >= 1 << 31).to(torch.int64) * (1 << 32)).to(torch.int32)


COPY, CSF = 0, 1    # fill program ops


def _component_bytes(dtype, shape):
    import math
    import torch
    kind = dtype if isinstance(dtype, torch.dtype) else getattr(torch, str(dtype).replace("torch.", ""))
    return math.prod(shape) * torch.empty(0, dtype=kind).element_size()


def csf_layout(layout, scales):
    """The store layout of bundles that keep some scale components CSF-compressed (ModelOpt's encoding: about half
    the bytes of E4M3 scales) and the fill program that rebuilds the slot layout from them.

    layout: the slot layout (the experts plugin's layout(): {"bundle_bytes", "components": {name: (offset, dtype,
    shape)}}); scales: {component name: exception capacity}, each an E4M3 scale matrix [rows][groups] (rows a multiple
    of 16, groups even) stored as its CSF fixed bytes and up to `capacity` exception words (unused words -1). Returns
    {"bundle_bytes": the store bundle's bytes, "slot_bytes", "components": {name: (offset, nbytes)} of the store
    bundle, "program": [[op, src, dst, a, b, c, d, 0]]}: op COPY (src offset, dst offset, bytes) for every other
    component, op CSF (fixed offset, dst offset, rows, groups, exceptions offset, capacity) for each compressed one.
    The device expert cache runs the program in its fill (crit's kernel expert-directory's fill_program, or the torch ops)."""
    parts = sorted(layout["components"].items(), key=lambda item: item[1][0])
    unknown = set(scales) - {name for name, _ in parts}
    if unknown:
        raise ValueError(f"no components {sorted(unknown)} in the layout")
    at, components, program, names = 0, {}, [], []
    for name, (offset, dtype, shape) in parts:
        names.append(name)
        if name in scales:
            rows, groups = shape
            if rows % 16 or groups % 2 or _component_bytes(dtype, shape) != rows * groups:
                raise ValueError(f"{name}: CSF compresses byte scales [rows][groups], rows a multiple of 16")
            fixed = rows * (1 + groups // 2)
            capacity = int(scales[name])
            components[name + ".csf"] = (at, fixed)
            exceptions = at + -(-fixed // 16) * 16
            components[name + ".exceptions"] = (exceptions, 4 * capacity)
            program.append([CSF, at, offset, rows, groups, exceptions, capacity, 0])
            at = exceptions + -(-(4 * capacity) // 16) * 16
        else:
            nbytes = _component_bytes(dtype, shape)
            components[name] = (at, nbytes)
            program.append([COPY, at, offset, nbytes, 0, 0, 0, 0])
            at += -(-nbytes // 16) * 16
    return {"bundle_bytes": max(16, at), "slot_bytes": layout["bundle_bytes"], "components": components,
            "program": program, "names": names, "compressed": sorted(scales)}


def csf_scales(text):
    """An experts:store plugin's csf_scales option -> {component: exception capacity}, or None (no component kept
    compressed): "gate_up_scale:256,down_scale:128" names the slot layout's E4M3 scale components to keep CSF-compressed
    in the store and the exception words each bundle holds for each."""
    found = {}
    for part in (p.strip() for p in str(text).split(",")):
        if not part:
            continue
        name, colon, capacity = part.rpartition(":")
        if not colon or not name or not capacity.strip().isdigit():
            raise ValueError(f"csf_scales: component:capacity pairs, comma-separated, not {part!r}")
        found[name.strip()] = int(capacity)
    return found or None


def store_layout(layout, scales):
    """The layout a store keeps for the experts plugin's slot layout: the slot layout itself, or with scales (the
    csf_scales option's {component: capacity}) csf_layout's, whose fill program the cache runs to rebuild slots."""
    return csf_layout(layout, scales) if scales else dict(layout)


def store_bundle(layout, bundle, compressed=None):
    """The bytes a store keeps for a slot-layout bundle (the experts plugin's pack()): the bundle itself in a plain
    layout, else csf_bundle's. compressed: {component: (fixed, exceptions)}, or a list of such parts stacked by rows
    (a checkpoint's gate and up scales: csf_stack), for components the checkpoint holds CSF-compressed; the others of
    layout["compressed"] are encoded from the bundle's own scale bytes (csf_encode)."""
    import torch
    if "program" not in layout:
        if compressed:
            raise ValueError("the store keeps no compressed scales (its plugin's csf_scales option is empty): put the "
                             "slot-layout bundle alone")
        return bundle
    unknown = set(compressed or ()) - set(layout["compressed"])
    if unknown:
        raise ValueError(f"the store keeps {layout['compressed']} compressed, not {sorted(unknown)}")
    slot = torch.as_tensor(bundle).detach().reshape(-1).cpu() if hasattr(bundle, "detach") else \
        torch.frombuffer(bytearray(bundle), dtype=torch.uint8)
    if slot.numel() != layout["slot_bytes"]:
        raise ValueError(f"a slot-layout bundle is {layout['slot_bytes']} bytes, not {slot.numel()}")
    parts = {}
    for name, (op, _, dst, rows, groups, _, _, _) in zip(layout["names"], layout["program"]):
        if op != CSF:
            continue
        given = (compressed or {}).get(name)
        if given is None:
            parts[name] = csf_encode(slot[dst:dst + rows * groups].view(rows, groups))
        elif isinstance(given, list):
            parts[name] = csf_stack(given)
        else:
            parts[name] = given
    return csf_bundle(slot, layout, parts)


def csf_bundle(slot_bundle, store_layout, compressed):
    """A store bundle (uint8 [store bundle_bytes]) from a slot-layout bundle (the experts plugin's pack(), whose
    compressed scale components are not read: any bytes) and compressed {name: (fixed uint8, exceptions int32)}."""
    import torch
    out = torch.zeros(store_layout["bundle_bytes"], dtype=torch.uint8)
    slot = slot_bundle.detach().reshape(-1).cpu()
    for base, (op, src, dst, a, b, c, d, _) in zip(store_layout["names"], store_layout["program"]):
        if op == COPY:
            out[src:src + a] = slot[dst:dst + a]
            continue
        fixed, exceptions = compressed[base]
        fixed = fixed.reshape(-1).view(torch.uint8).cpu()
        if fixed.numel() != a * (1 + b // 2):
            raise ValueError(f"{base}: CSF fixed bytes of {a} rows x {b} groups expected")
        words = torch.as_tensor(exceptions).reshape(-1).view(torch.int32).cpu() if exceptions is not None else \
            torch.zeros(0, dtype=torch.int32)
        if words.numel() > d:
            raise ValueError(f"{base}: {words.numel()} exceptions, the store holds {d}")
        out[src:src + fixed.numel()] = fixed
        padded = torch.full((d,), -1, dtype=torch.int32)
        padded[:words.numel()] = words
        out[c:c + 4 * d] = padded.view(torch.uint8)
    return out


READ_PIECE = 64 << 20    # a store file is read into memory in direct reads of this many bytes each
READ_BATCH = 32          # and the seal says how far it is after this many of them


class Store:
    """What the cache and expert-offload ask of a store of bundles, one per (layer, expert) key: BundleStore, in host
    memory the device reads, and the disk tier's FileStore. A store says what it can do in these attributes; the
    defaults are a store read on the host alone."""

    mapped = False             # region() is device-readable: plans over it can be captured, the CPU tier reads it
    retains = False            # it takes back the bundles the cache evicts (retain())
    compressed = ()            # the components it keeps in another encoding than the slots'
    kept = False               # its keeper closes it, not the engine
    complete = sealed = False  # every bundle is there: the loads are skipped
    path = None                # its file
    left = frozenset()         # the keys whose bundles the host does not hold (leave())
    left_bytes = 0
    working = None             # the owner's working(what, done, total)

    def put(self, layer, expert, bundle, compressed=None):
        """One expert's bundle in, before the first read."""
        raise NotImplementedError

    def read(self, keys, into, keep=False):
        """The bundles of `keys` into the rows of `into`; keep: the caller does not hold them (a prompt's ring)."""
        raise NotImplementedError

    def region(self):
        """(host tensor, device tensor) over every bundle."""
        raise RuntimeError("a file tier's bundles live in its file: the device cannot read them in place")

    def retain(self, keys, rows):
        """Bundles the cache evicts."""

    def exchange(self, device, kernel):
        """What serves a plan's copies inside the device's stream although the device cannot read every bundle in
        place (file_exchange.Exchange), or None: read() on the host serves them."""

    def leave(self, keys):
        """Bundles the host need not hold; returns the keys it left."""
        return self.left

    def peek(self, layer, expert):
        """One bundle without sealing the store, or None."""

    def read_ahead(self):
        """Starts reading the store in beside the engine's other loads; whether it did."""
        return False

    def stats(self):
        return {}

    def close(self):
        """Its memory and files go."""


def packing(layout, layers, experts):
    """[(first byte, bundle bytes)] of each layer in a store of `layout`: a layer's bundles lie one after another, each of
    the layer's own bytes (the layout's `sizes`, {layer: bytes}, where layers' bundles are smaller than the slot; a
    slot's without them, and for a bundle stored in pieces of a slot each)."""
    slot = int(layout["bundle_bytes"])
    sizes = {int(layer): int(size) for layer, size in (layout.get("sizes") or {}).items()}
    found, at = [], 0
    for layer in range(int(layers)):
        found.append((at, min(slot, sizes.get(layer, slot))))
        at += int(experts) * found[-1][1]
    return found


def host_bytes(layout, layers, experts):
    """The bytes of a BundleStore of `layout`, in host memory and in its file."""
    first, size = packing(layout, layers, experts)[-1]
    return first + int(experts) * size


class BundleStore(Store):
    """Bundles of every (layer, expert) key in host memory a device reads (crit_plugins.device DEVICE_EXTENSIONS
    "experts:store"): key = layer * experts + expert, in key order, as the experts plugin's layout() and pack() define
    them, bundle_bytes each, or the layer's own bytes where the layout gives them (`sizes`: a GGUF's layers in formats
    of their own; spans: each layer's first byte and bundle bytes). Its bytes are anonymous host memory of its own, built by put(), its pages kept in host
    memory from the moment they are written (Core's mapped.lock). With `path` the seal writes the built store to a
    file, once and past the OS's page cache (Core's write_memory), and a complete file with the same layout is not
    built again: the seal reads it into the store's memory, by direct reads at a queue depth (Core's host reads).
    The first region() or address() seals the store: its memory is registered as mapped memory for `device`, and
    from then on put() is refused.

    The file is how the bundles outlast the process, never the memory the device reads. A file's mapping is the
    OS's page cache, which a registration faults in a page at a time and which the OS may drop meanwhile (one that
    returns unused cache to its host does): a 65 GiB store just written, or read in ahead of the registration, came
    off the disk again at 40 MB/s, 27 minutes of a load. Read past the page cache into memory of its own it takes
    20 seconds, at the drive's rate, and a store just built is registered where put() left it. Nor does the file
    pass through the page cache on its way out: a store that fills host memory, written through it bundle by
    bundle, left the host its swap to make room in.

    region() -> (host uint8 tensor over every bundle, CUDA uint8 tensor over its device address); address(layer,
    expert) -> a bundle's device address; read(keys, into) copies bundles into a host or device tensor [n][bundle_bytes],
    zeros past a smaller layer's own.

    leave(keys), before the seal, names bundles the host is not to hold: a device cache keeps them for good (its
    pinned core), so each expert is in one place. A store on a file maps their pages onto a filler (Core's
    mapped.leave_out) and the region stays one range with one device address; read(), bundle() and peek() give such a
    bundle from the file, and the region's bytes there are the filler's, which nothing may read.
    """

    mapped = True    # region() and address() are device-readable (a file tier's are not)

    def __init__(self, layout, layers, experts, device, path=None, identity=None):
        """identity: the checkpoint's identity (a fingerprint: shard names, sizes, header digests) a store file is
        bound to; a file is reopened without puts only when its index names this identity and layout. A path needs
        one; a path another open store maps is refused."""
        if path and identity is None:
            raise ValueError("a bundle store file needs the identity of the checkpoint it holds")
        self.layout = dict(layout)
        self.layout["bundle_bytes"] = int(self.layout["bundle_bytes"])
        self.bundle_bytes = self.layout["bundle_bytes"]
        if self.bundle_bytes < 16 or self.bundle_bytes % 16 or layers < 1 or experts < 1:
            raise ValueError("bundles of a multiple of 16 bytes, layers and experts")
        self.layers, self.experts = int(layers), int(experts)
        self.keys = self.layers * self.experts
        self.spans = packing(self.layout, self.layers, self.experts)
        self.size = host_bytes(self.layout, self.layers, self.experts)
        self.compressed = tuple(self.layout["compressed"]) if "program" in self.layout else ()
        self.device = device
        self.path = Path(path) if path else None
        self._memory = mapped
        self._mapping = None
        self._host = self._device = None
        self._registered = None
        self.working = None        # the owner's working(what, done, total): the seal says how far its read is
        self.left = frozenset()    # keys whose bundles the host does not hold (leave())
        self.left_bytes = 0        # the host bytes that saved
        self._file = None          # the store file's reads (left bundles; peek())
        self._ahead = None         # read_ahead()'s reads and their Future, which the seal waits for
        self.complete = False
        self._index = self.index(self.layout, self.layers, self.experts, identity)
        if self.path is not None:
            _claim(self.path)
        if self.path is not None and self._matches():
            self.complete = True    # its memory is made and read in at the seal (leave() says what stays out first)
            return
        if self.path is not None:
            _unlink(Path(str(self.path) + ".json"))   # an index names complete bytes only: gone before they change
        self._map()

    def _map(self):
        self._mapping = self._memory.map_anonymous(self.size)
        self._memory.lock(self._mapping)

    @staticmethod
    def index(layout, layers, experts, identity):
        """What a complete file's index says (packed: a layer's bundles at their own size; a file from before that held
        each in a slot's bytes, and is built again)."""
        packed = any(size < int(layout["bundle_bytes"]) for _, size in packing(layout, layers, experts))
        return {"kind": BUNDLES, "layers": int(layers), "experts": int(experts), **_jsonable(layout),
                **({"packed": True} if packed else {}), "identity": _jsonable(identity)}

    def _matches(self):
        index = Path(str(self.path) + ".json")
        try:
            return (json.loads(index.read_text(encoding="utf-8")) == self._index
                    and self.path.stat().st_size == self.size)
        except (OSError, ValueError):
            return False

    def key(self, layer, expert):
        if not (0 <= layer < self.layers and 0 <= expert < self.experts):
            raise ValueError(f"expert {expert} of layer {layer} is outside the store")
        return layer * self.experts + expert

    def span(self, key):
        """(first byte, bytes) of one bundle in the store."""
        first, size = self.spans[key // self.experts]
        return first + key % self.experts * size, size

    def put(self, layer, expert, bundle, compressed=None):
        """One expert's bundle in the slot layout (a uint8 tensor on any device, or bytes), kept as store_bundle()
        makes it (compressed: the checkpoint's CSF scales of the store's compressed components, for a store that keeps
        some)."""
        if self._registered is not None or self.complete:
            raise ValueError("the bundle store is sealed (registered for the device, or opened complete): put every "
                             "bundle before the first region() or address()")
        bundle = store_bundle(self.layout, bundle, compressed)
        data = bundle.detach().contiguous().cpu().numpy().tobytes() if hasattr(bundle, "numpy") else bytes(bundle)
        if len(data) != self.bundle_bytes:
            raise ValueError(f"a bundle is {self.bundle_bytes} bytes, not {len(data)}")
        at, size = self.span(self.key(layer, expert))
        ctypes.memmove(self._mapping.address + at, data, size)

    def leave(self, keys):
        """Bundles the host is not to hold (a cache's pinned core, layers kept whole on the device). Before the
        seal, for a store on a file; returns the keys left (none where the store has no file to read them from
        again, or is sealed already: every bundle stays on the host)."""
        if self.path is None or self._registered is not None:
            return self.left
        keys = frozenset(int(key) for key in keys)
        if any(not 0 <= key < self.keys for key in keys):
            raise ValueError("a key to leave is outside the store")
        self.left = self.left | keys
        return self.left

    def _leave_out(self):
        """The left bundles' pages out of the mapping, before it is registered."""
        if self.left:
            self.left_bytes = self._memory.leave_out(self._mapping, self._left_ranges())

    def _left_ranges(self):
        return [(at, at + size) for at, size in map(self.span, self.left)]

    def _reader(self):
        """The store file's reads (Core's host: positioned reads at a queue depth, past the OS's page cache where
        the file system allows: a file read into the store's memory is not held twice, and a bundle the host is not
        to hold does not stay in the cache either)."""
        if self._file is None:
            from crit_plugins.host import current
            self._file = current().reads("expert-offload", self.path, direct=True)
        return self._file

    def _from_file(self, key):
        """One bundle read from the store file (a host tensor of its own)."""
        import torch
        at, size = self.span(key)
        out = torch.empty(size, dtype=torch.uint8)
        self._reader().read([(at, memoryview(out.numpy()))])
        return out

    def peek(self, layer, expert):
        """One bundle's bytes read from the store file, without sealing the store (a copy); None for a store that
        is not a complete file."""
        if self.path is None or not self.complete:
            return None
        return self._from_file(self.key(layer, expert))

    def _read_file(self, reads=None, report=True):
        """A complete store file into the store's memory, the left bundles' whole pages apart (the filler's): direct
        reads of READ_PIECE bytes at a queue depth, each landing where it goes. reads: Core's reads to use (the
        store's own by default); report: whether the owner's working() is told how far it is."""
        left = self._memory.whole_pages(self._left_ranges(), self.size)
        pieces, at = [], 0
        for first, end in left + [(self.size, self.size)]:
            while at < first:   # up to the next left range (or the end), a piece at a time
                n = min(READ_PIECE, first - at)
                pieces.append((at, n))
                at += n
            at = max(at, end)
        reads, address, total, done = reads or self._reader(), self._mapping.address, sum(n for _, n in pieces), 0
        for first in range(0, len(pieces), READ_BATCH):
            batch = pieces[first:first + READ_BATCH]
            reads.read([(start, (ctypes.c_uint8 * n).from_address(address + start)) for start, n in batch])
            done += sum(n for _, n in batch)
            if report and self.working is not None:
                self.working("expert store: read into host memory, MiB", done >> 20, total >> 20)

    def read_ahead(self):
        """Starts reading a complete store file into the store's memory on a thread of the host's, so the read runs beside the
        engine's other loads (a 66 GB store took 12 s of a warm start's 55 on the load's own thread); the seal waits
        for it. Bundles left out later (leave()) are read too and their pages dropped at the seal. Returns whether it
        started: not for a store that is not a complete file, or is sealed or reading already."""
        if self.path is None or not self.complete or self._mapping is not None or self._registered is not None:
            return False
        from crit_plugins.host import current
        self._map()
        # reads of its own, made on the engine's thread (Core's host is the engine's): peek() reads the store's
        # beside it, and the owner's working() is not told from the thread
        host = current()
        reads = host.reads("expert-offload read-ahead", self.path, direct=True)
        reading = host.background("expert-offload", "read-ahead").once(self._read_file, reads, report=False)
        self._ahead = {"reads": reads, "reading": reading}
        return True

    def _seal(self):
        if self._registered is not None:
            return
        ahead, self._ahead = self._ahead, None
        if ahead is not None:   # read_ahead(): the file is (being) read into the mapping
            failure = ahead["reading"].exception()   # waits for it
            ahead["reads"].close()
            if failure is not None:
                raise failure
            self._leave_out()
            self._register()
            return
        if self.path is not None and not self.complete:   # built here: the file a later load reads in
            from crit_plugins.host import write_memory
            report = self.working
            write_memory(self.path, self._mapping.address, self.size, None if report is None else (
                lambda done, total: report("expert store: written to its file, MiB", done >> 20, total >> 20)))
            Path(str(self.path) + ".json").write_text(json.dumps(self._index, indent=1), encoding="utf-8")
            self.complete = True
        stored = self._mapping is None   # a complete file opened without puts: read into memory now
        if stored:
            self._map()
        self._leave_out()                # before the registration, which holds the pages it finds
        if stored:
            self._read_file()
        self._register()

    def _register(self):
        memory = self._memory
        cuda = str(self.device).startswith("cuda")
        address = memory.register(self._mapping.address, self.size) if cuda else None
        self._registered = address if address is not None else 0
        self._host = memory.host_tensor(self._mapping.address, self.size)
        self._device = memory.device_tensor(address, self.size, self.device) if cuda else None

    @property
    def sealed(self):
        """Registered for the device: its bundles are all there and put() is refused (a kept store an earlier engine
        sealed, say)."""
        return self._registered is not None

    def region(self):
        """(host tensor, device tensor) over the whole store; the device tensor is None on a host without CUDA."""
        self._seal()
        return self._host, self._device

    def address(self, layer, expert):
        """The device address of one bundle (the host address without CUDA)."""
        self._seal()
        base = self._registered or self._mapping.address
        return base + self.span(self.key(layer, expert))[0]

    def bundle(self, layer, expert):
        """One bundle's own bytes as a host tensor view (a left bundle: its bytes read from the file)."""
        self._seal()
        key = self.key(layer, expert)
        if key in self.left:
            return self._from_file(key)
        at, size = self.span(key)
        return self._host[at:at + size]

    def read(self, keys, into, keep=False):
        """Bundles of `keys` into `into` ([n][bundle_bytes] uint8, host or device), in order; zeros past a bundle's own
        bytes."""
        self._seal()
        spans = [self.span(int(key)) for key in keys]
        left = [i for i, key in enumerate(keys) if int(key) in self.left]
        if left and not into.is_cuda:   # from the file, all at once, into the caller's rows
            self._reader().read([(spans[i][0], memoryview(into[i, :spans[i][1]].numpy())) for i in left])
        for i, (key, (at, size)) in enumerate(zip(keys, spans)):
            if size < into.shape[1]:
                into[i, size:] = 0
            if int(key) not in self.left:
                into[i, :size].copy_(self._host[at:at + size], non_blocking=into.is_cuda)
            elif into.is_cuda:
                into[i, :size].copy_(self._from_file(int(key)))

    def close(self):
        if self._ahead is not None:
            self._ahead["reading"].exception()   # waits for it: a read that failed has nothing left to serve
            self._ahead["reads"].close()
            self._ahead = None
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._registered:
            self._memory.unregister(self._mapping.address)
        self._registered = None
        self._host = self._device = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        if self.path is not None:
            _release(self.path)
            self.path = None


_OPEN = set()   # store files open in this process


def _claim(path):
    key = str(Path(path).resolve())
    if key in _OPEN:
        raise ValueError(f"{path} is open as another bundle store")
    _OPEN.add(key)


def _release(path):
    _OPEN.discard(str(Path(path).resolve()))


def _unlink(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _jsonable(value):
    """The layout as JSON reads it back (tuples as lists, dtypes as their names)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)
