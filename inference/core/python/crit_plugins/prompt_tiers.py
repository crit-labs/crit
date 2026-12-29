"""The prompt cache's host and disk tiers (PromptTiers): copies of kept sequences in pinned host memory and on disk, so
a prompt that shares a prefix with a sequence the device no longer holds restores its rows instead of prefilling them.

Blocks. A copy is stored as blocks of whole pages: positions [k * block, (k + 1) * block) of a prefix, and a shorter
block where a copy ends inside one. A block is keyed by a hash chain of its tokens (its parent's key and its own
tokens; the first block's parent is the root, a digest of the engine's fingerprint and the pools' storage formats),
so the rows of a block are the same bytes whatever copy made them: a later turn copies only the blocks its last turn
lacked, conversations that share a system prompt share its blocks, and matching a prompt walks its block keys, never
a scan of every copy. Each row pool (a KV pool, the draft layer's rows) gives a block its rows: tier_rows(start,
stop), the pool positions that hold prefix positions [start, stop) (a draft layer's rows sit one behind). A cache
that resumes at marks (state pools, a model's own payload) also keeps stands: the state pools' states and the payload
at one position, keyed by the key of the block that ends there.

Write-behind. When a sequence becomes kept, its blocks (and its places' stands) are copied right away on a low-priority
side stream, off every request's path: each block's rows gathered from the pools' pages into a device staging buffer,
then copied asynchronously into the host arena, block by block. A stand crosses in runs of at most STAGE bytes, so
its staging stays small whatever the states hold. The side stream waits for the device work that wrote
the sequence (an event), and a kept sequence's pages and states no longer change (a fork writes into its own copy of
a shared page). Before the cache closes a kept sequence or a mark's state copy, release() makes the reuse of their
memory wait for the copies still reading it: on the device (the engine's stream waits on the copy's event) where
pages are reused only by work on that stream, on the host where a pool's memory may go elsewhere (an elastic range
gives its backing back, a borrower takes freed pages).

The host arena. One pinned host arena per engine (HostArena), in slabs registered with the driver (cudaHostRegister of
ordinary memory, several times faster than pinned allocations where the driver is slow to give them), grown as copies
need room, up to its budget: a slab at the engine's load (its warm-up measures the link with it), then twice the size
each time a copy finds the slabs full, slabs a thread of its own maps and touches while the copy waits (deferred,
taken up again at a later call while its sequence is kept). Registering is the engine thread's, between its steps: a
CUDA call from another thread during a graph capture breaks the capture, and the driver holds a lock while it
registers memory (for as long as it faults pages in: seconds for a GiB of untouched memory, tens of milliseconds for a
touched slab), which stalls the engine's launches; so a touched slab is registered within PIN_SHARE of the engine
thread's time. The host's memory then holds what the copies hold: an arena pinned whole at the load held 7.5 GiB of a
78 GiB host before a prompt was kept. A block's host copy lives in the arena, least recently used first out once the
arena is at its budget; blocks the host drops are on disk (written behind) or gone.

Restore. A prompt that shares more with the tiers than with the device's kept sequences gets the matched blocks copied
into freshly taken pages: each block from the arena into the staging buffer and scattered into its slots, on a side
stream; the engine's stream waits on its event before the prompt's tail prefills. A block only on disk is read first,
with direct I/O where the OS has it, straight into the arena (it is a host copy again). The prompt's tail is tiny
beside a block copy, so no per-layer pipelining with the tail's prefill.

Restore or recompute. Copying back costs bytes over the bandwidth measured on this machine (the arena's copies to the
device, timed by events; the disk's reads, and its writes until it has read) plus each block's launches; prefilling
costs what the engine's step budget predicts for those positions (prefill, a callable: StepBudget.prefill_seconds).
Where the copy would cost more, the prompt prefills (counted as recomputed): the tiers never make a prompt slower.

Disk. Blocks and stands are written behind to a raw store (checkpoint storage's RawStore interface: put(name, header,
buffer, nbytes) -> names removed, read(name, buffer) -> (header, nbytes), header(name), names(), remove(name)) by a
writer thread from the arena once their copy settled: a small JSON header (the root, its key, its parent, its
tokens, its layout) and the raw bytes, 4 KiB aligned. Copies survive a restart: the next engine with the same root
indexes the store's headers. The store's budget drops the least recently used first.

The tiers never change what a request computes: restored rows and states are the bytes the device held. Every method
but the arena's and the writer's threads runs on the engine's one worker, as the cache's do."""
from collections import OrderedDict
import ctypes
import hashlib
import math
import mmap
import queue
import struct
import threading
import time

BLOCK_TOKENS = 256    # a block's positions (rounded up to a multiple of the pools' pages)
ALIGN = 4096          # every arena region and file extent starts and ends on this boundary (direct I/O's)
PART = 256            # a part's offset within a block (each pool store's rows, each state)
STAGE = 16 << 20      # a stand crosses the link in runs of at most this many bytes: its staging, whatever its size
SLAB = 256 << 20      # the host arena grows by slabs of this many bytes (at most its budget; more for a larger region)
READERS = 4           # threads that read blocks from disk at once
TOUCHERS = 4          # slabs the arena maps and touches at once while the engine loads (page faults scale with them)
AHEAD = 2 * READERS   # the disk reads a restore keeps in flight (its arena regions: a restore streams through them)
PIN_SHARE = 0.02      # the engine thread's time registering arena slabs may take while it serves, at most
PIN_CREDIT = 0.1      # and the most seconds one call of the cache spends on it
COPY_SHARE = 0.02     # a background copy keeps the link busy this share of the time (paced: its chunks with gaps)
MARKS = 4096          # completion marks in pinned host memory a copy's thread writes, a ring
FOLLOW = 0.5          # a new bandwidth measurement's share of the estimate


def _align(nbytes, to=ALIGN):
    return -(-int(nbytes) // to) * to


def _view(address, nbytes):
    """A writable memoryview of host memory at `address`."""
    return memoryview((ctypes.c_char * int(nbytes)).from_address(int(address))).cast("B")


def _pieces(offset, tensor, most):
    """`tensor`, whose bytes lie row-major at `offset` of a stand, as (offset, slice) of at most `most` bytes each
    (one element at least), split along its leading dimensions."""
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes <= most or tensor.numel() <= 1:
        if nbytes:
            yield offset, tensor
        return
    dim = next(d for d, size in enumerate(tensor.shape) if size > 1)
    row = nbytes // tensor.shape[dim]
    rows = max(1, most // row)
    for first in range(0, tensor.shape[dim], rows):
        part = tensor.narrow(dim, first, min(rows, tensor.shape[dim] - first))
        yield from _pieces(offset + first * row, part, most)


def _runs(parts, tensors, most=None):
    """A stand's tensors (its `parts` say where each lies) in runs that cross the link one at a time: (start, stop,
    [(offset, slice)]), the stand's bytes [start, stop) and the slices they are, a run at most `most` bytes (STAGE)."""
    most = most or STAGE
    start, stop, run = 0, 0, []
    for (offset, _, _), tensor in zip(parts, tensors):
        for at, piece in _pieces(offset, tensor, most):
            end = at + piece.numel() * piece.element_size()
            if run and (end - start > most or (at - start) % piece.element_size()):   # a view starts on its dtype
                yield start, stop, run
                run = []
            if not run:
                start = at
            run.append((at, piece))
            stop = end
    if run:
        yield start, stop, run


def _bytes_as(buffer, offset, tensor):
    """The bytes of `buffer` at `offset` seen as `tensor`'s dtype and shape."""
    n = tensor.numel() * tensor.element_size()
    return buffer[offset:offset + n].view(tensor.dtype).view(tensor.shape)


# -- the host arena ----------------------------------------------------------------------------------------------------
class _Slab:
    __slots__ = ("memory", "tensor", "address", "size", "free", "registered")

    def __init__(self, memory, tensor, size, registered):
        self.memory, self.tensor, self.size, self.registered = memory, tensor, int(size), registered
        self.address = tensor.data_ptr()
        self.free = [(0, self.size)]   # (offset, bytes), sorted by offset, coalesced


class Region:
    """`nbytes` of the arena at `offset` of a slab."""
    __slots__ = ("slab", "offset", "nbytes")

    def __init__(self, slab, offset, nbytes):
        self.slab, self.offset, self.nbytes = slab, offset, nbytes

    @property
    def tensor(self):
        return self.slab.tensor[self.offset:self.offset + self.nbytes]

    @property
    def address(self):
        return self.slab.address + self.offset

    def view(self):
        return _view(self.address, self.nbytes)


class HostArena:
    """Host memory for the tiers' copies: `budget` bytes at most, in slabs of SLAB, regions of ALIGN-aligned bytes
    handed out first fit; free(region, event) gives a region back once `event` (a copy still reading or writing it) is
    done. want() grows it: a thread of its own maps slabs and touches their pages, TOUCHERS at once (host work only),
    and where `pinned` the engine's own thread registers touched slabs with the CUDA driver at pin(), between the
    engine's steps: a CUDA call from another thread during a graph capture would break the capture, and the driver
    holds a lock while it registers memory, which would stall the engine's launches at any moment."""

    def __init__(self, budget, pinned=False, slab=SLAB):
        self.budget, self.pinned = max(0, int(budget)), bool(pinned)
        self.slab = max(ALIGN, min(_align(slab), _align(self.budget))) if self.budget else 0
        self.slabs, self.used, self.target = [], 0, 0
        self.exhausted = False             # the host had no more memory for a slab: the arena grows no further
        self.ready = []                    # touched slabs waiting for pin() (pinned arenas)
        self.larger = 0                    # a region larger than a slab that found no room: the next slab holds it
        self.pending = []                  # (event, region): freed once the event is done
        self.register_seconds, self.registered, self.unpinned = 0.0, 0, 0
        self._lock, self._wake, self._closed = threading.RLock(), threading.Event(), False
        self._grown = threading.Condition()
        self._thread = None

    @property
    def allocated(self):
        """The bytes of the slabs in use (registered, where pinned)."""
        return sum(s.size for s in self.slabs)

    @property
    def prepared(self):
        """The bytes of the slabs in use and those touched, waiting for pin()."""
        return self.allocated + sum(size for _, _, size in self.ready)

    def want(self, nbytes):
        """Grow to `nbytes` (within the budget): the arena's thread prepares the slabs."""
        target = min(self.budget, _align(nbytes, self.slab or ALIGN))
        if target <= self.target or self._closed or self.exhausted:
            return
        self.target = target
        if self._thread is None:
            from .host import current
            self._thread = current().background("prompt-tiers", "arena").serve(self._grow)
        self._wake.set()

    def _touch(self, size):
        """A slab of `size` bytes, mapped and (where pinned) touched: (memory, tensor, size), or None where the host
        has no more."""
        import torch
        try:
            memory = mmap.mmap(-1, size)   # page-aligned, its pages taken as they are touched
            tensor = torch.frombuffer(memory, dtype=torch.uint8)
            if self.pinned:
                tensor.fill_(0)   # faulted in here: registering untouched pages holds the driver's lock longer
        except (MemoryError, OSError, RuntimeError):
            return None
        return memory, tensor, size

    def _grow(self):
        # TOUCHERS slabs at once: one thread's page faults reach a fraction of what the host's memory takes
        from .host import current
        with current().background("prompt-tiers", "arena-touch", TOUCHERS) as touch:
            while not self._closed:
                self._wake.wait()
                self._wake.clear()
                while not self._closed and self.prepared < self.target:
                    sizes, planned = [], self.prepared
                    while planned < self.target and len(sizes) < TOUCHERS:
                        sizes.append(min(max(self.slab, self.larger), self.budget - planned))
                        self.larger = 0
                        planned += sizes[-1]
                    made = list(touch.map(self._touch, sizes))
                    for found in made:
                        if found is None:
                            continue
                        with self._lock:
                            if self.pinned:
                                self.ready.append(found)
                            else:
                                self.slabs.append(_Slab(found[0], found[1], found[2], False))
                    with self._grown:
                        self._grown.notify_all()
                    if any(found is None for found in made):
                        self.target, self.exhausted = self.prepared, True   # the host has no more: stop where it is
                        break
                with self._grown:
                    self._grown.notify_all()

    def pin(self, seconds=None):
        """On the engine's thread, between its steps: register touched slabs with the driver, while the time it took
        per byte so far says the next one fits in `seconds` (None: every one ready). Returns the slabs it made usable."""
        import torch
        done, spent = 0, 0.0
        while self.ready:
            size = self.ready[0][2]
            rate = self.register_seconds / self.registered if self.registered else 0.0
            if seconds is not None and (spent + rate * size > seconds or (not rate and done)):
                break   # the next one would not fit (an unknown rate: one at a time, to learn it)
            with self._lock:
                memory, tensor, size = self.ready.pop(0)
            t0 = time.perf_counter()
            registered = False
            try:
                found = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), size, 0)
                registered = int(getattr(found, "value", found)) == 0
            except (AttributeError, RuntimeError, TypeError):
                registered = False
            if not registered:   # a driver without host registration: a pinned allocation instead
                del tensor
                memory.close()
                memory, tensor = None, torch.empty(size, dtype=torch.uint8, pin_memory=True)
                self.unpinned += 1
            took = time.perf_counter() - t0
            spent += took
            self.register_seconds += took
            self.registered += size
            with self._lock:
                self.slabs.append(_Slab(memory, tensor, size, registered))
            done += 1
            if seconds is not None and spent >= seconds:
                break
        return done

    def wait(self):
        """Until the arena prepared what want() asked, and registered it (tests, a measurement that wants it
        settled); on the engine's thread."""
        with self._grown:
            while not self._closed and self.prepared < self.target and self._thread is not None:
                self._grown.wait(0.1)
        self.pin()

    def growing(self):
        """Whether more room is on its way: a slab allocate() asked for is being touched or waits for pin()."""
        return bool(self.ready) or (self.prepared < self.target and not self._closed)

    def allocate(self, nbytes):
        """A region of nbytes (rounded up to ALIGN), or None where no slab has room now: then the arena grows to
        twice its size (by the region at least) within its budget, for a later call."""
        nbytes = _align(nbytes)
        with self._lock:
            self._reclaim()
            for slab in self.slabs:
                for i, (offset, size) in enumerate(slab.free):
                    if size >= nbytes:
                        if size == nbytes:
                            del slab.free[i]
                        else:
                            slab.free[i] = (offset + nbytes, size - nbytes)
                        self.used += nbytes
                        return Region(slab, offset, nbytes)
            if nbytes <= self.budget - self.prepared and self.prepared >= self.target:
                if nbytes > self.slab:
                    self.larger = max(self.larger, nbytes)
                self.want(self.prepared + max(nbytes, self.slab, self.prepared))   # doubled: few rounds
        return None

    def free(self, region, event=None, defer=False):
        """Give `region` back, once `event` is done; `defer`: from a thread other than the engine's, which must not
        ask CUDA about an event (the engine's next allocate() does)."""
        with self._lock:
            if event is not None and (defer or not event.query()):
                self.pending.append((event, region))
                return
            self._free(region)

    def settle(self):
        """Wait for every region a copy still reads, and take them back."""
        with self._lock:
            for event, _ in self.pending:
                event.synchronize()
            self._reclaim()

    def _reclaim(self):
        if self.pending:
            done = [p for p in self.pending if p[0].query()]
            self.pending = [p for p in self.pending if not p[0].query()]
            for _, region in done:
                self._free(region)

    def _free(self, region):
        slab, offset, nbytes = region.slab, region.offset, region.nbytes
        free = slab.free
        i = 0
        while i < len(free) and free[i][0] < offset:
            i += 1
        free.insert(i, (offset, nbytes))
        if i + 1 < len(free) and offset + nbytes == free[i + 1][0]:   # joins the next
            free[i] = (offset, nbytes + free[i + 1][1])
            del free[i + 1]
        if i and free[i - 1][0] + free[i - 1][1] == offset:            # and the one before
            free[i - 1] = (free[i - 1][0], free[i - 1][1] + free[i][1])
            del free[i]
        self.used -= nbytes

    def close(self):
        self._closed = True
        self._wake.set()
        if self._thread is not None:
            self._thread.exception()   # waits for its end
        for event, _ in self.pending:
            event.synchronize()
        self.pending = []
        import torch
        for memory, tensor, _ in self.ready:
            del tensor
            memory.close()
        self.ready = []
        for slab in self.slabs:
            if slab.registered:
                torch.cuda.cudart().cudaHostUnregister(slab.address)
            slab.tensor = None
            if slab.memory is not None:
                try:
                    slab.memory.close()
                except BufferError:   # a view still names it: the process frees it at exit
                    pass
        self.slabs = []
        self.used = 0


# -- the index ---------------------------------------------------------------------------------------------------------
class _Copy:
    """A copy of a block's rows or of a stand: where it is (`region` in the arena, `disk` in the store), the copy
    that is still filling it (`job`), and what reads it (`busy`: a restore's event, `writing`: the writer)."""
    __slots__ = ("key", "nbytes", "region", "disk", "job", "busy", "writing", "read")

    def __init__(self, key, nbytes):
        self.key, self.nbytes = key, int(nbytes)
        self.region, self.disk, self.job, self.busy, self.writing = None, False, None, None, False
        self.read = False   # read back from disk by the restore in flight


class _Block(_Copy):
    __slots__ = ("parent", "start", "tokens")

    def __init__(self, key, parent, start, tokens, nbytes):
        super().__init__(key, nbytes)
        self.parent, self.start, self.tokens = parent, int(start), tuple(tokens)

    @property
    def stop(self):
        return self.start + len(self.tokens)


class _Stand(_Copy):
    """The state pools' states and a model's payload at `position` (the end of the block keyed `key`): `parts`, the
    layout [(offset, shape, dtype)], one a state view of each state pool in order then the payload's tensors;
    `payload`, the payload's structure with its tensors as indexes into the parts past the states; `end`, whether
    it stood at its prompt's end."""
    __slots__ = ("position", "parts", "states", "payload", "end")

    def __init__(self, key, position, parts, states, payload, end, nbytes):
        super().__init__(key, nbytes)
        self.position, self.parts, self.states, self.payload, self.end = position, parts, states, payload, bool(end)


class _Job:
    """Copies the device runs for the tiers on one side stream: `event` once they are done (None on a host
    device), `start` its first event (timing), `nbytes`, `kind` ("spill" or "restore"). A spill's copies are
    submitted by the tiers' copy thread, paced (`work`: its chunks); `submitted` is set once they all are, `urgent`
    has the thread submit the rest at once, `marker` (slot, value) is what the thread's last copy writes into pinned
    host memory, so another thread can see the job done without asking CUDA, `failed` that a chunk raised."""
    __slots__ = ("event", "start", "nbytes", "kind", "copies", "counted", "host_seconds", "blocks", "submitted",
                 "urgent", "work", "marker", "failed", "paced")

    def __init__(self, kind):
        self.event = self.start = None
        self.nbytes, self.kind, self.copies, self.counted = 0, kind, [], False
        self.host_seconds, self.blocks = 0.0, 0
        self.submitted, self.urgent = threading.Event(), threading.Event()
        self.submitted.set()   # a job the engine's thread runs itself is submitted as it is made
        self.work, self.marker, self.failed, self.paced = None, None, False, False

    def done(self):
        """Whether its copies are done: on the engine's thread only (it asks CUDA about an event, which another
        thread must not while the engine captures a graph)."""
        return self.submitted.is_set() and (self.event is None or self.event.query())


def _depth(copy):
    """How deep in its prefix a copy ends."""
    return copy.position if isinstance(copy, _Stand) else copy.stop


def _name(copy):
    """A copy's file name in the disk store."""
    return copy.key.hex() + (".b" if isinstance(copy, _Block) else ".s")


def _key(parent, tokens):
    return hashlib.blake2b(parent + struct.pack(f"<{len(tokens)}q", *tokens), digest_size=16).digest()


def _tensors(value, found):
    """`value` (a payload: tensors in dicts, lists and tuples, and plain values) as a structure whose tensors are
    indexes into `found`, which collects them."""
    if hasattr(value, "detach") and hasattr(value, "device"):
        found.append(value.detach())
        return {"tensor": len(found) - 1, "device": str(value.device)}
    if isinstance(value, dict):
        return {"dict": {k: _tensors(v, found) for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {"list": [_tensors(v, found) for v in value], "tuple": isinstance(value, tuple)}
    return {"value": value}


def _rebuild(value, tensors):
    if "tensor" in value:
        return tensors[value["tensor"]]
    if "dict" in value:
        return {k: _rebuild(v, tensors) for k, v in value["dict"].items()}
    if "list" in value:
        found = [_rebuild(v, tensors) for v in value["list"]]
        return tuple(found) if value["tuple"] else found
    return value["value"]


def _devices(value):
    if "tensor" in value:
        return [value["device"]]
    if "dict" in value:
        return [d for v in value["dict"].values() for d in _devices(v)]
    if "list" in value:
        return [d for v in value["list"] for d in _devices(v)]
    return []


class PromptTiers:
    """The host and disk tiers of a prompt cache (module description). host_bytes: the host arena's budget for host
    copies (0: none; with a disk the arena still holds the copies on their way to and from it, one device's worth);
    disk: a raw store (checkpoint storage's RawStore) or None; fingerprint: the engine's identity of its rows (a
    string, or a callable such as LoadContext.fingerprint, which says None until it knows); prefill: a callable
    (start, stop) -> the seconds prefilling those positions takes (StepBudget.prefill_seconds), or None (restore
    whenever the tiers hold more than the device); block_tokens: a block's positions."""

    def __init__(self, host_bytes=0, disk=None, fingerprint="", prefill=None, block_tokens=BLOCK_TOKENS):
        if int(host_bytes) < 0 or not (callable(fingerprint) or (isinstance(fingerprint, str) and fingerprint)):
            raise ValueError("a non-negative host budget and the engine's fingerprint of its rows (a string, or a "
                             "callable such as LoadContext.fingerprint)")
        if int(block_tokens) < 1:
            raise ValueError("a block holds a position or more")
        self.host_bytes, self.disk, self._fingerprint = int(host_bytes), disk, fingerprint
        self.prefill, self.block_tokens = prefill, int(block_tokens)
        self.pools, self.states, self.identity = [], [], ""
        self.blocks, self.children, self.stands = {}, {}, {}   # key -> _Block; parent -> {key}; key -> _Stand
        self.lru = OrderedDict()   # _name -> _Copy: the copies in host memory, least recently used first (a stand
        #                            and the block that ends where it stands share a key, never a name)
        self.reading = {}          # a source's name (a kept sequence, a mark's state copy) -> the job reading it
        self.deferred = {}         # a kept sequence whose copy found no room or no key yet -> (tokens, places)
        self.jobs = []             # jobs not yet settled
        self.arena, self.device, self._root = None, None, None
        self._marked, self._closed_flag, self._pace_thread, self._beside = 0, False, None, False
        self._stores, self._layouts, self._aranges = None, {}, {}
        # a spill's host seconds: what a chunk's gathers take whatever its blocks, and what each block's copies take
        self.chunk_seconds, self.block_seconds = None, None
        self._lock = threading.RLock()
        self._written = threading.Condition()   # the writer tells it wrote a copy
        self._writes, self._writer, self._readers = None, None, None
        self._indexed = False
        self.measured = None       # the engine's decisions its load measured when the root was keyed
        self.bandwidth = {"host_to_device": None, "device_to_host": None, "disk_read": None, "disk_write": None}
        self.per_block = 0.0       # host seconds a block's launches take (its copy's overhead), measured
        self.counted = {"spilled_blocks": 0, "spilled_stands": 0, "spilled_bytes": 0, "spill_seconds": 0.0,
                        "present_blocks": 0, "no_room": 0, "restored_host": 0, "restored_disk": 0,
                        "restored_bytes_host": 0, "restored_bytes_disk": 0, "restored_tokens": 0,
                        "restore_seconds": 0.0, "disk_read_seconds": 0.0, "recomputed": 0, "waits_device": 0,
                        "waits_host": 0, "wait_seconds": 0.0, "written": 0, "written_bytes": 0,
                        "write_seconds": 0.0, "disk_dropped": 0, "host_dropped": 0, "restore_failed": 0}
        self.failure = None        # the last restore that failed, and why (the prompt prefilled instead)
        self.refused = None        # why the host tier is off although a budget was asked (attach: it holds no block)
        self.off = None            # why the tiers do nothing at all (attach: no host budget left and no disk)

    @classmethod
    def sized(cls, share, disk=None, fingerprint="", **options):
        """Tiers whose host budget is `share` of the host memory Core reports available now
        (crit_plugins.host.memory)."""
        from .host.memory import observe
        available = observe().physical_available or 0
        return cls(int(max(0.0, float(share)) * available), disk, fingerprint, **options)

    @property
    def fingerprint(self):
        """The engine's fingerprint: the string given, or what the callable given says, None while it does not know."""
        if callable(self._fingerprint):
            found = self._fingerprint()
            if found is None:
                return None
            self._fingerprint = str(found)
        return self._fingerprint

    def loaded(self):
        """Whether the requests are the engine's own, the load's first warm requests over (DeviceMemory.serving)."""
        from .memory import of
        return bool(getattr(of(self.device), "serving", True)) if self.device is not None else True

    def serving(self):
        """Whether the tiers copy and restore yet. A callable fingerprint is an engine's (LoadContext.fingerprint): its
        copies are keyed once the engine has settled, with the captures left for after its load, so every engine of one
        package and checkpoint keys them alike, whenever its first request comes. A sequence kept meanwhile is copied
        then (deferred), a warm request's of the load is not. A string: always."""
        return self._root is not None or not callable(self._fingerprint) or (self.loaded() and
                                                                             self.fingerprint is not None)

    @property
    def root(self):
        """Every chain's first parent: a digest of the engine's fingerprint and the pools' storage formats."""
        if self._root is None:
            self._root = self._keyed()
        return self._root

    def _keyed(self):
        """The root, now; and how many of the engine's decisions this load measured (crit_plugins.decisions), which
        the fingerprint covers: a later load that measures them again keys its copies anew and finds none of these (the
        telemetry says so)."""
        from . import decisions
        try:
            self.measured = int(decisions.report().get("measured") or 0)
        except Exception:   # noqa: BLE001 - no engine's record: the process's
            self.measured = None
        return hashlib.blake2b((self.fingerprint + "\0" + self.identity).encode(), digest_size=16).digest()

    # -- the pools -----------------------------------------------------------------------------------------------------
    def attach(self, pools, states):
        """The cache's row pools (tier_rows, tier_stores, tier_slots, tier_take, export_identity) and state pools
        (tier_views, export_identity). ValueError where one lacks them or is a sliding window's ring. Where the host budget
        holds no block, the host tier is off (refused says why), and with no disk either the tiers start nothing (off
        says why)."""
        rows = ("tier_rows", "tier_stores", "tier_slots", "tier_take", "export_identity")
        missing = [type(p).__name__ for p in pools if not all(callable(getattr(p, n, None)) for n in rows)]
        missing += [type(p).__name__ for p in states
                    if not all(callable(getattr(p, n, None)) for n in ("tier_views", "export_identity"))]
        if missing:
            raise ValueError(f"host and disk tiers need every pool to give its rows or states: {missing}")
        ring = [type(p).__name__ for p in pools if getattr(getattr(p, "pool", p), "sliding", 0)]
        if ring:
            raise ValueError(f"host and disk tiers copy prefixes, which a sliding window's ring does not hold: {ring}")
        self.pools, self.states = list(pools), list(states)
        self.identity = "|".join(p.export_identity() for p in self.pools + self.states)
        pages = [int(getattr(getattr(p, "pool", p), "page", 1) or 1) for p in self.pools]
        page = math.lcm(*pages) if pages else 1
        self.block_tokens = _align(self.block_tokens, page)
        if self.host_bytes:
            _, block = self.layout(0, self.block_tokens)
            if self.host_bytes < block:   # a host with little free memory: no arena it could not use
                self.refused = (f"the host tier's budget, {self.host_bytes / 2**20:.1f} MiB of the host memory "
                                f"available at load, holds no block of {block / 2**20:.1f} MiB")
                self.host_bytes = 0
        if not self.host_bytes and self.disk is None:
            # nothing to copy into: no arena pinned, no stream or thread started (the cache then runs without tiers)
            self.off = self.refused or "the host tier's budget is 0 bytes and there is no disk tier"
            return
        self._start()

    def _start(self):
        """Once the pools are known: the device, the arena (growing on its thread to one device's worth of pools while
        the engine loads), the side streams, the disk's writer and readers."""
        if self.arena is not None:
            return
        import torch
        stores = [s for group in self.stores() for s in group]
        device = stores[0].device if stores else torch.device("cpu")
        self.device = device
        self.cuda = device.type == "cuda"
        capacity = sum(int(s.numel()) for s in stores)   # what the pools hold at most: one device's worth
        budget = self.host_bytes if self.host_bytes else (capacity if self.disk is not None else 0)
        self.capacity = capacity
        # where a pool's freed memory may go to work on other streams than the engine's: a release waits on the host
        self.host_reuse = any(callable(getattr(p, "tier_reuse", None)) and p.tier_reuse() == "host"
                              for p in self.pools + self.states)
        self.arena = HostArena(budget, pinned=self.cuda)
        # a slab touched while the engine loads, registered at the cache's first call (its warm-up); more as copies ask
        self.arena.want(self.arena.slab)
        self._tick, self._credit = None, 0.0
        from .host import current
        if self.cuda:
            low, high = torch.cuda.Stream.priority_range()
            # a spill's gathers and copies on one low-priority stream; a restore's copies over the link on one, its
            # scatters on another
            self.spill_stream = torch.cuda.Stream(device, priority=low)
            self.restore_stream = torch.cuda.Stream(device, priority=high)
            self.restore_scatter = torch.cuda.Stream(device, priority=high)
            self._marks_host = torch.zeros(MARKS, dtype=torch.int64).pin_memory()
            self._marks_dev = torch.zeros(MARKS, dtype=torch.int64, device=device)
            self._pacer = queue.Queue()
            self._pace_thread = current().background("prompt-tiers", "copies").serve(self._pace_loop)
        self._staging = {}
        if self.disk is not None:
            self._writes = queue.Queue()
            self._writer = current().background("prompt-tiers", "writer").serve(self._write_loop)
            self._readers = current().readers("prompt-tiers", "reader", READERS)

    def tick(self):
        """At each of the cache's calls (the engine's thread, between its steps): the arena's touched slabs
        registered, the first at the first call (the engine's warm-up as it loads), later ones (the arena grown for
        copies that found it full) within PIN_SHARE of the engine thread's time since the last call, PIN_CREDIT at most
        per call."""
        arena = self.arena
        if self._root is None and self.serving():
            self._root = self._keyed()   # the first call once the engine has settled
        for sequence, (tokens, places) in list(self.deferred.items()):
            self.spill(sequence, tokens, places)   # copies that found no room or no key, while their sequences are kept
        if arena is None or not arena.pinned:
            return
        now = time.perf_counter()
        if self._tick is None:   # the first call: the slab the load touched, before the engine serves
            arena.wait()
            self._probe()
        elif arena.ready:
            self._credit = min(PIN_CREDIT, self._credit + PIN_SHARE * (now - self._tick))
            before = arena.register_seconds
            arena.pin(self._credit)
            self._credit = max(0.0, self._credit - (arena.register_seconds - before))
        self._tick = time.perf_counter()

    def staging(self, kind, nbytes, streams):
        """A device staging buffer, at least nbytes, allocated on the first of `streams` and marked as used by the
        others (torch's allocator then reuses a replaced one only after their work on it)."""
        import torch
        found = self._staging.get(kind)
        if found is None or found.numel() < nbytes:
            with torch.cuda.stream(streams[0]):
                found = torch.empty(_align(nbytes), dtype=torch.uint8, device=self.device)
            for other in streams[1:]:
                found.record_stream(other)
            self._staging[kind] = found
        return found

    # -- layouts -------------------------------------------------------------------------------------------------------
    def stores(self):
        """Each row pool's tier_stores(), asked once (views of the pools' fixed memory)."""
        if self._stores is None:
            self._stores = [pool.tier_stores() for pool in self.pools]
        return self._stores

    def layout(self, start, stop):
        """A block's parts: [(pool, store, rows start, rows, offset, shape [layers, rows, width])] and its bytes. The
        shapes and offsets depend only on each pool's rows of the block, which most blocks share (memoized)."""
        spans = [pool.tier_rows(start, stop) for pool in self.pools]
        counts = tuple(last - first for first, last in spans)
        found = self._layouts.get(counts)
        if found is None:
            shaped, offset = [], 0
            for i, stores in enumerate(self.stores()):
                for j, store in enumerate(stores):
                    shape = (int(store.shape[0]), counts[i], int(store.shape[2]))
                    shaped.append((i, j, counts[i], offset, shape))
                    offset = _align(offset + math.prod(shape), PART)
            found = self._layouts[counts] = (shaped, _align(offset))
        shaped, nbytes = found
        return [(i, j, spans[i][0], count, offset, shape) for i, j, count, offset, shape in shaped], nbytes

    def chain(self, tokens, stop=None):
        """The blocks of a prefix of `tokens` up to `stop` (all of them by default): [(key, parent, start, stop)]."""
        stop = len(tokens) if stop is None else int(stop)
        found, parent, start = [], self.root, 0
        while start < stop:
            end = min(stop, start + self.block_tokens)
            key = _key(parent, tokens[start:end])
            found.append((key, parent, start, end))
            parent, start = key, end
        return found

    # -- spilling ------------------------------------------------------------------------------------------------------
    def spill(self, sequence, tokens, places=None):
        """A kept sequence's copy, behind the request that made it: its rows of `tokens` (a cache that resumes
        anywhere: places None), or for a cache that resumes at marks its rows up to its deepest place and a stand at
        each place: places [(position, [the state pools' source of the states there], payload, end)]."""
        self._start()
        self._settle()
        if not self.serving():
            if self.loaded():
                self.deferred[sequence] = (tokens, places)
            return
        tokens = tuple(tokens)
        if places is None:
            deepest, stands = len(tokens), []
        else:
            places = sorted(places, key=lambda p: p[0])
            if not places:
                return
            deepest, stands = places[-1][0], places
        wanted = OrderedDict()
        for key, parent, start, stop in self.chain(tokens, deepest):
            wanted[key] = (parent, start, stop)
        for position, *_ in stands:   # each place's own block where it ends inside one
            if position % self.block_tokens:
                start = position // self.block_tokens * self.block_tokens
                parent = self.chain(tokens, start)[-1][0] if start else self.root
                wanted.setdefault(_key(parent, tokens[start:position]), (parent, start, position))
        job = _Job("spill")
        t0 = time.perf_counter()
        made, present, short = [], [], False
        with self._lock:
            for key, (parent, start, stop) in wanted.items():
                block = self.blocks.get(key)
                if block is not None and (block.region is not None or block.disk):
                    present.append(block)
                    self.counted["present_blocks"] += 1
                    continue
                parts, nbytes = self.layout(start, stop)
                region = self._room(nbytes)
                if region is None:
                    # the blocks so far are a usable prefix; the rest is copied at a later call while the sequence
                    # is kept (the arena's regions on their way to disk come back as the writer writes them)
                    self.counted["no_room"] += 1
                    self.deferred[sequence] = (tokens, places)
                    short = True
                    break
                if block is None:
                    block = self._add_block(key, parent, start, tokens[start:stop], nbytes)
                block.region = region
                made.append((block, parts))
            stood = []
            if places is not None:
                for position, sources, payload, end in stands:
                    key = self._end_key(tokens, position)
                    if key in self.stands:
                        present.append(self.stands[key])
                        continue
                    views = [pool.tier_views(source) for pool, source in zip(self.states, sources)]
                    found = []
                    shape_of = _tensors(payload, found)
                    flat = [v for group in views for v in group] + found
                    layout, offset = [], 0
                    for v in flat:
                        layout.append((offset, tuple(v.shape), str(v.dtype).replace("torch.", "")))
                        offset = _align(offset + v.numel() * v.element_size(), PART)
                    region = self._room(_align(offset))
                    if region is None:
                        self.counted["no_room"] += 1
                        continue
                    stand = _Stand(key, position, layout, [len(g) for g in views], shape_of, end, _align(offset))
                    stand.region = region
                    self.stands[key] = stand
                    stood.append((stand, flat))
                    for source in sources:
                        if source is not None:
                            self.reading[source] = job
            if not short:
                self.deferred.pop(sequence, None)
            if not made and not stood:
                self._recent(present)
                return
            self.reading[sequence] = job
        stream = self._begin(job, self.spill_stream if self.cuda else None)
        if not self.cuda:
            try:
                self._copy_out(sequence, made, stood, stream, job)
            finally:
                self._end(job, stream)
        else:
            import torch
            job.work = self._copy_out(sequence, made, stood, stream, job)
            job.event = torch.cuda.Event(enable_timing=True)   # recorded after its last chunk
            self._marked += 1
            job.marker = (self._marked % MARKS, self._marked)
            job.submitted.clear()
            job.paced = self._beside
            self.jobs.append(job)
            if job.paced:
                self._pacer.put(job)   # the copy thread runs it, paced
            else:
                self._run(job)         # nothing runs beside it: at once, here
        job.host_seconds, job.blocks = time.perf_counter() - t0, len(made) + len(stood)
        job.copies = [b for b, _ in made] + [s for s, _ in stood]
        self.counted["spilled_blocks"] += len(made)
        self.counted["spilled_stands"] += len(stood)
        self.counted["spilled_bytes"] += job.nbytes
        with self._lock:
            self._recent(present + job.copies)
        if self.disk is not None:   # deepest first: the store drops its least recently written files first
            for copy in sorted(job.copies, key=_depth, reverse=True):
                copy.writing = True
                self._writes.put(copy)

    def _end_key(self, tokens, position):
        return self.chain(tokens, position)[-1][0] if position else self.root

    def _add_block(self, key, parent, start, tokens, nbytes):
        block = _Block(key, parent, start, tokens, nbytes)
        self.blocks[key] = block
        self.children.setdefault(parent, set()).add(key)
        return block

    def _begin(self, job, stream):
        import torch
        if stream is None:
            return None
        main = torch.cuda.current_stream(self.device)
        stream.wait_stream(main)   # the device work that wrote what it copies
        job.start = torch.cuda.Event(enable_timing=True)
        job.start.record(stream)
        return stream

    def _end(self, job, stream):
        import torch
        if stream is not None:
            job.event = torch.cuda.Event(enable_timing=True)
            job.event.record(stream)
        self.jobs.append(job)

    def _index_tensor(self, values, stream):
        import torch
        host = values.to(torch.int64) if isinstance(values, torch.Tensor) else torch.tensor(values, dtype=torch.int64)
        if not self.cuda:
            return host
        host = host.pin_memory()
        with torch.cuda.stream(stream):   # allocated on the stream that reads it
            found = torch.empty(host.numel(), dtype=torch.int64, device=self.device)
            found.copy_(host, non_blocking=True)   # torch's pinned memory, held until this copy is done
        return found

    def _slots(self, sequence, rows, stream):
        """Each row pool's slots of `sequence`'s rows [0, rows[i]) as one device index (one copy a pool and a job)."""
        return {i: self._index_tensor(pool.tier_slots(sequence, 0, rows[i]), stream) if rows[i] else None
                for i, pool in enumerate(self.pools)}

    def _copy_out(self, sequence, made, stood, stream, job):
        """Blocks' rows from the pools' pages, and stands' states, into the arena. On a host device now. On CUDA it
        returns the work as chunks, [(bytes, run)], which the tiers' copy thread runs on the low-priority spill
        stream, paced: consecutive blocks of one layout go in a chunk, one gather a store and chunk (an index over the
        store's layers and the chunk's slots, made here on the device) into a staging buffer, then a copy over the
        link of each block's part of it; a chunk holds as many blocks as the staging the copies had before (two
        blocks) and as make the measured host seconds of a chunk's gathers no more than its blocks' copies take."""
        import torch
        rows = {i: max([first + count for _, parts in made for (pool, _, first, count, _, _) in parts if pool == i],
                       default=0) for i in range(len(self.pools))}
        slots = self._slots(sequence, rows, stream)
        stores = self.stores()
        if not self.cuda:
            for block, parts in made:
                target = block.region.tensor
                for i, j, first, count, offset, shape in parts:
                    out = target[offset:offset + math.prod(shape)].view(shape)
                    torch.index_select(stores[i][j], 1, slots[i][first:first + count], out=out)
                block.job = job
                job.nbytes += block.nbytes
            for stand, flat in stood:
                target = stand.region.tensor
                for (offset, shape, dtype), v in zip(stand.parts, flat):
                    n = v.numel() * v.element_size()
                    target[offset:offset + n].view(v.dtype).view(v.shape).copy_(v.to("cpu"))
                stand.job = job
                job.nbytes += stand.nbytes
            return None
        work = []
        with torch.cuda.stream(stream):   # what the work allocates belongs to the stream that runs it
            for chunk in self._chunks(made):
                work.append(self._prepare_chunk(chunk, slots, stores, stream))
                for block, _ in chunk:
                    block.job = job
                    job.nbytes += block.nbytes
            for stand, flat in stood:
                work.extend(self._prepare_stand(stand, flat, stream))
                stand.job = job
                job.nbytes += stand.nbytes
        return work

    def _prepare_stand(self, stand, flat, stream):
        """A stand's states, a run at a time (_runs) into one staging buffer, then over the link: [(bytes, run)], for
        the copy thread. The runs follow each other on the spill stream, so each finds the buffer free."""
        buffer = self.staging("stand", min(STAGE, stand.nbytes), (stream,))
        target = stand.region.tensor

        def copy(start, stop, pieces):
            def run():
                for at, piece in pieces:
                    _bytes_as(buffer, at - start, piece).copy_(piece)
                target[start:stop].copy_(buffer[:stop - start], non_blocking=True)
            return stop - start, run
        return [copy(*run) for run in _runs(stand.parts, flat)]

    def _chunks(self, made):
        """`made` in chunks: consecutive blocks whose parts have one shape and follow each other's rows, as many as
        a chunk holds (the module's _copy_out)."""
        chunk = []
        for block, parts in made:
            if chunk:
                last = chunk[-1][1]
                fits = len(chunk) < self._chunk_blocks(last) and all(
                    a[5] == b[5] and b[2] == a[2] + a[3] for a, b in zip(last, parts))
                if not fits:
                    yield chunk
                    chunk = []
            chunk.append((block, parts))
        if chunk:
            yield chunk

    def _chunk_blocks(self, parts):
        """How many blocks of these parts a chunk takes: the staging the copies had before (two blocks' bytes) over
        the largest part a block has, and no more than make a chunk's gathers cost the host what its blocks' copies
        do (measured: chunk_seconds over block_seconds)."""
        nbytes = _align(sum(math.prod(p[5]) for p in parts))
        largest = max(math.prod(p[5]) for p in parts)
        most = max(1, 2 * nbytes // max(1, largest))
        if self.chunk_seconds and self.block_seconds:
            most = min(most, max(1, math.ceil(self.chunk_seconds / self.block_seconds)))
        return most

    def _arange(self, layers, slots):
        """[1, layers, 1]: each layer's first slot in a store viewed as [layers * slots, width] (cached)."""
        import torch
        key = (layers, slots)
        found = self._aranges.get(key)
        if found is None:
            found = self._aranges[key] = (torch.arange(layers, dtype=torch.int64, device=self.device)
                                          * slots).view(1, layers, 1)
        return found

    def _prepare_chunk(self, chunk, slots, stores, stream):
        """One chunk, prepared on the engine's thread (its indices, its staging), run by the copy thread: a gather a
        store into staging (the chunk's blocks in order, each its layers, each its rows), then each block's part of
        it to its arena region. Returns (bytes, run)."""
        import torch
        parts = chunk[0][1]
        k = len(chunk)
        largest = max(math.prod(p[5]) for p in parts)
        staging = self.staging("spill", k * largest, (stream,))
        steps = []
        for i, j, first, count, offset, shape in parts:
            if not count:
                continue
            layers, _, width = shape
            store = stores[i][j]
            total = int(store.shape[1])
            index = (self._arange(layers, total) + slots[i][first:first + k * count].view(k, 1, count)).reshape(-1)
            span = layers * count * width
            copies = [(block.region.tensor[offset:offset + span], staging[b * span:(b + 1) * span])
                      for b, (block, _) in enumerate(chunk)]
            steps.append((store.view(layers * total, width), index,
                          staging[:k * span].view(k * layers * count, width), copies))

        def run():
            t0 = time.perf_counter()
            moved = 0.0
            for source, index, out, copies in steps:
                torch.index_select(source, 0, index, out=out)
                t1 = time.perf_counter()
                for target, part in copies:
                    target.copy_(part, non_blocking=True)
                moved += time.perf_counter() - t1
            whole = time.perf_counter() - t0
            per_block, fixed = moved / k, max(0.0, whole - moved)
            self.block_seconds = per_block if self.block_seconds is None else \
                self.block_seconds + FOLLOW * (per_block - self.block_seconds)
            self.chunk_seconds = fixed if self.chunk_seconds is None else \
                self.chunk_seconds + FOLLOW * (fixed - self.chunk_seconds)
        return sum(block.nbytes for block, _ in chunk), run

    # -- the copy thread -----------------------------------------------------------------------------------------------
    def _pace_loop(self):
        """The tiers' copy thread: each spill's chunks on the spill stream, one at a time; a copy made while requests
        run beside it (`paced`) rests after each chunk for a gap that keeps the link busy COPY_SHARE of the time (the
        chunk's bytes over the bandwidth measured here): a copy over the link holds up the device's other copies (a
        decoding stream's) while it runs, so a background copy runs as a trickle; `urgent` has it submit the rest at
        once. It launches and records only: asking CUDA about
        an event, or waiting on one, from a thread beside one that captures a graph breaks the capture."""
        while True:
            job = self._pacer.get()
            if job is None:
                return
            self._run(job)

    def _run(self, job):
        """A spill's chunks on the spill stream (with a paced job's gaps), then its event and its mark."""
        import torch
        try:
            for nbytes, run in job.work:
                with torch.cuda.stream(self.spill_stream):
                    run()
                if job.paced and not job.urgent.is_set():
                    job.urgent.wait(self._gap(nbytes))
        except Exception:   # noqa: BLE001 - its copies are dropped as the engine's thread settles the job
            job.failed = True
        finally:
            with torch.cuda.stream(self.spill_stream):
                job.event.record(self.spill_stream)
                slot, value = job.marker
                self._marks_dev[slot].fill_(value)
                self._marks_host[slot:slot + 1].copy_(self._marks_dev[slot:slot + 1], non_blocking=True)
            job.work = None
            job.submitted.set()

    def _gap(self, nbytes):
        """The seconds a paced copy rests after a chunk of `nbytes`: its time over the link, measured here, times
        (1 / COPY_SHARE - 1)."""
        rate = self.bandwidth["device_to_host"] or self.bandwidth["host_to_device"]
        return 0.0 if not rate else nbytes / rate * (1.0 / COPY_SHARE - 1.0)

    def _probe(self):
        """The link's device-to-host bandwidth, measured once before the first copy (the engine's thread, at its
        warm-up): a copy of a staging buffer's worth into the arena, timed by events."""
        import torch
        if not self.cuda or self.bandwidth["device_to_host"]:
            return
        nbytes = min(64 << 20, self.arena.budget)
        region = self.arena.allocate(nbytes) if nbytes else None
        if region is None:
            return
        source = torch.empty(region.nbytes, dtype=torch.uint8, device=self.device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.spill_stream):
            region.tensor.copy_(source, non_blocking=True)   # a first copy, unmeasured
            start.record(self.spill_stream)
            region.tensor.copy_(source, non_blocking=True)
            end.record(self.spill_stream)
        end.synchronize()
        self._measure("device_to_host", region.nbytes, start.elapsed_time(end) / 1e3)
        self.arena.free(region)
        del source

    def _room(self, nbytes):
        """An arena region of nbytes, the least recently used host copies dropped for it (those already on disk,
        or with no disk; never one a copy, a restore or the writer still uses) once the arena is at its budget; None
        while it grows for it (the copy is taken up at a later call)."""
        if self.arena is None or not self.arena.budget:
            return None
        found = self.arena.allocate(nbytes)
        if found is None and self.arena.growing():
            return None
        while found is None:
            with self._lock:   # the disk writer drops copies too
                victim = next((c for c in self.lru.values() if self._droppable(c)), None)
                if victim is None:
                    return None
                self._drop_host(victim)
            found = self.arena.allocate(nbytes)
        return found

    def _droppable(self, copy):
        return (not copy.writing and (copy.job is None or copy.job.done())
                and (copy.busy is None or copy.busy.query()))

    def _drop_host(self, copy, defer=False):
        with self._lock:   # from the engine's thread and the disk writer's: a region given back once
            self.lru.pop(_name(copy), None)
            if copy.region is not None:
                self.arena.free(copy.region, copy.busy, defer=defer)
                copy.region = None
            self.counted["host_dropped"] += 1
            if not copy.disk:
                self._forget(copy)

    def _forget(self, copy):
        if isinstance(copy, _Block):
            if self.blocks.pop(copy.key, None) is not None:
                kids = self.children.get(copy.parent)
                if kids is not None:
                    kids.discard(copy.key)
                    if not kids:
                        del self.children[copy.parent]
        else:
            self.stands.pop(copy.key, None)

    def _recent(self, copies):
        """`copies` (of one prefix) the most recently used, its deepest first, in host memory and on disk, so that
        either drops a prefix from its end and what stays of it is still a prefix to restore."""
        touch = getattr(self.disk, "touch", None)
        for copy in sorted(copies, key=_depth, reverse=True):
            if copy.region is not None:
                self.lru[_name(copy)] = copy
                self.lru.move_to_end(_name(copy))
            if copy.disk and callable(touch):
                touch(_name(copy))

    # -- the device's memory -------------------------------------------------------------------------------------------
    def release(self, name):
        """`name` (a kept sequence, a mark's state copy) is about to close: what reuses its memory waits for the
        copies still reading it, on the engine's stream, or here where a pool's freed memory may go to work on other
        streams (host_reuse)."""
        self.deferred.pop(name, None)
        for sequence in [k for k, (_, places) in self.deferred.items()
                         if places and any(name in sources for _, sources, _, _ in places)]:
            del self.deferred[sequence]   # a mark it would copy closes: its copy stops where it is
        job = self.reading.pop(name, None)
        if job is None:
            return
        t0 = time.perf_counter()
        self._hurry(job)   # a paced copy: the rest of it now, the engine waits for it below
        if job.done():
            return
        import torch
        self.host_reuse = self.host_reuse or any(callable(getattr(p, "tier_reuse", None)) and p.tier_reuse() == "host"
                                                 for p in self.pools + self.states)
        if self.host_reuse:
            job.event.synchronize()
            self.counted["waits_host"] += 1
        else:
            torch.cuda.current_stream(self.device).wait_event(job.event)
            self.counted["waits_device"] += 1
        self.counted["wait_seconds"] += time.perf_counter() - t0

    def _settle(self):
        """Jobs whose copies are done: timed, their bandwidth measured, their copies settled."""
        if not self.jobs:
            return
        left = []
        for job in self.jobs:
            if not job.done():
                left.append(job)
                continue
            seconds = job.start.elapsed_time(job.event) / 1e3 if job.event is not None else 0.0
            if job.failed:
                for copy in job.copies:
                    copy.job = None
                    self._drop_host(copy)
                    self._forget(copy)
                continue
            if job.kind == "spill":
                self.counted["spill_seconds"] += seconds
                for copy in job.copies:
                    if copy.job is job:
                        copy.job = None
                if job.marker is None:   # a paced copy's time is mostly its gaps: the probe measured the link
                    self._measure("device_to_host", job.nbytes, seconds)
            else:
                self.counted["restore_seconds"] += seconds
                self._measure("host_to_device", job.nbytes, seconds)
            if job.blocks:
                self.per_block += FOLLOW * (job.host_seconds / job.blocks - self.per_block)
        self.jobs = left
        for name in [n for n, job in self.reading.items() if job.done()]:
            del self.reading[name]

    def _measure(self, kind, nbytes, seconds):
        if seconds <= 0 or nbytes <= 0:
            return
        rate = nbytes / seconds
        known = self.bandwidth[kind]
        self.bandwidth[kind] = rate if known is None else known + FOLLOW * (rate - known)

    # -- matching ------------------------------------------------------------------------------------------------------
    def match(self, prompt, least, at_marks):
        """What the tiers hold of `prompt` deeper than `least` positions (never its last token): {"length", "blocks":
        [(block, positions used)], "stand", "host_bytes", "disk_bytes"}, or None. A cache that resumes anywhere
        resumes at the longest prefix the blocks share with the prompt (within a block too); one at marks at its
        deepest stand within it."""
        if self.arena is None and self.disk is None:
            return None
        self._start()
        self._settle()
        if not self.serving():
            return None
        if not self._indexed:
            self._indexed = True
            self.index()
        limit = len(prompt) - 1
        if limit < least:
            return None
        with self._lock:
            path, parent, start = [], self.root, 0
            best = None
            while start < limit:
                kids = self.children.get(parent, ())
                full = _key(parent, prompt[start:start + self.block_tokens]) if start + self.block_tokens <= limit \
                    else None
                if full is not None and full in self.blocks:
                    block = self.blocks[full]
                    path.append((block, len(block.tokens)))
                    if at_marks and full in self.stands:
                        best = (list(path), self.stands[full])
                    parent, start = full, block.stop
                    continue
                # the deepest of the other children this prompt still shares
                tail = None
                for key in kids:
                    block = self.blocks.get(key)
                    if block is None:
                        continue
                    common = _shared(block.tokens, prompt[start:limit])
                    if at_marks:
                        if common == len(block.tokens) and key in self.stands and (
                                tail is None or common > tail[1]):
                            tail = (block, common)
                    elif common and (tail is None or common > tail[1]):
                        tail = (block, common)
                if tail is not None:
                    path.append(tail)
                    if at_marks:
                        best = (list(path), self.stands[tail[0].key])
                break
            if at_marks:
                if best is None:
                    return None
                path, stand = best
            else:
                stand = None
            length = sum(used for _, used in path)
            if not path or length < least:
                return None
            host = sum(b.nbytes for b, _ in path if b.region is not None)
            disk = sum(b.nbytes for b, _ in path if b.region is None)
            if stand is not None:
                host += stand.nbytes if stand.region is not None else 0
                disk += stand.nbytes if stand.region is None else 0
            return {"length": length, "blocks": path, "stand": stand, "host_bytes": host, "disk_bytes": disk}

    def worth(self, plan, frontier):
        """Whether restoring `plan` beats prefilling its positions past `frontier` (what the device gives already):
        its bytes over the bandwidths measured here and its blocks' launches, against the step budget's prediction.
        True where nothing predicts either."""
        if self.prefill is None:
            return True
        recompute = self.prefill(frontier, plan["length"])
        if recompute is None:
            return True
        h2d = self.bandwidth["host_to_device"] or self.bandwidth["device_to_host"]   # one link, both ways
        disk = self.bandwidth["disk_read"] or self.bandwidth["disk_write"]
        if h2d is None:
            return True
        copy = (plan["host_bytes"] + plan["disk_bytes"]) / h2d + len(plan["blocks"]) * self.per_block
        if plan["disk_bytes"]:
            if disk is None:
                return True
            copy += plan["disk_bytes"] / disk
        if copy < recompute:
            return True
        self.counted["recomputed"] += 1
        return False

    # -- restoring -----------------------------------------------------------------------------------------------------
    def restore(self, sequence, plan):
        """Opened, empty `sequence` of every row pool takes the plan's rows, and the state pools (opened) its stand's
        states; the engine's stream waits on the copies. Returns (payload, end) of the stand, or (None, False)."""
        missing = [c.nbytes for c, _ in plan["blocks"] if c.region is None]
        if plan["stand"] is not None and plan["stand"].region is None:
            missing.append(plan["stand"].nbytes)
        if missing and not self.host_bytes and self._writes is not None:
            # no host tier: the arena only carries copies to disk, and the ones still on their way may leave no
            # region large enough for this restore's reads (a stand needs one run of its whole size): it waits,
            # before it takes the tiers, until the writer gave back room for its first reads
            t0 = time.perf_counter()
            if self._wait_room(sorted(missing, reverse=True)[:AHEAD]):
                self.counted["wait_seconds"] += time.perf_counter() - t0
                self.counted["waits_host"] += 1
        with self._lock:
            return self._restore(sequence, plan)

    def _restore(self, sequence, plan):
        import torch
        length, blocks, stand = plan["length"], plan["blocks"], plan["stand"]
        every = [b for b, _ in blocks] + ([stand] if stand is not None else [])
        if any(c.region is None and not c.disk for c in every):
            raise ValueError("a copy the plan named is gone")
        for copy in every:   # none of them leaves the host while this restore reads it
            copy.busy = _HELD
            if copy.job is not None:
                self._hurry(copy.job)   # a copy still being made: the rest of it now
        t0 = time.perf_counter()
        reads = _Reads(self, [c for c in every if c.region is None])
        job = _Job("restore")
        stream = self._begin(job, self.restore_stream if self.cuda else None)
        payload = None
        try:
            rows = {}
            for i, pool in enumerate(self.pools):
                rows[i] = pool.tier_rows(0, length)[1]
                pool.tier_take(sequence, rows[i])
            payload = self._copy_in(sequence, blocks, stand, reads, stream, job, rows)
        except BaseException:
            for copy in every:
                if copy.busy is _HELD:
                    copy.busy = None
            reads.abandon()
            raise
        finally:
            self._end(job, self.restore_scatter if self.cuda else None)
        if stream is not None:
            torch.cuda.current_stream(self.device).wait_event(job.event)
        for copy in every:
            copy.busy = job.event
        self._recent([c for c in every if c.region is not None])
        job.host_seconds, job.blocks = time.perf_counter() - t0 - reads.waited, len(blocks)
        disk = plan["disk_bytes"] > 0
        self.counted["restored_disk" if disk else "restored_host"] += 1
        self.counted["restored_bytes_host"] += plan["host_bytes"]
        self.counted["restored_bytes_disk"] += plan["disk_bytes"]
        self.counted["restored_tokens"] += length
        return (payload, stand.end) if stand is not None else (None, False)

    def failed(self, error):
        """A restore failed (a copy gone between match and restore, no room to read one back): the cache prefilled
        the prompt instead."""
        self.counted["restore_failed"] += 1
        self.failure = f"{type(error).__name__}: {error}"

    def _copy_in(self, sequence, blocks, stand, reads, stream, job, rows):
        """The plan's blocks into the sequence's slots (each block's first `used` positions) and its stand into the
        state pools' views and new payload tensors: on CUDA through two staging buffers and two streams, the copies
        from the host on `stream` and the scatters on the second one. Returns the stand's payload, or None."""
        import torch
        slots = self._slots(sequence, rows, self.restore_scatter if self.cuda else None)
        most = max([b.nbytes for b, _ in blocks] + ([min(STAGE, stand.nbytes)] if stand is not None else []), default=0)
        pipe = _Pipe(self, "restore", stream, self.restore_scatter, most) if self.cuda else None

        def take(copy):
            """The copy is in the arena, its bytes there once the restore stream's next work runs."""
            reads.take(copy)
            if pipe and copy.job is not None and not copy.job.done():
                stream.wait_event(copy.job.event)   # its spill is still filling it

        def load(copy, start, stop):
            """Bytes [start, stop) of the copy in a staging buffer (on CUDA), from the arena (on a host device the
            arena's region itself)."""
            source = copy.region.tensor[start:stop]
            if not pipe:
                return source
            buffer = pipe.stage()
            with torch.cuda.stream(stream):
                buffer[:stop - start].copy_(source, non_blocking=True)
            pipe.handoff()
            return buffer

        def finish():
            if pipe:
                pipe.release()

        for block, used in blocks:
            take(block)
            source = load(block, 0, block.nbytes)
            parts, _ = self.layout(block.start, block.stop)
            with torch.cuda.stream(pipe.second) if pipe else _nothing():
                for i, j, first, count, offset, shape in parts:
                    n = self.pools[i].tier_rows(block.start, block.start + used)[1] - first
                    if n <= 0:
                        continue
                    store = self.pools[i].tier_stores()[j]
                    rows_of = source[offset:offset + math.prod(shape)].view(shape)[:, :n]
                    store.index_copy_(1, slots[i][first:first + n], rows_of)
            finish()
            reads.done(block, stream if pipe else None)
            job.nbytes += block.nbytes
        if stand is None:
            return None
        made = []
        devices = _devices(stand.payload)   # the payload's tensors on the engine's stream, where the model uses them
        for k, (offset, shape, dtype) in enumerate(stand.parts[sum(stand.states):]):
            where = devices[k] if k < len(devices) else str(self.device)
            made.append(torch.empty(shape, dtype=getattr(torch, dtype), device=where))
        states = []
        for pool, count in zip(self.states, stand.states):
            views = pool.tier_views(sequence)
            if len(views) != count:
                raise ValueError("a stand's states do not fit the state pool")
            for view, (_, shape, dtype) in zip(views, stand.parts[len(states):]):
                if tuple(view.shape) != tuple(shape) or str(view.dtype).replace("torch.", "") != dtype:
                    raise ValueError("a stand's states do not fit the state pool")
                states.append(view)
        take(stand)
        for start, stop, pieces in _runs(stand.parts, states + made):
            source = load(stand, start, stop)
            with torch.cuda.stream(pipe.second) if pipe else _nothing():
                for at, piece in pieces:
                    piece.copy_(_bytes_as(source, at - start, piece))
            finish()
        reads.done(stand, stream if pipe else None)
        job.nbytes += stand.nbytes
        return _rebuild(stand.payload, made)

    # -- disk ----------------------------------------------------------------------------------------------------------
    def _read_one(self, copy):
        t0 = time.perf_counter()
        self.disk.read(_name(copy), copy.region.view())
        return time.perf_counter() - t0

    def _write_loop(self):
        while True:
            copy = self._writes.get()
            if copy is None:
                return
            if isinstance(copy, _Flush):
                copy.done.set()
                continue
            try:
                job = copy.job
                if job is not None:
                    self._copied(job)
                if copy.region is None or (job is not None and job.failed):
                    continue
                header = self._header(copy)
                t0 = time.perf_counter()
                removed = self.disk.put(_name(copy), header,
                                        copy.region.view(), copy.nbytes)
                seconds = time.perf_counter() - t0
                with self._lock:
                    copy.disk = True
                    self.counted["written"] += 1
                    self.counted["written_bytes"] += copy.nbytes
                    self.counted["write_seconds"] += seconds
                    self._measure("disk_write", copy.nbytes, seconds)
                    for name in removed:
                        self._disk_gone(name)
            except Exception:   # noqa: BLE001 - a copy the disk cannot take stays a host copy only
                with self._lock:
                    self.counted["disk_dropped"] += 1
            finally:
                with self._lock:
                    copy.writing = False
                    if not self.host_bytes and copy.region is not None and copy.disk:
                        self._drop_host(copy, defer=True)   # no host tier: the arena only carried it to disk
                with self._written:
                    self._written.notify_all()

    def _header(self, copy):
        head = {"root": self.root.hex(), "key": copy.key.hex(), "nbytes": copy.nbytes}
        if isinstance(copy, _Block):
            head.update(kind="block", parent=copy.parent.hex(), start=copy.start, tokens=list(copy.tokens))
        else:
            head.update(kind="stand", position=copy.position, parts=[list(p) for p in copy.parts],
                        states=copy.states, payload=copy.payload, end=copy.end)
        return head

    def _disk_gone(self, name):
        key = bytes.fromhex(name.split(".")[0]) if "." in name else None
        copy = self.blocks.get(key) if name.endswith(".b") else self.stands.get(key)
        if copy is None:
            return
        copy.disk = False
        if copy.region is None:
            self._forget(copy)

    def index(self):
        """The copies the disk store holds under this root (a store opened again after a restart)."""
        if self.disk is None:
            return
        root = self.root.hex()
        for name in self.disk.names():
            try:
                head, nbytes = self.disk.header(name)
            except (OSError, ValueError):
                continue
            if head.get("root") != root:
                continue
            key = bytes.fromhex(head["key"])
            if head.get("kind") == "block" and key not in self.blocks:
                block = self._add_block(key, bytes.fromhex(head["parent"]), head["start"], head["tokens"],
                                        head["nbytes"])
                block.disk = True
            elif head.get("kind") == "stand" and key not in self.stands:
                try:
                    stand = _Stand(key, head["position"], [(p[0], tuple(p[1]), p[2]) for p in head["parts"]],
                                   head["states"], head["payload"], head["end"], head["nbytes"])
                except (KeyError, TypeError, IndexError):
                    continue
                stand.disk = True
                self.stands[key] = stand

    # -- the whole ---------------------------------------------------------------------------------------------------
    def _wait_room(self, sizes):
        """Until the arena can hold regions of `sizes` at once, while copies are still on their way to disk (their
        regions come back as the writer writes them). Returns whether it waited."""
        waited = False
        while True:
            with self._lock:
                taken = []
                for nbytes in sizes:
                    region = self.arena.allocate(nbytes)
                    if region is None:
                        break
                    taken.append(region)
                for region in taken:
                    self.arena.free(region)
                if len(taken) == len(sizes) or not any(c.writing for c in self.lru.values()):
                    return waited
            waited = True
            with self._written:
                self._written.wait(0.05)

    def _copied(self, job):
        """Until `job`'s copies are done, on any thread: its submission, then its marker in pinned host memory (the
        last copy writes it), which needs no CUDA call."""
        job.submitted.wait()
        if job.marker is None or job.event is None:
            return
        slot, value = job.marker
        while int(self._marks_host[slot]) != value and not self._closed_flag:
            time.sleep(0.0005)

    def beside(self, running):
        """Whether requests run beside the copies (the cache's open sequences; on the engine's thread). A copy made
        beside them is paced on the copy thread, one made with none beside it runs at once on the engine's thread;
        once none runs, the paced ones still going run at once (nothing for them to hold up)."""
        self._beside = bool(running)
        if not running:
            for job in self.jobs:
                if not job.submitted.is_set():
                    job.urgent.set()

    def _hurry(self, job):
        """`job`'s copies all submitted now (the engine's thread needs them: an eviction, a restore)."""
        if job.submitted.is_set():
            return
        for other in self.jobs:   # the copy thread runs them in order: the ones before it hurry too
            other.urgent.set()
            if other is job:
                break
        job.urgent.set()
        job.submitted.wait()

    def _flush_writes(self):
        """Until the writer wrote every copy queued so far."""
        if self._writes is not None and self._writer is not None and not self._writer.done():
            done = threading.Event()
            self._writes.put(_Flush(done))
            done.wait()

    def wait(self):
        """Every copy in flight done, every write the writer holds, and the arena grown to what it was asked (tests,
        a clean close)."""
        if self.arena is not None:
            self.arena.wait()
        for job in list(self.jobs):
            self._hurry(job)
            if job.event is not None:
                job.event.synchronize()
        self._settle()
        self._flush_writes()

    def clear(self):
        """Every copy goes, host and disk."""
        self.wait()
        with self._lock:
            for copy in list(self.lru.values()):
                self._drop_host(copy)
            self.blocks.clear()
            self.children.clear()
            self.stands.clear()
            if self.disk is not None:
                self.disk.clear()

    def close(self):
        """Copies in flight done and written, the threads ended, the arena's host memory given back (what is on disk
        stays). Once."""
        if self.arena is None or getattr(self, "_closed", False):
            return
        self._closed = True
        self.wait()
        if self._pace_thread is not None:
            self._pacer.put(None)
            self._pace_thread.exception()   # waits for its end
        self._closed_flag = True
        if self._writes is not None:
            self._writes.put(None)
            self._writer.exception()   # waits for its end
            self._readers.shutdown()
        self.lru.clear()
        for copy in list(self.blocks.values()) + list(self.stands.values()):
            copy.region = None
        self.arena.close()
        # nothing of the engine's device memory stays reachable from the tiers (a caller may still hold them)
        self.pools, self.states, self._staging, self.jobs, self.reading = [], [], {}, [], {}
        self._stores, self._layouts, self._aranges = None, {}, {}

    def telemetry(self):
        self._settle()
        counted = dict(self.counted)
        arena = self.arena
        found = {**{k: round(v, 4) if isinstance(v, float) else v for k, v in counted.items()},
                 "host": {"budget": self.host_bytes, **({"refused": self.refused} if self.refused else {}),
                          "pinned": arena.allocated if arena else 0,
                          "used": arena.used if arena else 0,
                          "blocks": sum(1 for c in self.lru.values() if isinstance(c, _Block)),
                          "stands": sum(1 for c in self.lru.values() if isinstance(c, _Stand)),
                          "register_seconds": round(arena.register_seconds, 3) if arena else 0.0},
                 "blocks": len(self.blocks), "stands": len(self.stands), "block_tokens": self.block_tokens,
                 "bandwidth_gbps": {k: round(v / 1e9, 2) if v else None for k, v in self.bandwidth.items()},
                 "per_block_ms": round(self.per_block * 1e3, 3),
                 **({"failure": self.failure} if self.failure else {})}
        if self.disk is not None:
            found["disk"] = {"budget": getattr(self.disk, "max_bytes", None), "used": getattr(self.disk, "used", None),
                             "blocks": sum(1 for b in self.blocks.values() if b.disk),
                             "stands": sum(1 for s in self.stands.values() if s.disk)}
            if self.measured:
                found["disk"]["restart"] = (
                    f"this load measured {self.measured} of the engine's decisions, which its fingerprint covers: "
                    "a load that measures them again, as the one after a first load does, finds none of these copies "
                    "(a package that records its decisions, crit plugins decisions, never measures them)")
        return found


class _Held:
    """A restore's mark on the copies it reads until its copies are queued: never done."""

    def query(self):
        return False


_HELD = _Held()


class _Pipe:
    """Two streams over two staging buffers: a copy's first stage (stage(), then handoff()) on `first`, its second
    stage (then release()) on `second`, each copy taking the buffer the copy before the last one used, so the second
    stage of one copy runs beside the first of the next. A buffer is staged again only once its second stage is done
    (an event); the second stage waits on the first's (an event)."""

    def __init__(self, tiers, kind, first, second, nbytes):
        self.first, self.second = first, second
        self.buffers = [tiers.staging(f"{kind}{k}", nbytes, (first, second)) for k in (0, 1)]
        self.free = [None, None]
        self.k = 1

    def stage(self):
        self.k ^= 1
        if self.free[self.k] is not None:
            self.first.wait_event(self.free[self.k])
        return self.buffers[self.k]

    def handoff(self):
        import torch
        event = torch.cuda.Event()
        event.record(self.first)
        self.second.wait_event(event)

    def release(self):
        import torch
        event = torch.cuda.Event()
        event.record(self.second)
        self.free[self.k] = event


class _Reads:
    """A restore's reads from disk, streamed: AHEAD reads in flight on the tiers' reader threads, each into an arena
    region; a copy taken (take) is waited for, and once its rows are queued (done) its region goes back after the
    device's copy of it, where the host keeps no copies (no host tier: the arena only carries them), or becomes a host
    copy. So a restore needs a few blocks of the arena, whatever its length."""

    def __init__(self, tiers, copies):
        self.tiers, self.pending, self.futures, self.read_into = tiers, list(copies), {}, []
        self.t0, self.nbytes, self.waited = time.perf_counter(), 0, 0.0
        self.fill()

    def fill(self):
        tiers = self.tiers
        while self.pending and len(self.futures) < AHEAD:
            copy = self.pending[0]
            region = tiers._room(copy.nbytes)
            if region is None and not self.futures:
                tiers.arena.settle()   # regions a copy still reads: wait for them once
                region = tiers._room(copy.nbytes)
            if region is None:
                if self.futures:
                    return   # the next take frees one
                raise MemoryError("the host arena has no room to read a copy back from disk")
            self.pending.pop(0)
            copy.region = region
            self.read_into.append(copy)
            self.futures[_name(copy)] = tiers._readers.submit(tiers._read_one, copy)

    def take(self, copy):
        """Wait until `copy` is in the arena: read now if it was only on disk. Copies are taken in the order they
        were given, so the one taken is in flight or the first still waiting."""
        if _name(copy) not in self.futures and copy in self.pending:
            self.fill()
        future = self.futures.pop(_name(copy), None)
        if future is None:
            return
        tiers = self.tiers
        t0 = time.perf_counter()
        try:
            future.result()
        except (OSError, ValueError):
            tiers.arena.free(copy.region)
            copy.region, copy.disk = None, False
            tiers._forget(copy)
            raise
        self.waited += time.perf_counter() - t0
        self.nbytes += copy.nbytes
        copy.read = True
        if not self.futures and not self.pending:
            seconds = time.perf_counter() - self.t0
            tiers.counted["disk_read_seconds"] += seconds
            tiers._measure("disk_read", self.nbytes, seconds)

    def done(self, copy, stream):
        """`copy`'s rows are queued on `stream`: a copy read from disk leaves the arena once the device copied it,
        where the host keeps no copies; with a host tier it is a host copy again."""
        tiers = self.tiers
        if getattr(copy, "read", False):
            copy.read = False
            if not tiers.host_bytes:
                event = None
                if stream is not None:
                    import torch
                    event = torch.cuda.Event()
                    event.record(stream)
                tiers.arena.free(copy.region, event)
                copy.region = None
            else:
                tiers.lru[_name(copy)] = copy
        self.fill()

    def abandon(self):
        """A restore that failed: the reads in flight finish, and their regions go back (the copies stay on disk)."""
        for key, future in list(self.futures.items()):
            try:
                future.result()
            except (OSError, ValueError):
                pass
        for copy in self.read_into:
            if copy.region is not None and _name(copy) not in self.tiers.lru:
                self.tiers.arena.free(copy.region)
                copy.region = None
            copy.read = False
        self.futures, self.pending = {}, []


class _Flush:
    """A marker the writer sets once every copy queued before it is written."""

    def __init__(self, done):
        self.done = done


def _shared(a, b):
    limit = min(len(a), len(b))
    return next((i for i in range(limit) if a[i] != b[i]), limit)


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


__all__ = ["BLOCK_TOKENS", "HostArena", "PromptTiers"]
