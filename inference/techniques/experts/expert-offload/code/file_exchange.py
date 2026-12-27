"""The disk tier's decode misses inside the device's stream: an exchange between a slot of the device's cache and a row
of host memory, the host reading the file where no row holds the bundle (file_tier.cpp says how the rows are kept).

    exchange = Exchange(store path, keys, bundle bytes, pitch, rows, experts, device, kernel)
    exchange.before(slot_key)                       # the slots' keys, before a layer's plan gives them away
    exchange.fill(jobs, job_count, store, state)    # the plan's copies, in stream order

fill() is three steps on the current stream, each capturable: crit's kernel expert-directory posts the plan's copies
into a slot of one of the host's handoffs (Core's, crit_plugins.host), the handoff's join waits for file_tier.cpp's
answer, and the kernel swaps slots and rows. A plan of no copies answers itself and costs the two small kernels.
"""
import ctypes
from pathlib import Path

from crit_plugins.native import NativeUnavailable, library

HERE = Path(__file__).resolve().parent
DEPTH = 16              # reads of the file at once, the service thread's among them
PIECE = 256 << 10       # a bundle is read in pieces of this many bytes: a drive gives one sooner in several at once
MAIL_SLOTS = 2
BLOCKS = 24             # the swap's grid: on an RTX 5090 24 blocks swap one or two bundles soonest, 85 four
STATS = ("host_held", "host_hits", "file_reads", "retained", "dropped", "read_bytes", "direct")
ERROR_BYTES = 512


def _library():
    from crit_plugins.host import INCLUDE
    lib = library("crit_file_tier", [HERE / "file_tier.cpp"], [INCLUDE])
    pointer, long = ctypes.c_void_p, ctypes.c_int64
    lib.crit_file_tier_open.restype = pointer
    lib.crit_file_tier_open.argtypes = (ctypes.c_char_p, long, long, pointer, ctypes.c_int, ctypes.c_int, long, pointer,
                                        pointer, ctypes.c_char_p, ctypes.c_uint64)
    lib.crit_file_tier_copy.argtypes = (pointer, pointer, ctypes.c_int, pointer, long, long, ctypes.c_int,
                                        ctypes.c_char_p, ctypes.c_uint64)
    for name in ("close", "stats", "held"):
        getattr(lib, f"crit_file_tier_{name}").restype = None
    lib.crit_file_tier_close.argtypes = (pointer,)
    lib.crit_file_tier_stats.argtypes = lib.crit_file_tier_held.argtypes = (pointer, pointer)
    return lib


class Exchange:
    """rows: the bundles of host memory, at least `experts` (the most one plan copies). NativeUnavailable where the
    host's part or Core's handoff does not build."""

    def __init__(self, path, keys, bundle_bytes, pitch, rows, experts, device, kernel):
        import torch
        from crit_plugins.host import current, mapped
        self.device, self.kernel, self.capacity, self.rows = torch.device(device), kernel, int(experts), int(rows)
        self.bundle_bytes, self.pitch = int(bundle_bytes), int(pitch)
        self._memory, self._mapping, self._tier, self.box = mapped, None, None, None
        self._registered, self._turn, self._before = False, 0, None
        self._lib = _library()
        host = current()
        try:
            self._mapping = mapped.map_anonymous(self.rows * self.pitch)
            address = mapped.register(self._mapping.address, self._mapping.size)
            self._registered = True
            self.memory = mapped.device_tensor(address, self._mapping.size, self.device).view(self.rows, self.pitch)
            error = ctypes.create_string_buffer(ERROR_BYTES)
            self._tier = self._lib.crit_file_tier_open(str(path).encode(), int(keys), self.pitch, self._mapping.address,
                                                       self.rows, DEPTH, PIECE, *host.native_threads, error, ERROR_BYTES)
            if not self._tier:
                raise RuntimeError(f"the experts' host tier did not open: {error.value.decode(errors='replace')}")
            serve = ctypes.cast(self._lib.crit_file_tier_serve, ctypes.c_void_p).value
            self.box = host.handoff(self.device, "expert-offload", "file-tier", MAIL_SLOTS,
                                    kernel.job_bytes(self.capacity), serve, self._tier)
            self.words = [self.box.words(slot) for slot in range(MAIL_SLOTS)]
        except BaseException:
            self.close()
            raise

    def before(self, slot_key):
        """Keeps the slots' keys as they are now, on the device: the experts a plan's copies replace."""
        if self._before is None or self._before.shape != slot_key.shape:
            from crit_plugins.memory import lasting
            with lasting():
                self._before = slot_key.clone()
        self._before.copy_(slot_key)

    def fill(self, jobs, job_count, store, state):
        """The copies jobs [n][2] (key, slot), counted by job_count [1], into store's slots; before() was told the
        slots' keys ahead of the plan. state: the directory's, for its failure bits."""
        slot, self._turn = self._turn, (self._turn + 1) % MAIL_SLOTS
        words = self.words[slot]
        self.kernel.post(words, self.capacity, jobs, job_count, self._before)
        self.box.join(slot)
        self.kernel.exchange(words, self.capacity, self.memory, store, jobs, job_count, self._before, state,
                             BLOCKS)

    def check(self):
        """Raises where the host's part failed: what was computed since is invalid."""
        if self.box.failed():   # a host atomic: no synchronization
            raise RuntimeError(f"the experts' host tier failed and answers every miss as failed: {self.box.error()}")

    def read(self, keys, into, keep=False):
        """The bundles of `keys` into the rows of the host tensor `into`; keep: the host's rows keep theirs, and
        free ones take what comes from the file."""
        import torch
        torch.cuda.synchronize(self.device)   # an exchange under way writes the rows this reads
        error = ctypes.create_string_buffer(ERROR_BYTES)
        wanted = (ctypes.c_int64 * len(keys))(*map(int, keys))
        if self._lib.crit_file_tier_copy(self._tier, wanted, len(keys), into.data_ptr(),
                                         into.stride(0) * into.element_size(), self.bundle_bytes, int(keep), error,
                                         ERROR_BYTES):
            raise RuntimeError(f"the experts' host tier: {error.value.decode(errors='replace')}")

    def held(self):
        """{expert key: its row} of the rows that keep one."""
        found = (ctypes.c_int32 * self.rows)()
        self._lib.crit_file_tier_held(self._tier, found)
        return {key: row for row, key in enumerate(found) if key >= 0}

    def stats(self):
        found = (ctypes.c_int64 * len(STATS))()
        self._lib.crit_file_tier_stats(self._tier, found)
        out = dict(zip(STATS, found))
        out["reads"] = {"reads": out["file_reads"], "bytes": out.pop("read_bytes"), "direct": bool(out.pop("direct")),
                        "depth": DEPTH}
        return {**out, "join": self.box.join_kind}

    def close(self):
        if self.box is not None:
            self.box.close()   # answers what is pending and lets the streams drain
            self.box = None
        if self._tier:
            self._lib.crit_file_tier_close(self._tier)
            self._tier = None
        self.memory = self._before = None
        if self._registered:
            self._memory.unregister(self._mapping.address)
            self._registered = False
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None


__all__ = ["Exchange", "NativeUnavailable"]
