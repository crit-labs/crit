"""The disk tier's store: every expert in a file read on the host, a bounded tier of host memory before it."""
import json
import os
from pathlib import Path

from crit_plugins.prepared import File

from .expert_store import BUNDLES, Store, _claim, _jsonable, _release, _unlink


class FileStore(Store):
    """A bundle store file read on the host (the disk tier), with a bounded host tier between it and the device.

    read(keys, into) fills a host buffer with the bundles the device cache is about to copy up. With host_bytes the
    store keeps as many bundles in host memory of its own and each bundle is held once: the device cache hands a
    bundle it evicts back (retain(), which the cache calls because `retains` is set), and a bundle read for a cache
    slot leaves the host tier as it goes up. The device's slots and the host's then add up to what is kept off the
    file, where copies on both sides would hold the same experts twice. The file is read past the OS's page cache
    (the host tier is the copy) from a few threads at once (Core's crit_plugins.host reads), so a drive works at a
    queue depth instead of one page fault at a time. Without host_bytes the reads are buffered and the page cache is
    the host copy, still at a queue depth.

    On a CUDA device whose host tier holds at least one layer's experts, exchange() moves the host tier into rows the
    device reads and writes (file_exchange.Exchange): decode misses are then served inside the device's stream,
    captured rounds included, and read() goes through the same rows. Elsewhere the cache plans eagerly over read()
    and retain() (why_not says why).

    In the file a bundle starts on a whole block (`pitch` bytes apart), so a direct read lands where it goes. With an
    identity (the checkpoint's, as BundleStore's) the file is kept: the first read after every bundle was put writes its
    index, and a file whose index names this identity and layout is complete and takes no loads."""

    DEPTH = 8
    BLOCK = 4096

    def __init__(self, layout, layers, experts, path, host_bytes=0, identity=None):
        self.layout = dict(layout)
        self.bundle_bytes = int(layout["bundle_bytes"])
        self.layers, self.experts = int(layers), int(experts)
        self.keys = self.layers * self.experts
        self.path = Path(path)
        self.pitch = self.pitch_of(self.bundle_bytes)
        self.size = self.keys * self.pitch
        self._index_path = Path(str(self.path) + ".json")
        self._index = None if identity is None else self.index(self.layout, self.layers, self.experts, identity)
        self._put = set()                 # the keys put since the file was opened
        _claim(self.path)
        self.complete = self._index is not None and self._matches()
        if not self.complete:
            _unlink(self._index_path)     # an index names complete bytes only: gone before they change
        self._fd = File(self.path, [self._index_path]).opened(self.size)
        self.slots = min(self.keys, max(0, int(host_bytes)) // self.bundle_bytes)
        self.retains = self.slots > 0     # the device cache hands its evicted bundles back
        self._host = None                 # [slots][bundle_bytes], made at the first bundle kept
        self._where = {}                  # key -> host slot, the bundle kept longest first
        self._free = list(range(self.slots))
        self._reads = None
        self._exchange, self.why_not = None, "no cache asked for an exchange"
        self.counted = {"host_hits": 0, "file_reads": 0, "retained": 0, "dropped": 0}

    @classmethod
    def index(cls, layout, layers, experts, identity):
        """What a complete file's index says."""
        return {"kind": BUNDLES, "layers": int(layers), "experts": int(experts), **_jsonable(layout),
                "identity": _jsonable(identity), "pitch": cls.pitch_of(int(layout["bundle_bytes"]))}

    @classmethod
    def pitch_of(cls, nbytes):
        """The bytes from one bundle of the file to the next."""
        return -(-nbytes // cls.BLOCK) * cls.BLOCK

    def _matches(self):
        try:
            return (json.loads(self._index_path.read_text(encoding="utf-8")) == self._index
                    and self.path.stat().st_size == self.size)
        except (OSError, ValueError):
            return False

    def peek(self, layer, expert):
        """One bundle of a complete file (a host tensor of its own), or None."""
        if not self.complete:
            return None
        import torch
        out = torch.empty(1, self.bundle_bytes, dtype=torch.uint8)
        self._reader().read([((layer * self.experts + expert) * self.pitch, memoryview(out[0].numpy()))])
        return out[0]

    def put(self, layer, expert, bundle, compressed=None):
        data = bundle.detach().contiguous().cpu().numpy().tobytes() if hasattr(bundle, "numpy") else bytes(bundle)
        if len(data) != self.bundle_bytes:
            raise ValueError(f"a bundle is {self.bundle_bytes} bytes, not {len(data)}")
        if self._reads is not None:   # a load after the first read: the readers open the file again
            self._reads.close()
            self._reads = None
        if self.complete:
            _unlink(self._index_path)
            self.complete = False
        self._put.add(layer * self.experts + expert)
        at = (layer * self.experts + expert) * self.pitch
        if hasattr(os, "pwrite"):
            os.pwrite(self._fd, data, at)
        else:   # Windows: the loads come one at a time
            os.lseek(self._fd, at, os.SEEK_SET)
            os.write(self._fd, data)

    def exchange(self, device, kernel):
        """The exchange that serves a device cache's decode misses (made once), or None and why_not. After the loads:
        the host tier starts empty in its rows."""
        if self._exchange is not None:
            return self._exchange
        if str(device).split(":")[0] != "cuda" or kernel is None:
            self.why_not = "the exchange needs a CUDA device and crit's kernel expert-directory"
        elif self.slots < self.experts:
            self.why_not = (f"the host tier holds {self.slots} experts, fewer than the {self.experts} one layer's plan "
                            "can copy (host_tier_mib)")
        else:
            from .file_exchange import Exchange, NativeUnavailable
            self._settle()
            try:
                self._exchange = Exchange(self.path, self.keys, self.bundle_bytes, self.pitch, self.slots, self.experts,
                                          device, kernel)
            except NativeUnavailable as error:
                self.why_not = f"the host's part did not build: {str(error).splitlines()[0][:300]}"
            else:
                self.why_not = None
                self._host, self._where, self._free = None, {}, []
        return self._exchange

    def _settle(self):
        """What the loads wrote is in the file, named complete once every bundle is, and out of the page cache where
        the host tier is the copy."""
        os.fsync(self._fd)
        if self._index is not None and not self.complete and len(self._put) == self.keys:
            self._index_path.write_text(json.dumps(self._index, indent=1), encoding="utf-8")
            self.complete = True
        if self.retains and hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def _reader(self):
        if self._reads is None:
            from crit_plugins.host import current
            self._settle()
            self._reads = current().reads("expert-offload", self.path, depth=self.DEPTH, direct=self.retains)
        return self._reads

    def _arena(self):
        if self._host is None:
            import torch
            self._host = torch.empty(self.slots, self.bundle_bytes, dtype=torch.uint8)
        return self._host

    def read(self, keys, into, keep=False):
        """The bundles of `keys` into the rows of `into` (a host uint8 tensor). A bundle the host tier holds comes
        from it, and leaves it unless keep (a prompt's ring slot, which the cache does not keep either); the others
        are read from the file, all at once."""
        if self._exchange is not None:
            self._exchange.read(keys, into, keep)
            return
        requests = []
        for i, key in enumerate(keys):
            key = int(key)
            slot = self._where.get(key)
            if slot is None:
                requests.append((key * self.pitch, memoryview(into[i].numpy())))
                continue
            into[i].copy_(self._host[slot])
            self.counted["host_hits"] += 1
            if not keep:
                del self._where[key]
                self._free.append(slot)
        if requests:
            self._reader().read(requests)
            self.counted["file_reads"] += len(requests)

    def retain(self, keys, rows):
        """Bundles the device cache evicts (rows: their bytes on the host, [n][bundle_bytes]) into the host tier,
        the bundles kept there longest leaving for them. (An exchange takes them itself.)"""
        if not self.retains or self._exchange is not None:
            return
        host = self._arena()
        for key, row in zip(keys, rows):
            key = int(key)
            if key in self._where:
                continue
            if self._free:
                slot = self._free.pop()
            else:
                slot = self._where.pop(next(iter(self._where)))
                self.counted["dropped"] += 1
            host[slot].copy_(row)
            self._where[key] = slot
            self.counted["retained"] += 1

    def stats(self):
        if self._exchange is not None:
            return {**self._exchange.stats(), "host_slots": self.slots, "in_stream": True}
        found = {**self.counted, "host_slots": self.slots, "host_held": len(self._where), "in_stream": False}
        if self._reads is not None:
            found["reads"] = self._reads.stats()
        return found

    def close(self):
        if self._exchange is not None:
            self._exchange.close()
            self._exchange = None
        if self._reads is not None:
            self._reads.close()
            self._reads = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
            _release(self.path)
        self._host = None
