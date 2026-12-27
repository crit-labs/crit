"""Tensors a plugin makes from the checkpoint, kept for later starts (LoadContext.prepared).

A load that packs a layer's experts into bundles, or encodes a 16-bit matrix again, makes the same bytes at every
start. A plugin keeps them here, and the next start reads them like the checkpoint's own:

    found = context.prepared.find(OWNER, key)            # ({name: tensor}, facts), or None: none are kept
    if found is None:
        tensors = ...                                     # made from the checkpoint
        context.prepared.keep(OWNER, key, tensors, facts)

`key` is any JSON value that names everything the bytes depend on: the stored tensors they are made from (the model
plugin knows them), the options, and the code that makes them. `facts` is any JSON value the next start wants to know.

A key's tensors are one safetensors file in the load's cache folder, entered in the machine's ledger
(crit_plugins.disk_cache). They are read through the load's reader (LoadContext.reads), which takes the file's place
for what the tensors were made from, so already the next start reads them ahead. One thread writes the files of all
plugins while the load goes on. report() says how many each plugin found and kept, and why others were not.

A file whose layout is the plugin's (a store the device reads in place, a table's rows) is a File under
`context.cache`, entered in the same ledger:

    file = File(path, beside=[index])                     # path names what the bytes depend on, as a key does
    if not file.held():                                   # whole here since an earlier start
        kept, why = file.write(nbytes, fill)              # fill(file, index), which then become the files
"""
import hashlib
import json
import os
from pathlib import Path
import threading

from crit_core.model import safetensors

from . import disk_cache

WAITING = 1 << 30   # bytes of host memory that wait to be written, from which on keep() waits


class Prepared:
    """One load's store: the files under `folder` (None: nothing is found and nothing kept), read through `reads`
    (crit_plugins.load_reads.LoadReads)."""
    crit_holds_nothing = True   # the tensors it hands out are the plugins'

    def __init__(self, folder=None, reads=None):
        self.folder, self.reads = None if folder is None else Path(folder), reads
        self._marks = {}   # path -> where the load's takes stood when find() looked there and found nothing
        self._counts = {}
        self._changed, self._waiting = threading.Condition(), 0
        self._writes = disk_cache.Writes("crit-prepared", 0)   # its queue has no end: WAITING bounds it

    def path(self, owner, key):
        """The file of a plugin's key."""
        digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
        return self.folder / owner / f"{digest[:32]}.safetensors"

    def find(self, owner, key):
        """({name: tensor}, facts) as keep() got them, each tensor the caller's own on the engine's device (or in host
        memory, where keep() was told so). None where none are kept, or their file does not read whole."""
        if self.folder is None:
            return None
        path = self.path(owner, key)
        self._marks[path] = self.reads.mark()
        try:
            shard = safetensors.inspect_safetensors(path)
            about = json.loads(shard.metadata["crit"])
            facts, host, found = about["facts"], about["host"], {}
            for tensor in shard.tensors:
                flat = self.reads.take(path, tensor.data_begin, tensor.nbytes, host=tensor.name in host)
                found[tensor.name] = flat.view(safetensors.torch_dtype(tensor.dtype)).reshape(tensor.shape)
        except (OSError, ValueError, KeyError):
            return None
        del self._marks[path]
        disk_cache.touch(path)
        self._count(owner, "found")
        return found, facts

    def keep(self, owner, key, tensors, facts=None, host=(), ready=None, done=None):
        """Keep {name: tensor} for find(); returns whether they are kept (report() has the reason where not).

        host: the names that belong in host memory; the others go to the engine's device, wherever they are now.
        A tensor on a device is copied here. One in host memory is written as it is, later: ready() then waits until
        it is whole (and raises where it never will be), and done() is told once it may change again, which is at once
        where the tensors are not kept."""
        path, why = None, "no cache folder"
        if self.folder is not None:
            tensors = {name: tensor.detach().contiguous() for name, tensor in tensors.items()}
            rows = [(name, safetensors.dtype_name(tensor.dtype), tuple(tensor.shape),
                     tensor.numel() * tensor.element_size()) for name, tensor in tensors.items()]
            header = safetensors.header(rows, {"crit": json.dumps({"facts": facts, "host": sorted(host)})})
            size, path = len(header) + sum(row[-1] for row in rows), self.path(owner, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            admitted, why = disk_cache.admit(path, size)
            path = path if admitted else None
        if path is None:
            self._count(owner, why)
            if done is not None:
                done()
            return False
        spans, at = [], len(header)
        for name, _, _, nbytes in rows:
            spans.append((path, at, nbytes, name in host))
            at += nbytes
        self.reads.replace(self._marks.pop(path, None), spans)
        with self._changed:
            while self._waiting and self._waiting + size > WAITING:
                self._changed.wait()
            self._waiting += size
        pieces = [_bytes(tensor) for tensor in tensors.values()]

        def write(temporary):
            if ready is not None:
                ready()
            with open(temporary, "wb") as file:
                file.write(header)
                for piece in pieces:
                    file.write(piece)

        def written():
            pieces.clear()
            with self._changed:
                self._waiting -= size
                self._changed.notify_all()
            if done is not None:
                done()

        def failed(error):
            self._count(owner, "kept", -1)
            self._count(owner, f"not written: {error}")
        self._count(owner, "kept")
        self._writes.put(path, write, done=written, failed=failed)
        return True

    def report(self):
        """{plugin: {"found": files, "kept": files, a reason not kept: files}}."""
        with self._changed:
            return {owner: {how: files for how, files in counts.items() if files}
                    for owner, counts in self._counts.items()}

    def wait(self):
        """Until everything kept so far is written."""
        self._writes.wait()

    def close(self):
        """The engine closes: what waits is written first."""
        self._writes.close()

    def _count(self, owner, how, files=1):
        with self._changed:
            counts = self._counts.setdefault(owner, {})
            counts[how] = counts.get(how, 0) + files


class File:
    """A file of a plugin's own layout, kept for later starts: `path` with the files `beside` it (an index), all in the
    machine's ledger (crit_plugins.disk_cache) as one."""

    def __init__(self, path, beside=()):
        self.path, self.beside = Path(path), [Path(other) for other in beside]

    def held(self):
        """Whether every file is there; they count as used now."""
        if not all(path.is_file() for path in (self.path, *self.beside)):
            return False
        disk_cache.touch(self.path, self.beside)
        return True

    def room(self, nbytes):
        """(True, None) once the machine has room for `nbytes` of them and the ledger lists them, else (False, why):
        for a file its plugin fills in place (opened()). drop() where it stays unfinished."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return disk_cache.admit(self.path, nbytes, self.beside)

    def opened(self, nbytes, fresh=False):
        """A descriptor of the file at `nbytes`, read and written in place (fresh: emptied first), the caller's to
        close: a store too large to write twice, whose index says when it is whole."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | (os.O_TRUNC if fresh else 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(self.path, flags, 0o644)
        os.ftruncate(fd, nbytes)
        return fd

    def write(self, nbytes, fill):
        """(True, None) once fill(file, *beside) wrote them, `nbytes` together, to binary files that then became the
        kept ones, else (False, why). What fill() raises is raised here, and leaves no file."""
        kept, why = self.room(nbytes)
        if not kept:
            return False, why
        paths = (self.path, *self.beside)
        parts = [path.with_name(f"{path.name}.{os.getpid()}.part") for path in paths]
        files = []
        try:
            try:
                files += [open(part, "wb") for part in parts]
                fill(*files)
            finally:
                for file in files:
                    file.close()
            for part, path in zip(parts, paths):
                os.replace(part, path)
        except BaseException:
            for part in parts:
                part.unlink(missing_ok=True)
            self.drop()
            raise
        return True, None

    def drop(self):
        """The files go, from the disk and the ledger."""
        disk_cache.forget(self.path)
        for path in (self.path, *self.beside):
            path.unlink(missing_ok=True)


def _bytes(tensor):
    """A tensor's bytes in host memory."""
    import torch
    return memoryview(tensor.cpu().reshape(-1).view(torch.uint8).numpy())
