"""Raw extent files: a small header and one extent of raw bytes, written and read with large sequential I/O.

A file is

    header: 8-byte magic, uint32 header length, uint32 CRC-32 of the header, uint64 data length, the header (JSON)
    data:   at the first ALIGN-byte boundary past the header, the extent's bytes, the file padded to ALIGN

so the data can be read straight into an aligned buffer (pinned host memory) with direct I/O where the OS offers it
(Linux O_DIRECT: past the page cache, which on a fast NVMe disk reads several times slower than direct large reads),
and written from one the same way; elsewhere, or where a file system or a buffer refuses direct I/O, the same calls
run buffered. A write goes to a temporary file, is fsynced and replaces the target, so a reader never sees half a
file. The data carries no checksum: the header's CRC covers what names it and the atomic replace a write cut short; a
checksum over gigabytes would cost more than the disk read it guards (a store on media that may rot needs its own).

`RawStore(root, max_bytes)` keeps such files in one folder within a byte budget: put() makes room by removing the
least recently used files first (read or written longest ago by this store, or by modification time for the files it
found when it opened) and returns the names it removed, so the caller's index forgets them. Names are the caller's
(one path component). A store may be called from several threads: it holds a lock of its own."""
import io
import json
import mmap
import os
from pathlib import Path
import struct
import threading
import zlib

MAGIC = b"CRITRAW1"
FIXED = struct.Struct("<8sIIQ")
ALIGN = 4096
SUFFIX = ".raw"
SPAN = 1 << 30   # the most bytes one read or write call moves (Linux caps a call near 2 GiB)
BINARY = getattr(os, "O_BINARY", 0)


def aligned(nbytes):
    """`nbytes` rounded up to ALIGN."""
    return -(-int(nbytes) // ALIGN) * ALIGN


class RawStore:
    def __init__(self, root, max_bytes):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("a raw store needs a positive byte budget")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.direct = bool(getattr(os, "O_DIRECT", 0))
        self._lock = threading.Lock()
        self._sizes = {}   # name -> file bytes, least recently used first
        for path in self.root.glob(".tmp-*"):   # a write a crash cut short
            try:
                path.unlink()
            except OSError:
                pass
        for path in sorted(self.root.glob("*" + SUFFIX), key=lambda p: p.stat().st_mtime):
            self._sizes[path.name[:-len(SUFFIX)]] = path.stat().st_size

    @property
    def used(self):
        return sum(self._sizes.values())

    def names(self):
        with self._lock:
            return list(self._sizes)

    def _path(self, name):
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise ValueError(f"a raw file's name is one path component, not {name!r}")
        return self.root / (name + SUFFIX)

    def _open(self, path, flags, direct):
        """(fd, direct): the file opened with O_DIRECT where asked and the file system takes it, else buffered."""
        if direct:
            try:
                return os.open(path, flags | os.O_DIRECT | BINARY, 0o644), True
            except OSError:
                pass
        return os.open(path, flags | BINARY, 0o644), False

    # -- writing -----------------------------------------------------------------------------------------------------
    def put(self, name, header, data, nbytes=None):
        """Write the first `nbytes` (default all) bytes of the buffer `data` under `name` with the JSON-able
        `header`, replacing a file of that name: with direct I/O where `data` reaches aligned(nbytes) (and starts
        aligned to ALIGN), else buffered. Returns the names removed to keep within the budget; ValueError where the
        file alone is past it."""
        view = memoryview(data).cast("B")
        nbytes = len(view) if nbytes is None else int(nbytes)
        if nbytes > len(view):
            raise ValueError(f"{nbytes} bytes asked of a buffer of {len(view)}")
        text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        head = aligned(FIXED.size + len(text))
        size = head + aligned(nbytes)
        if size > self.max_bytes:
            raise ValueError(f"a raw file of {size} bytes is past the store's budget of {self.max_bytes}")
        removed = []
        with self._lock:
            self._sizes.pop(name, None)
            while self._sizes and self.used + size > self.max_bytes:
                old = next(iter(self._sizes))
                self._remove(old)
                removed.append(old)
            self._sizes[name] = size   # held while it is written
        prefix = mmap.mmap(-1, head)   # page-aligned, as direct I/O takes it
        try:
            prefix[:FIXED.size] = FIXED.pack(MAGIC, len(text), zlib.crc32(text), nbytes)
            prefix[FIXED.size:FIXED.size + len(text)] = text
            temporary = self.root / f".tmp-{os.getpid()}-{threading.get_ident()}-{name}"
            try:
                try:
                    self._write(temporary, prefix, view, nbytes, self.direct and len(view) >= aligned(nbytes))
                except OSError:
                    if not self.direct:
                        raise
                    self._write(temporary, prefix, view, nbytes, False)   # direct I/O refused: buffered
                os.replace(temporary, self._path(name))
            finally:
                if temporary.exists():
                    temporary.unlink()
        except BaseException:
            with self._lock:
                self._sizes.pop(name, None)
            raise
        finally:
            prefix.close()
        return removed

    def _write(self, path, prefix, view, nbytes, direct):
        fd, direct = self._open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, direct)
        try:
            padded = aligned(nbytes)
            for part in (memoryview(prefix), view[:padded] if direct else view[:nbytes]):
                done = 0
                while done < len(part):
                    done += os.write(fd, part[done:done + SPAN])
            if not direct and padded != nbytes:   # padded as a direct write is
                os.ftruncate(fd, len(prefix) + padded)
            os.fsync(fd)
        finally:
            os.close(fd)

    # -- reading -----------------------------------------------------------------------------------------------------
    def header(self, name):
        """(header, data bytes) of a file; ValueError for one that is not a raw file."""
        header, nbytes, _ = self._header(self._path(name))
        return header, nbytes

    def _header(self, path):
        with open(path, "rb") as source:
            fixed = source.read(FIXED.size)
            if len(fixed) != FIXED.size:
                raise ValueError("a truncated raw file")
            magic, length, crc, nbytes = FIXED.unpack(fixed)
            if magic != MAGIC or length > 1 << 24:
                raise ValueError("not a raw file")
            text = source.read(length)
        if len(text) != length or zlib.crc32(text) != crc:
            raise ValueError("a raw file's header checksum differs")
        return json.loads(text), nbytes, aligned(FIXED.size + length)

    def read(self, name, into):
        """The data of `name` into the buffer `into`: with direct I/O where `into` is aligned(data bytes) long (and
        aligned to ALIGN), else buffered into its first data bytes. Returns (header, data bytes)."""
        path = self._path(name)
        header, nbytes, offset = self._header(path)
        view = memoryview(into).cast("B")
        if len(view) < nbytes:
            raise ValueError(f"a buffer of {len(view)} bytes for {nbytes} bytes of data")
        try:
            self._read(path, view, nbytes, offset, self.direct and len(view) >= aligned(nbytes))
        except OSError:
            if not self.direct:
                raise
            self._read(path, view, nbytes, offset, False)
        with self._lock:
            if name in self._sizes:
                self._sizes[name] = self._sizes.pop(name)   # the most recently used now
        return header, nbytes

    def _read(self, path, view, nbytes, offset, direct):
        fd, direct = self._open(path, os.O_RDONLY, direct)
        try:
            want = aligned(nbytes) if direct else nbytes
            done = 0
            while done < want:
                span = view[done:min(want, done + SPAN)]
                if hasattr(os, "preadv"):
                    got = os.preadv(fd, [span], offset + done)
                else:   # Windows: no scatter reads
                    os.lseek(fd, offset + done, os.SEEK_SET)
                    got = io.FileIO(fd, "rb", closefd=False).readinto(span)
                if got <= 0:
                    break
                done += got
            if done < nbytes:
                raise ValueError(f"raw file {path.name} holds {done} of its {nbytes} data bytes")
        finally:
            os.close(fd)

    # -- room --------------------------------------------------------------------------------------------------------
    def touch(self, name):
        """`name` is the most recently used now (its caller's order of use, which put() drops by)."""
        with self._lock:
            if name in self._sizes:
                self._sizes[name] = self._sizes.pop(name)

    def remove(self, name):
        with self._lock:
            self._remove(name)

    def _remove(self, name):
        self._sizes.pop(name, None)
        try:
            self._path(name).unlink()
        except FileNotFoundError:
            pass

    def clear(self):
        """Every file of the store goes."""
        with self._lock:
            for name in list(self._sizes):
                self._remove(name)
