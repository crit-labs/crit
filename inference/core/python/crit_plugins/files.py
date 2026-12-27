"""Positioned file reads and writes for the library's plugins on every platform crit runs on: os.pread and os.pwrite
where the platform has them (POSIX); Windows has neither, so there a read or write seeks first, under a lock per
descriptor, as crit_core.model.tensors reads: threads sharing a descriptor take turns. opened() gives the
descriptor of a file that is read (binary, where Windows defaults to text); a file that is written is
crit_plugins.prepared.File's."""
import os
import threading

_LOCKS = {}
_GUARD = threading.Lock()


def _lock(fd):
    with _GUARD:
        return _LOCKS.setdefault(fd, threading.Lock())


def opened(path):
    """A descriptor to read the file at `path` with (pread), the caller's to close."""
    return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))


def pread(fd, size, offset):
    """Up to `size` bytes of descriptor `fd` from byte `offset` (fewer at the end of the file), as os.pread."""
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    with _lock(fd):
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, size)


def pwrite(fd, data, offset):
    """Write `data` at byte `offset` of descriptor `fd`; the bytes written, as os.pwrite."""
    if hasattr(os, "pwrite"):
        return os.pwrite(fd, data, offset)
    with _lock(fd):
        os.lseek(fd, offset, os.SEEK_SET)
        return os.write(fd, data)


def uncache(fd, offset=0, size=0):
    """Asks the OS to drop its page cache's copy of `size` bytes of descriptor `fd` from `offset` (0: to the file's
    end), the pages no mapping uses, where it takes such advice (posix_fadvise; elsewhere nothing)."""
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, offset, size, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def uncache_file(path):
    """uncache() of a whole file, which may be gone."""
    try:
        fd = opened(path)
    except OSError:
        return
    try:
        uncache(fd)
    finally:
        os.close(fd)


PIECE = 64 << 20   # read_into's pieces
THREADS = 8        # read at once


def read_into(spans, out, cached=True):
    """The bytes of `spans` read into `out` (a writable buffer) in pieces of PIECE, THREADS at once: one read after
    another filled host memory at about 1 GB/s (each page faulted in and copied from the page cache in turn) where a
    drive gives several. A span is (path, offset, size), placed right after the span before it (the first at 0), or
    (path, offset, size, at), placed at byte `at` of `out`. cached False: each piece's pages are dropped from the OS's
    page cache once read (where the OS takes the advice), for bytes on their way to the device: a MoE engine's start
    left its 17 GiB of expert stores in host memory beside their copy on the device. ValueError where a span does not
    fit in `out` or a file ends before its span."""
    out = memoryview(out).cast("B")
    pieces, at = [], 0
    for span in spans:
        path, offset, size = span[:3]
        at = span[3] if len(span) > 3 else at
        if at < 0 or at + size > len(out):
            raise ValueError(f"a span of {size} bytes at {at} does not fit the buffer's {len(out)}")
        pieces += [(path, offset + start, at + start, min(PIECE, size - start)) for start in range(0, size, PIECE)]
        at += size
    handles = {path: opened(path) for path in {p[0] for p in pieces}}

    def read(piece):
        path, offset, start, size = piece
        done = 0
        while done < size:
            view = out[start + done:start + size]
            if hasattr(os, "preadv"):   # into the buffer itself
                got = os.preadv(handles[path], [view], offset + done)
            else:
                data = pread(handles[path], len(view), offset + done)
                view[:len(data)] = data
                got = len(data)
            if not got:
                raise ValueError(f"{path} ends at {offset + done}, before its span's {size - done} last bytes")
            done += got
        if not cached:
            uncache(handles[path], offset, size)
    try:
        if len(pieces) > 1:
            from .host import current
            with current().readers("crit", "files", min(THREADS, len(pieces))) as lane:
                for _ in lane.map(read, pieces):
                    pass
        else:
            for piece in pieces:
                read(piece)
    finally:
        for handle in handles.values():
            os.close(handle)
