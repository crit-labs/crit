"""Reads of files at a queue depth, past the OS's page cache: the host's reader threads (Host.reads for one file,
FileReads for as many as a reader goes through).

A file read by one thread through the page cache keeps a drive at queue depth 1, and what it reads is held twice
once the reader keeps it too: in the page cache and in the reader's own memory. A tier that holds its bytes itself
(a bounded copy of a store larger than host memory) wants neither. Reads issues positioned reads from `depth`
threads, each with a handle of its own, and with direct=True opens the file past the page cache (O_DIRECT; on
Windows FILE_FLAG_NO_BUFFERING). Whole blocks (ALIGN bytes) into memory that starts on a block are read where they
go; any other range through the aligned blocks around it in the thread's own buffer, copied out of it. Where the file
system refuses direct access the reads are buffered and stats() says why.

    reads = host.reads(path, depth=8)             # crit_plugins.host.current().reads
    reads.read([(offset, buffer), ...])           # every buffer filled; the calling thread reads too
    reads.stats()                                 # {"reads", "bytes", "direct", "fallback", "depth"}
    reads.close()

    files = FileReads(depth=8)                    # the same over many files
    files.read([(path, offset, buffer), (path, offset, buffer, need), ...])

A request's `need` lets whole blocks end past the file: at least that many of the buffer's bytes are read, and the
rest of the last block is what the file has. The threads wait in the kernel and compute nothing, so they are not
workers of the host's pool and are pinned nowhere. A buffer is anything writable with the buffer protocol (a numpy
array, a memoryview of a tensor's bytes).

write_memory(path, address, size) is the way out: memory the caller holds written to a file past the page cache.
"""
from collections import OrderedDict
import errno
import mmap
import os
import threading

DEPTH = 8
ALIGN = 4096
OPEN = 8   # files one thread of FileReads keeps open: a checkpoint's shards and kept files are hundreds

def write_memory(path, address, size, progress=None, piece=64 << 20):
    """Writes the `size` bytes at `address` (memory that starts on a page: a mapping) to the file at `path`, which
    is made or cut to that size. Past the OS's page cache where the file system allows (O_DIRECT: whole blocks
    straight from the memory, a last part of a block through a buffered write), so tens of gigabytes the caller
    holds are not held a second time as dirty cache while they are written: beside a store that fills host memory
    that copy pushed the host into its swap. Where direct writes are refused the writes are buffered, synced and
    dropped from the cache a piece at a time. progress(done, size) hears of each piece. Returns whether the whole
    blocks were written direct."""
    import ctypes
    size, at, direct = int(size), 0, False
    base = os.O_WRONLY | os.O_CREAT | getattr(os, "O_BINARY", 0)
    flag = getattr(os, "O_DIRECT", None)
    if flag is not None and not address % ALIGN:
        try:
            fd = os.open(path, base | os.O_TRUNC | flag, 0o644)
        except OSError:
            fd = None
        if fd is not None:
            try:
                whole = size - size % ALIGN
                while at < whole:
                    n = min(piece, whole - at)
                    done = os.pwrite(fd, (ctypes.c_char * n).from_address(address + at), at)
                    if done <= 0 or done % ALIGN:
                        raise OSError(f"a direct write of {n} bytes wrote {done}")
                    at += done
                    if progress is not None:
                        progress(at, size)
                direct = True
            except OSError:
                pass   # the buffered writes go on from where the direct ones stopped
            finally:
                os.close(fd)
    fd = os.open(path, base | (0 if at else os.O_TRUNC), 0o644)
    try:
        while at < size:
            n = min(piece, size - at)
            done = os.write(fd, (ctypes.c_char * n).from_address(address + at)) if not at and not hasattr(
                os, "pwrite") else _pwrite(fd, (ctypes.c_char * n).from_address(address + at), at)
            first, at = at, at + done
            if hasattr(os, "posix_fadvise"):   # written and out of the cache before the next piece
                os.fsync(fd)
                os.posix_fadvise(fd, first, done, os.POSIX_FADV_DONTNEED)
            if progress is not None:
                progress(at, size)
        os.ftruncate(fd, size)
        os.fsync(fd)
    finally:
        os.close(fd)
    return direct


def _pwrite(fd, data, offset):
    if hasattr(os, "pwrite"):
        return os.pwrite(fd, data, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    return os.write(fd, data)


def _address(view):
    """The address of a writable buffer's first byte, or 1 (no block's start) where it cannot be taken."""
    import ctypes
    try:
        return ctypes.addressof(ctypes.c_char.from_buffer(view))
    except (TypeError, ValueError):
        return 1


class _Handle:
    """One thread's handle of the file and its aligned buffer."""

    def __init__(self, path, direct):
        self.path, self.direct, self.reason = path, False, None
        self.fd = self.win = None
        self.buffer, self.address = None, 0
        if direct:
            try:
                self._open_direct(path)
                self.direct = True
            except OSError as error:
                self.reason = f"{type(error).__name__}: {error}"
        if not self.direct:
            self._open_buffered()

    def _open_buffered(self):
        self.fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

    def _open_direct(self, path):
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateFileW.restype = wintypes.HANDLE
            kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                           wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            handle = kernel.CreateFileW(str(path), 0x80000000, 0x1 | 0x2 | 0x4, None, 3,
                                        0x20000000 | 0x10000000, None)   # read; share all; existing; no buffering
            if handle in (None, wintypes.HANDLE(-1).value):
                raise ctypes.WinError(ctypes.get_last_error())

            class Overlapped(ctypes.Structure):
                _fields_ = [("internal", ctypes.c_void_p), ("internal_high", ctypes.c_void_p),
                            ("offset", wintypes.DWORD), ("offset_high", wintypes.DWORD), ("event", wintypes.HANDLE)]
            kernel.ReadFile.restype = wintypes.BOOL
            kernel.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(Overlapped)]
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.win, self._kernel, self._overlapped = handle, kernel, Overlapped
        else:
            flag = getattr(os, "O_DIRECT", None)
            if flag is None:
                raise OSError("this platform has no O_DIRECT")
            self.fd = os.open(path, os.O_RDONLY | flag)

    def _room(self, nbytes):
        if self.buffer is None or len(self.buffer) < nbytes:
            import ctypes
            self.buffer = mmap.mmap(-1, nbytes)   # anonymous memory starts on a page
            self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
        return self.buffer

    def read(self, offset, into, need=None):
        """Fill `into` (a memoryview of bytes) from `offset`, at least its first `need` bytes (None: all of it).
        Returns the bytes read; OSError where the file ends before `need` of them."""
        need = len(into) if need is None else need
        got = self._read_direct(offset, into, need) if self.direct else None
        if got is None:
            got = 0
            while got < need:
                n = self._pread_into(into[got:], offset + got)
                if not n:
                    break
                got += n
        if got < need:
            raise OSError(f"unexpected end of file at {offset + got}")
        return got

    def _read_direct(self, offset, into, need):
        """read() past the page cache. None where the file system opened the file for it and refuses the read: the
        handle is a buffered one from then on."""
        address = _address(into)
        try:
            if not offset % ALIGN and not len(into) % ALIGN and not address % ALIGN:
                # Whole blocks into memory that starts on a block (a mapping filled piece by piece): read where they
                # go, without the pass through this thread's buffer.
                return self._read_aligned(offset, into, address)
            first = offset - offset % ALIGN
            lead, span = offset - first, -(-(offset + need - first) // ALIGN) * ALIGN
            buffer = memoryview(self._room(span))
            got = max(0, min(need, self._read_aligned(first, buffer[:span], self.address) - lead))
            into[:got] = buffer[lead:lead + got]
            return got
        except OSError as error:
            if error.errno != errno.EINVAL:
                raise
            self.reason = f"{type(error).__name__}: {error}"
        self.close()
        self.direct = False
        self._open_buffered()
        return None

    def _pread_into(self, view, offset):
        if hasattr(os, "preadv"):
            return os.preadv(self.fd, [view], offset)
        data = os.pread(self.fd, len(view), offset) if hasattr(os, "pread") else self._seek_read(len(view), offset)
        view[:len(data)] = data
        return len(data)

    def _seek_read(self, nbytes, offset):
        os.lseek(self.fd, offset, os.SEEK_SET)   # this handle is one thread's
        return os.read(self.fd, nbytes)

    def _read_aligned(self, offset, view, address):
        """Direct reads of whole blocks into `view`, which starts on a block at `address`, until it is full or the
        file ends. Returns the bytes read."""
        got, nbytes = 0, len(view)
        if self.win is None:
            while got < nbytes:   # a direct read may return fewer whole blocks
                n = os.preadv(self.fd, [view[got:]], offset + got)
                got += n
                if not n or got % ALIGN:   # the end of the file: a part of a block
                    break
            return got
        import ctypes
        from ctypes import wintypes
        while got < nbytes:
            at, done = offset + got, wintypes.DWORD(0)
            where = self._overlapped(None, None, at & 0xFFFFFFFF, at >> 32, None)
            ok = self._kernel.ReadFile(self.win, address + got, min(nbytes - got, 1 << 30), ctypes.byref(done),
                                       ctypes.byref(where))
            if not ok and ctypes.get_last_error() != 38:   # 38: the end of the file
                raise ctypes.WinError(ctypes.get_last_error())
            got += done.value
            if not done.value or got % ALIGN:   # the end of the file: a part of a block
                break
        return got

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.win is not None:
            self._kernel.CloseHandle(self.win)
            self.win = None
        self.buffer = None


_read = {"bytes": 0}
_read_lock = threading.Lock()


def read_bytes():
    """The bytes every reader of this process has read from files so far (what a load read is the difference)."""
    return _read["bytes"]


class FileReads:
    """Positioned reads of any files from `depth` threads (the caller's among them), direct where the file system
    allows it and `direct` asks. Each thread keeps the last OPEN files it read open."""
    name = "files"

    def __init__(self, depth=DEPTH, direct=True):
        if depth < 1:
            raise ValueError("a queue depth of 1 or more")
        self.depth, self.direct = int(depth), bool(direct)
        self._local, self._handles, self._lock = threading.local(), set(), threading.Lock()
        self._threads = None
        if self.depth > 1:
            from . import current
            self._threads = current().readers("crit", "file-reads", self.depth - 1)
        self._counted = {"reads": 0, "bytes": 0}
        self.fallback = None
        self.closed = False

    def _handle(self, path):
        """The calling thread's handle of the file."""
        mine = getattr(self._local, "handles", None)
        if mine is None:
            mine = self._local.handles = OrderedDict()
        found = mine.get(path)
        if found is not None:
            mine.move_to_end(path)
            return found
        found = mine[path] = _Handle(path, self.direct)
        oldest = mine.popitem(last=False)[1] if len(mine) > OPEN else None
        with self._lock:
            self._handles.add(found)
            self._handles.discard(oldest)
        if oldest is not None:
            oldest.close()
        return found

    def _one(self, request):
        path, offset, buffer, *need = request
        handle = self._handle(str(path))
        done = handle.read(int(offset), memoryview(buffer).cast("B"), *need)
        if self.direct and not handle.direct:
            self.fallback = handle.reason
        return done

    def read(self, requests):
        """Fill the buffer of each (path, offset, buffer[, need]) of `requests` from its file (module docstring).
        Returns the bytes read; the first failure is raised once every read has ended."""
        requests = list(requests)
        if self.closed:
            raise ValueError(f"{self.name}: its reads are closed")
        if not requests:
            return 0
        if self._threads is None or len(requests) == 1:
            done = [self._one(request) for request in requests]
        else:
            futures = [self._threads.submit(self._one, request) for request in requests[1:]]
            failure, done = None, []
            try:
                done.append(self._one(requests[0]))
            except Exception as error:  # noqa: BLE001 - the other reads still write the buffers: raised after
                failure = error
            for future in futures:
                try:
                    done.append(future.result())
                except Exception as error:  # noqa: BLE001 - the first failure is raised once all have ended
                    failure = failure or error
            try:
                if failure is not None:
                    raise failure
            finally:   # an error holds the frames it went through and all that is in them: this one lets go of it
                futures = future = failure = None
        with self._lock:
            self._counted["reads"] += len(done)
            self._counted["bytes"] += sum(done)
        with _read_lock:
            _read["bytes"] += sum(done)
        return sum(done)

    def stats(self):
        with self._lock:
            direct = self.direct and self.fallback is None
            return {**self._counted, "depth": self.depth, "direct": direct, "fallback": self.fallback}

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self._threads is not None:
            self._threads.shutdown(wait=True)
        with self._lock:
            for handle in self._handles:
                handle.close()
            self._handles.clear()


class Reads(FileReads):
    """FileReads of the one file at `path`: read([(offset, buffer), ...])."""

    def __init__(self, path, depth=DEPTH, direct=True):
        super().__init__(depth, direct)
        self.path = self.name = str(path)

    def _one(self, request):
        return super()._one((self.path, *request))
