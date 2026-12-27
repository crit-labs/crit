"""A machine-wide bound on the files plugins keep in their caches (crit_core.engine.LoadContext.cache).

Each crit run gives its engines a cache folder of its own, and a run that is never stopped (an agent killed, a build
abandoned) keeps its files there for good: an expert store is tens of gigabytes, and a few of them fill a disk. Every
file a plugin keeps is therefore entered in one ledger for the machine (the OS instance: under WSL, the distribution),
whatever run or clone it belongs to. admit() makes room before a new file is written: it removes the least recently
used files of the ledger until those kept stay under a cap and the disk keeps a floor of free space after the write,
and refuses when it cannot; the plugin then builds in memory, as it would without a cache.

CRIT_PLUGIN_CACHE_GIB caps the bytes kept (default 100), CRIT_DISK_FLOOR_GIB is the free space every write leaves
(default 50), and CRIT_PLUGIN_CACHE_LEDGER names the ledger (default ~/.cache/crit/plugin-cache.json).
"""
import atexit
import json
import os
from pathlib import Path
import shutil
import threading
import time

from crit_core.machine import try_lock, unlock

GIB = 1 << 30
CAP_ENV = "CRIT_PLUGIN_CACHE_GIB"
FLOOR_ENV = "CRIT_DISK_FLOOR_GIB"
LEDGER_ENV = "CRIT_PLUGIN_CACHE_LEDGER"
DEFAULT_CAP_GIB = 100.0
DEFAULT_FLOOR_GIB = 50.0
PENDING_S = 6 * 3600   # how long an admitted file that is not written yet keeps its room
TOUCH_DELAY_S = 1.0    # touches gathered this long are entered in the ledger at once (touch)

_touched = {}          # {ledger: {path: (files, when)}} touched and not yet entered in the ledger
_known = {}            # {ledger: (its file's identity, entries)} as this process last read or wrote it (_Ledger)
_touch_lock = threading.Lock()
_touch_timer = None


def ledger_path():
    value = os.environ.get(LEDGER_ENV)
    from crit_core import cache_home
    return Path(value) if value else cache_home("plugin-cache.json")


def _gib(name, default):
    try:
        return float(os.environ.get(name) or default) * GIB
    except ValueError:
        return default * GIB


def cap_bytes():
    return _gib(CAP_ENV, DEFAULT_CAP_GIB)


def floor_bytes():
    return _gib(FLOOR_ENV, DEFAULT_FLOOR_GIB)


def _identity(path):
    """What tells the ledger's file apart from any later one (each write replaces the file: a new inode)."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


class _Ledger:
    """The ledger, read and written under its lock file: {path: {bytes, used, files}}, the entries whose file is
    gone dropped on reading (sweep). Where no other process wrote it since this one did, the entries this process
    wrote are taken as they are, unswept: a load that keeps hundreds of files read, swept and wrote the whole ledger
    for each of them (4 s of a MoE engine's first start); admit() sweeps them before it evicts."""

    def __init__(self, path=None):
        self.path = path

    def __enter__(self):
        path = Path(self.path) if self.path else ledger_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.handle = path, open(str(path) + ".lock", "a+b")
        while not try_lock(self.handle):
            time.sleep(0.05)
        known = _known.get(str(path))
        if known is not None and known[0] is not None and known[0] == _identity(path):
            self.entries, self.swept = {key: dict(value) for key, value in known[1].items()}, False
        else:
            try:
                self.entries = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.entries = {}
            self.sweep()
        with _touch_lock:   # the touches gathered so far count before anything is evicted
            touched = _touched.pop(str(path), {})
        for path, (files, when) in touched.items():
            try:
                entry = self.entries.get(path) or {"bytes": Path(path).stat().st_size,
                                                   "files": [path] + [str(Path(name).resolve()) for name in files]}
            except OSError:   # gone since it was touched
                continue
            entry["used"] = max(float(entry.get("used", 0)), when)
            self.entries[path] = entry
        return self

    def sweep(self):
        """Drop the entries whose file is gone. An admitted file is written after admit() returns: its entry counts
        while it is young, before it exists."""
        now = time.time()
        self.entries = {key: value for key, value in self.entries.items()
                        if Path(key).is_file() or now - float(value.get("used", 0)) < PENDING_S}
        self.swept = True

    def __exit__(self, *exc):
        try:
            if exc[0] is None:
                temporary = self.path.with_suffix(".tmp")
                # one line (json's C encoder: an indented ledger of hundreds of entries took milliseconds a write)
                temporary.write_text(json.dumps(self.entries, sort_keys=True), encoding="utf-8")
                os.replace(temporary, self.path)
                _known[str(self.path)] = (_identity(self.path), self.entries)
        finally:
            unlock(self.handle)
            self.handle.close()

    def remove(self, key):
        """Delete an entry's files; False where one is held open and cannot go (Windows), and it stays listed."""
        entry = self.entries[key]
        for name in entry.get("files") or [key]:
            try:
                Path(name).unlink(missing_ok=True)
            except OSError:
                return False
        del self.entries[key]
        return True


def admit(path, nbytes, files=None):
    """Make room for a `nbytes` file a plugin is about to keep at `path` (with `files` beside it, all removed together
    when it is evicted) and enter it in the ledger. Returns (True, None), or (False, reason) where the cap or the free
    space floor cannot be kept even with every other kept file removed; nothing is entered then."""
    path, nbytes = str(Path(path).resolve()), int(nbytes)
    folder = Path(path).parent
    cap, floor = cap_bytes(), floor_bytes()
    if nbytes > cap:
        return False, f"a {nbytes / GIB:.1f} GiB file exceeds the plugin cache's {cap / GIB:.0f} GiB cap ({CAP_ENV})"
    with _Ledger() as ledger:
        ledger.entries.pop(path, None)

        def short():
            kept = sum(int(entry["bytes"]) for entry in ledger.entries.values())
            return kept + nbytes > cap or shutil.disk_usage(folder).free - nbytes < floor
        if not ledger.swept and short():   # files gone since this process swept count no more
            ledger.sweep()
        for key in sorted(ledger.entries, key=lambda key: ledger.entries[key]["used"]):
            if not short():
                break
            ledger.remove(key)
        if short():
            free = shutil.disk_usage(folder).free
            return False, (f"{folder} has {free / GIB:.1f} GiB free, and a {nbytes / GIB:.1f} GiB file would leave "
                           f"less than the {floor / GIB:.0f} GiB floor ({FLOOR_ENV})")
        ledger.entries[path] = {"bytes": nbytes, "used": time.time(),
                                "files": [path] + [str(Path(name).resolve()) for name in files or ()]}
    return True, None


def touch(path, files=None):
    """Mark a kept file used now (it is reopened), entering it where the ledger does not list it yet. The touches of
    TOUCH_DELAY_S are entered at once, on a timer (and by the ledger's next use, and at exit): a load that reopens
    hundreds of kept files read and wrote the whole ledger for each of them (2.3 s of a start)."""
    global _touch_timer
    path = str(Path(path).resolve())
    with _touch_lock:
        _touched.setdefault(str(ledger_path()), {})[path] = (tuple(files or ()), time.time())
        if _touch_timer is None:
            _touch_timer = threading.Timer(TOUCH_DELAY_S, flush_touches)
            _touch_timer.daemon = True
            _touch_timer.start()


def flush_touches():
    """Enter the touches gathered so far in the ledger now."""
    global _touch_timer
    with _touch_lock:
        _touch_timer = None
        ledgers = list(_touched)
    for ledger in ledgers:
        with _Ledger(ledger):
            pass


atexit.register(flush_touches)


class Writes:
    """Kept files written on a thread of their own, one after another, so a load goes on while they are written (a MoE
    model's expert stores and re-encoded trunk matrices were seconds of its first start, written on the loading thread).
    put(path, write) queues write(temporary), which fills `path`'s temporary file (and the files beside it that admit()
    took), and the temporary then replaces `path`: a reader finds the file whole or not at all. A write that fails
    leaves no temporary, and the file is forgotten (forget). put() waits while `queued` writes are pending (each holds
    its bytes in memory; 0: it never waits). Each file's write-back starts once it is written, and once nothing is
    queued the files written are synced and dropped from the OS's page cache (where it takes such advice): a first
    start's 19 GiB of kept files stayed in host memory beside the engine that read them. wait() returns once every write
    put is done; close() ends the thread after them, as the interpreter's exit does."""

    def __init__(self, name, queued=3):
        self.name, self.queued = name, int(queued)
        self._queue = self._thread = None
        self._lock = threading.Lock()

    def put(self, path, write, done=None, failed=None):
        """Queue `path`'s write: write(temporary); then done() where given, or failed(error) and done() where the
        write failed."""
        import queue
        with self._lock:
            if self._thread is None:
                self._queue = queue.Queue(maxsize=self.queued)
                from crit_plugins.host import current
                self._thread = current().background("crit", self.name).serve(self._run, self._queue)
                _writes.add(self)
            found = self._queue
        found.put((Path(path), write, done, failed))

    def _run(self, found):
        written = []   # files whose pages the page cache may still hold
        while True:
            if written and found.empty():
                _drop_cached(written)
            item = found.get()
            try:
                if item is None:
                    _drop_cached(written)
                    return
                path, write, done, failed = item
                temporary = path.with_suffix(".tmp")
                try:
                    write(temporary)
                    temporary.replace(path)
                    written.append(path)
                    _drop_cached([path], sync=False)   # its write-back starts now; the clean pages go
                except Exception as error:  # noqa: BLE001 - the file is not kept; its owner hears why (failed)
                    temporary.unlink(missing_ok=True)
                    forget(path)
                    if failed is not None:
                        failed(error)
                finally:
                    if done is not None:
                        done()
            finally:
                found.task_done()

    def wait(self):
        found = self._queue
        if found is not None:
            found.join()

    def close(self):
        with self._lock:
            thread, found, self._thread, self._queue = self._thread, self._queue, None, None
            _writes.discard(self)
        if thread is not None:
            found.put(None)
            thread.exception()   # waits for its end


_writes = set()   # the Writes whose thread runs: their writes end before the interpreter does


def _drop_cached(paths, sync=True):
    """The files' pages dropped from the OS's page cache, synced first where `sync` (dirty pages stay otherwise);
    `paths` emptied. Where the OS takes no such advice, nothing."""
    from crit_plugins.files import uncache
    if not hasattr(os, "posix_fadvise"):
        paths.clear()
        return
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            if sync:
                os.fdatasync(fd)
            uncache(fd)
        except OSError:
            pass
        finally:
            os.close(fd)
    if sync:
        paths.clear()


def _close_writes():
    for writes in list(_writes):
        writes.close()


atexit.register(_close_writes)


def forget(path):
    """Drop a file from the ledger and the disk (its owner removed it as stale, or a build did not finish)."""
    path = str(Path(path).resolve())
    with _Ledger() as ledger:
        if path in ledger.entries:
            ledger.remove(path)
