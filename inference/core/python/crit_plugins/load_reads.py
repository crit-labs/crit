"""What a load takes from files, read ahead of it (LoadContext.reads).

A load prepares kernels and layouts and asks for one weight after another, and each time it asks it waits for the disk
where nothing read ahead. The order it asks in is the same at every start of an engine, so Core keeps that order with
the engine's start record (crit_core.start_record), and the next start reads the files in it on a thread of its own:

    reads = context.reads
    flat = reads.take(path, offset, size)              # the file's bytes as a uint8 tensor on the engine's device
    flat = reads.take(path, offset, size, host=True)   # ... in host memory
    reads.expect([(path, offset, size), ...])          # what the load will take, for a start that has no record

The thread reads whole blocks past the OS's page cache (crit_plugins.host.files) into a few locked host buffers and
copies each span from there to the device on a stream of its own. take() hands the tensor over: the caller's stream
waits for its copy, the caller does not. A span the thread has not come to is read at once, and the reading goes on
from there: an order that no longer holds costs time and nothing else.

Memory. A device tensor is made on the load's own stream, so the memory it leaves goes round among the load's
tensors. What waits to be taken is at most half of what the device would have free without it and leaves ROOM bytes for
the load's own allocations, and it counts as free (DeviceMemory.free): whoever plans with the free memory is about to
take it. The host holds at most SLOTS buffers of SLOT bytes, and HOST_AHEAD bytes read ahead for take(host=True).

finish() ends the reading, before anything measures or captures on the device: the thread is gone, what nobody took is
given up, the buffers are freed. A take() after it reads on the caller's thread.

A load that makes a file for the next one (crit_plugins.prepared) says so, since that load takes the file and not what
it was made from: mark() before the takes, and replace(mark, spans) enters the file's spans in their place.
"""
from collections import deque
import copy
import mmap
import threading
import traceback

from .host.files import ALIGN, FileReads

SLOT = 128 << 20         # one locked host buffer the files are read into
SLOTS = 3                # of them: one read into while the others' copies run
PIECE = 16 << 20         # one read of a thread
DEPTH = 8                # reads in flight
GAP = 256 << 10          # ranges of one file this close are read as one
HOST_AHEAD = 1 << 30     # bytes read ahead for the host
ROOM = 4 << 30           # device bytes the load may still take at once beside what waits


class _Span:
    """Bytes of a file the load takes: where they are, and how far they have been brought."""
    __slots__ = ("key", "path", "offset", "size", "host", "at", "tensor", "event", "brought", "ready", "asked", "error")

    def __init__(self, key, at=None):
        self.key, self.at = key, at   # its place in the plan, or None
        self.path, self.offset, self.size, self.host = key
        self.tensor = self.event = self.error = None   # event: its last copy's
        self.brought, self.ready = 0, False   # bytes given a place in a slot; whether every copy is under way
        self.asked = False                    # whether a take() waits for it


class _Slot:
    """A host buffer of whole blocks, locked with the driver for a CUDA device's copies."""

    def __init__(self, size, lock):
        import torch
        self.size = size
        self.memory = mmap.mmap(-1, size)
        self.view = memoryview(self.memory)
        self.tensor = torch.frombuffer(self.memory, dtype=torch.uint8)
        self.event = None   # its last copies'
        self.locked = False
        if lock:
            from .memory import lock_host
            self.locked = lock_host(self.tensor)

    def idle(self):
        return self.event is None or self.event.query()

    def free(self):
        if self.event is not None:
            self.event.synchronize()
        if self.locked:
            from .memory import unlock_host
            unlock_host(self.tensor)
        self.view.release()
        self.tensor = self.view = self.memory = None   # the mapping goes with its last reference


class _Fill:
    """What one slot is filled with: ranges of files, whole blocks each, one after another, and the parts of spans
    they hold."""

    def __init__(self, size):
        self.size, self.used = size, 0
        self.ranges = []   # [path, first, end, at]: the file's bytes first (a block's start) to end, from `at` on
        self.parts = []    # (span, its tensor, begin, end, at): the span's bytes begin to end, from `at` on

    def add(self, span):
        """Place the span's bytes from span.brought on, as many as fit. False where none do."""
        start = span.offset + span.brought
        last = self.ranges[-1] if self.ranges else None
        if last is None or last[0] != span.path or not last[1] <= start <= last[2] + GAP:
            first = start - start % ALIGN
            last = [span.path, first, first, self.used]
        at = last[3] + start - last[1]
        fit = min(span.size - span.brought, self.size - at)
        if fit <= 0:
            return False
        if not self.ranges or last is not self.ranges[-1]:
            self.ranges.append(last)
        last[2] = max(last[2], start + fit)
        self.used = last[3] + _blocks(last[2] - last[1])
        self.parts.append((span, span.tensor, span.brought, span.brought + fit, at))
        span.brought += fit
        return True

    def requests(self, view, ranges):
        """FileReads' requests that read these of its ranges into the slot's memory."""
        found = []
        for path, first, end, at in ranges:
            for begin in range(first, end, PIECE):
                need = min(PIECE, end - begin)
                place = at + begin - first
                found.append((path, begin, view[place:place + _blocks(need)], need))
        return found


def _blocks(size):
    return -(-size // ALIGN) * ALIGN


def _bare(error):
    """The error, to keep: without the frames it went through, which hold tensors."""
    error.__context__ = error.__cause__ = None
    return error.with_traceback(None)


class LoadReads:
    """One load's reads (the module's description). device: the engine's; memory: its crit_plugins.memory.DeviceMemory
    (None: HOST_AHEAD bounds what waits, as on the CPU)."""
    crit_holds_nothing = True   # what waits here is the load's (allocated()), which the census need not walk

    def __init__(self, device="cpu", memory=None):
        self.device, self.memory = device, memory
        self._changed = threading.Condition()
        self._plan, self._at = [], 0   # the spans to read, and where the reading stands
        self._waiting = {}         # key -> its spans of the plan nobody took yet, in order
        self._asked = deque()      # spans a take() waits for
        self._made = set()         # the spans that hold a tensor and that nobody took
        self._held = {False: 0, True: 0}   # their bytes on the device (False) and on the host (True)
        self._full, self._resume = False, 0   # whether the window is full, and the device bytes held it reads on at
        self._taken = []           # order(), and the marks in it
        self._followed = False     # whether the plan is an earlier load's order
        self._thread = self._failure = None
        self._idle, self._ended = False, False   # whether the thread waits for work; whether finish() ran
        self._stream = self._load_stream = None
        self.counts = {"taken": 0, "ahead": 0, "bytes": 0, "waited_s": 0.0}

    # -- the load's side ----------------------------------------------------------------------------------------------
    def take(self, path, offset, size, host=False):
        """The `size` bytes at `offset` of the file at `path`, a uint8 tensor on the engine's device (host: in host
        memory), ready on the calling thread's current stream. The tensor is the caller's."""
        import time
        import torch
        key = self._key(path, offset, size, host)
        host = key[-1]
        if not size:
            return torch.empty(0, dtype=torch.uint8, device="cpu" if host else self.device)
        with self._changed:
            if not self._ended:
                self._taken.append(key)
            spans = self._waiting.get(key)
            span = spans.popleft() if spans else _Span(key)
            self.counts["taken"] += 1
            self.counts["bytes"] += span.size
            broken = False
            if span.ready:
                self.counts["ahead"] += 1
            elif span.error is None and not self._ended:
                began, span.asked = time.perf_counter(), True
                self._asked.append(span)
                self._start()
                self._changed.notify_all()
                while not (span.ready or span.error or self._failure or self._ended):
                    self._changed.wait()
                self.counts["waited_s"] += time.perf_counter() - began
                broken = self._failure is not None and not (span.ready or span.error)
            tensor, event, error = span.tensor if span.ready else None, span.event, span.error
            if event is not None and not span.ready:   # its memory goes back: behind the copies it still waits for
                self._load_stream.wait_event(event)
            span.tensor = span.event = None
            if span in self._made:
                self._made.discard(span)
                self._held[host] -= span.size
                if self._idle and (host or self._held[False] <= self._resume):
                    self._changed.notify_all()
        if broken:
            raise RuntimeError("the load's reader ended") from self._failure
        if error is not None:
            raise copy.copy(error)
        if tensor is None:
            return self._read(span)
        if event is not None:
            current = torch.cuda.current_stream(tensor.device)
            current.wait_event(event)
            if current != self._load_stream:   # its memory goes back to the load's stream: behind this one's work
                tensor.record_stream(current)
        return tensor

    def follow(self, order):
        """Read ahead in the order an earlier load of the engine took (its order())."""
        self._followed = bool(order)
        self._go(order)

    def expect(self, spans):
        """Read ahead what the load will take, in this order: [(path, offset, size[, host])]. An earlier load's order
        knows better: where the reader follows one, nothing changes."""
        if not self._followed:
            self._go(spans)

    def mark(self):
        """Where the load stands: what it takes from here on may be what it makes a file from (replace). None once the
        reading has ended: the next load reads nothing ahead for what comes after."""
        with self._changed:
            mark = None if self._ended else object()
            if mark is not None:
                self._taken.append(mark)
            return mark

    def replace(self, mark, spans):
        """The next load takes these spans, [(path, offset, size, host)] of a file this one made, instead of what this
        one took since mark()."""
        if mark is None:
            return
        with self._changed:
            at = next((at for at in range(len(self._taken) - 1, -1, -1) if self._taken[at] is mark), len(self._taken))
            self._taken[at:] = [self._key(*span) for span in spans if span[2]]

    def order(self):
        """What the load took, in order: [(path, offset, size, host)], what the next one follows."""
        with self._changed:
            return [span for span in self._taken if type(span) is tuple]

    @property
    def held(self):
        """The device bytes read ahead that nobody took yet."""
        return self._held[False]

    def allocated(self, read):
        """read() (the device's allocated bytes, or None) without what waits here, as of one moment."""
        with self._changed:
            found = read()
            return None if found is None else max(0, found - self._held[False])

    def free(self, read):
        """read() (the device's free bytes) with what waits here, as of one moment."""
        with self._changed:
            return read() + self._held[False]

    def finish(self):
        """End the reading (the module's description)."""
        with self._changed:
            self._ended = True
            self._changed.notify_all()
            thread, self._thread = self._thread, None
        if thread is not None:
            thread.exception()   # waits for its end
        with self._changed:
            self._give_up()
            self._plan, self._waiting = [], {}
            if getattr(self.memory, "reads", None) is self:
                self.memory.reads = None

    def _key(self, path, offset, size, host=False):
        """A span's name: on the CPU every tensor is in host memory."""
        import torch
        return str(path), int(offset), int(size), bool(host) or torch.device(self.device).type == "cpu"

    # -- the plan (under the lock) ------------------------------------------------------------------------------------
    def _go(self, spans):
        with self._changed:
            for asked in spans:
                if asked[2]:
                    key = self._key(*asked)
                    span = _Span(key, len(self._plan))
                    self._plan.append(span)
                    self._waiting.setdefault(key, deque()).append(span)
            self._start()
            self._changed.notify_all()

    def _start(self):
        if self._thread is not None or self._ended or not (self._plan or self._asked):
            return
        import torch
        if torch.device(self.device).type == "cuda":
            self._load_stream = torch.cuda.current_stream(self.device)
            self._stream = torch.cuda.Stream(self.device)
            if self.memory is not None:
                self.memory.reads = self
        from .host import current
        self._thread = current().background("crit", "load-reads").serve(self._run)

    def _window(self):
        """The device bytes that may wait here (the module's description)."""
        if self.memory is None or self._stream is None:
            return HOST_AHEAD
        free = self.memory.free()
        return max(0, min(free // 2, free - ROOM))

    def _next(self):
        """The next slot's fill: the asked spans, else the plan's from where the reading stands. None: nothing now."""
        fill = _Fill(SLOT)
        while self._asked:
            span = self._asked[0]
            if span.brought < span.size and self._room_for_asked(span) and not fill.add(span):
                return fill   # the slot is full
            if span.error is not None or span.brought == span.size:
                self._asked.popleft()
                if span.at is not None:
                    self._at = span.at + 1   # the reading goes on from there
        if not fill.parts and self._ahead() is not None:
            window = self._window()
            while (span := self._ahead()) is not None:
                if span.tensor is None and not self._admit(span, window) or not fill.add(span):
                    break
        self._changed.notify_all()   # an asked span that found no memory
        return fill if fill.parts else None

    def _room_for_asked(self, span):
        """_room_for() of a span the load waits for, which comes before what waits for the load: with a full window the
        spans before it, which the load passed over, are given up, and all of them where there is no memory."""
        if span.tensor is None and self._full and span.at is not None:
            self._give_up(span.at)
        if self._room_for(span):
            return True
        if self._made:
            self._give_up()
            span.error = None
        return self._room_for(span)

    def _ahead(self):
        """The plan's next span that is not brought whole, from where the reading stands on; None: every one is."""
        while self._at < len(self._plan):
            span = self._plan[self._at]
            if span.error is None and span.brought < span.size:
                return span
            self._at += 1
        return None

    def _admit(self, span, window):
        """Whether the span may be read ahead now: it stays within the window, and its memory is there."""
        held, limit = self._held[span.host], HOST_AHEAD if span.host else window
        if not held or held + span.size <= limit:
            if self._room_for(span):
                self._full = False
                return True
            span.error, limit = None, held   # no memory for it now: the window is what is held
        self._full, self._resume = True, max(0, limit - max(SLOT, span.size))
        return False

    def _room_for(self, span):
        """The span's tensor, made where it has none. False (and span.error) where the memory for it is not there."""
        if span.tensor is not None or span.error is not None:
            return span.error is None
        import torch
        try:
            span.tensor = torch.empty(span.size, dtype=torch.uint8, device="cpu" if span.host else self.device)
        except (RuntimeError, MemoryError) as error:
            span.error = _bare(error)
            return False
        self._made.add(span)
        self._held[span.host] += span.size
        return True

    def _give_up(self, before=None):
        """Free what nobody took, each tensor's memory behind its copies, and read it again from there on. before: only
        the spans ahead of that place in the plan, which are then read where a take() asks for them."""
        for span in [span for span in self._made if not span.asked and (before is None or span.at < before)]:
            self._let_go(span)
            if before is None:
                self._at = min(self._at, span.at)

    def _let_go(self, span):
        """Free the span's tensor, its memory behind its copies: nothing of it is brought any more."""
        if span.event is not None:
            self._load_stream.wait_event(span.event)
        span.tensor = span.event = None
        span.brought, span.ready = 0, False
        self._made.discard(span)
        self._held[span.host] -= span.size

    # -- the thread ---------------------------------------------------------------------------------------------------
    def _run(self):
        slots, files = deque(), FileReads(DEPTH)
        try:
            if self._stream is not None:   # what this thread makes on the device belongs to the load's stream
                import torch
                torch.cuda.set_stream(self._load_stream)
            while True:
                with self._changed:
                    fill = None if self._ended else self._next()
                    while fill is None:
                        if self._ended:
                            return
                        self._idle = True
                        self._changed.wait()
                        self._idle = False
                        fill = None if self._ended else self._next()
                self._bring(fill, self._free_slot(slots, fill.used), files)
                fill = None   # it holds tensors the load has by now
        except BaseException as error:  # noqa: BLE001 - the takes that wait hear of it
            error.add_note("".join(traceback.format_tb(error.__traceback__)))   # the frames, as text
            with self._changed:
                self._failure = _bare(error)
                self._changed.notify_all()
        finally:
            files.close()
            for slot in slots:
                slot.free()

    def _free_slot(self, slots, size):
        """A slot of `size` bytes or more whose copies are done: the oldest, or a new one while there are fewer than
        SLOTS. One made for little is little: a small model's load locks no more memory than it reads."""
        slot = None
        if len(slots) == SLOTS or slots and slots[0].idle():
            slot = slots.popleft()
            if slot.event is not None:
                slot.event.synchronize()
            if slot.size < size:
                slot.free()
                slot = None
        if slot is None:
            slot = _Slot(SLOT if size > SLOT // 8 else size, self._stream is not None)
        slots.append(slot)
        return slot

    def _bring(self, fill, slot, files):
        """Read a fill into the slot and copy its parts to their tensors."""
        import torch

        def fails(ranges):
            """Read them; the error where they cannot be read."""
            try:
                files.read(fill.requests(slot.view, ranges))
            except OSError as error:
                return _bare(error)
        failed = {}   # path -> why its ranges cannot be read
        if fails(fill.ranges):
            failed = {found[0]: why for found in fill.ranges if (why := fails([found]))}
        event = None
        parts = [part for part in fill.parts if part[0].path not in failed]
        for span, tensor, begin, end, at in parts:
            if span.host:
                tensor[begin:end].copy_(slot.tensor[at:at + end - begin])
        if self._stream is not None and any(not part[0].host for part in parts):
            self._stream.wait_stream(self._load_stream)   # a tensor's memory may be what the load's work just left
            with torch.cuda.stream(self._stream):
                for span, tensor, begin, end, at in parts:
                    if not span.host:
                        tensor[begin:end].copy_(slot.tensor[at:at + end - begin], non_blocking=True)
            event = slot.event = self._stream.record_event()
        with self._changed:
            for span, _, _, end, _ in fill.parts:
                if span.path in failed:   # what waits is what the load may take
                    span.error = failed[span.path]
                    if span in self._made:
                        self._let_go(span)
                    continue
                span.event, span.ready = None if span.host else event, end == span.size
            self._changed.notify_all()

    def _read(self, span):
        """The span read on the calling thread (after finish(), or where its reading failed)."""
        import torch
        data = torch.empty(span.size, dtype=torch.uint8)
        files = FileReads(1)
        try:
            files.read([(span.path, span.offset, data.numpy())])
        finally:
            files.close()
        return data if span.host else data.to(self.device)
