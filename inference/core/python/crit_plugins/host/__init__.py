"""The host's processors, one object a process: who runs where, the worker pool, and the work the host does inside a
device's stream.

An engine's threads share one machine: the workers that compute what the device does not hold, the thread that
answers the device's doorbells, the loop that drives the device. Left to each plugin, every one starts its own pool
and picks its own cores, and the threads of an engine outnumber them. So the host is one object, as a device's
memory is (crit_plugins.memory):

    host = current()                  # the process's host; LoadContext.host
    host.cores                        # the physical cores this process may run on: the first logical CPU of each
    host.plan()                       # {"service", "workers", "helpers", "torch"}: who runs where
    pool = host.pool()                # the worker pool: one a process, for Core and every plugin
    pool.run(tasks, fn)               # fn(i) for i in range(tasks), from Python (tests and slow paths)
    entry, handle = pool.native       # what a plugin's native library runs its batches on (pool.h's PoolRef)
    handoff = host.handoff(device, owner, name, slots, payload_bytes, serve, context)
    lane = host.background(owner, name)      # a thread that computes beside the engine and yields to it (lanes.py)
    lane = host.readers(owner, name, depth)  # threads that wait in the kernel, for reads a step waits for
    start, join = host.native_threads # what a plugin's native library starts its threads through (threads.h)
    reads = host.reads(owner, path)   # one file read at a queue depth, past the page cache (files.py)
    host.price(device, ways)          # what each way of doing one piece of a step's work costs the device's stream
    host.report()                     # an engine's telemetry "host"

The plan. The first physical core is the service's: the thread that answers the device's doorbells and runs their
jobs, which is also the caller of every batch such a job hands to the pool. Each other core has one worker, pinned
to it (Linux). Nothing else of the engine computes on the host while the device waits for a job, so a job has every
core, each once: every other thread is a helper. The helpers' CPUs are the service core's other hardware threads (the
last worker's CPU where a core has one thread), and torch computes with as many threads as there are cores.

Helpers (lanes.py, threads.h). Every thread a plugin, a model plugin or Core needs beside those is a lane's: background()
for work that computes, readers() for reads a step waits for, native_threads for a plugin's native code. While no batch
and no job runs, a helper runs on any CPU. The moment one does, the helpers that compute are moved to the helpers' CPUs,
and back 50 ms after the last. No plugin starts a thread, makes a pool, sets torch's thread count or pins a thread
(docs/SYSTEMS.md#cpu-host).

Prices (price.py). What a piece of CPU work costs an engine is what it adds to the device's stream on the path the
engine takes, not what the CPU takes for it: a job computed while the device does the layer's other work costs its post
and its read alone. price() times whole ways of doing the same piece against each other, on the stream, in turns.

The pool (pool.h). One batch at a time, claimed by the workers and the caller without a lock; batches of different
callers run one after the other. Its size is the plan's: the first pool() may size it (workers, pin; without pin
the service thread is not pinned either), and what it is serves everyone after that, since any split of a batch
gives the same result. Native code built apart from Core
runs on it through the two addresses of `native`.

Handoffs (handoff.h, handoff_device.cuh). Work the device decides and the host does inside one CUDA stream, captured
graphs included: a kernel writes a job into a slot's payload (mapped pinned memory) and raises its doorbell, the
service thread runs the handler (a C function of a host library) and answers, and the stream's join waits for the
answer where the device reads the result. The join is the cheaper capturable one measured on the device
(joins(device)): the driver's stream wait, or a one-thread poll kernel. A plugin's kernels post and read through
handoff_device.cuh (INCLUDE is its folder) with the slot's device addresses, words(slot). A stream's wait has no
clock, so a job that never returned would hang the device for good: a second thread of the service watches, and a
job that runs past the job budget (JOB_BUDGET_MS, job_budget()) fails its handoff. Its waits are answered at once,
failed() says why, and the owner stops serving instead of hanging.

File reads (files.py). A tier that keeps bytes of a file larger than host memory reads it through reads(): positioned
reads from a few threads at once, each with its own handle, opened past the OS's page cache where the file system
allows, so the drive works at a queue depth and nothing is held twice. Those threads wait in the kernel and compute
nothing: they are no workers of the pool and are pinned nowhere.

Memory a device reads (mapped.py). A tier that keeps bytes in host memory for the device to read over the link maps and
registers them through `crit_plugins.host.mapped`, one module for the expert store and the lookup tables alike.

Backends. The plan and the pool know no device. A handoff's device side (the mapped memory, the post and the join)
is a runtime service of the device's backend: CUDA is the one built today, handoff() raises NativeUnavailable for a
device of any other, and another backend brings its own behind the same call.

Core's native code for all of this is built on this machine at first use (crit_plugins.native): the pool by the
system's C++ compiler, the handoff by torch's extension builder for the device's architecture. Where the pool does
not build, pool() raises NativeUnavailable and the plan is empty; where the handoff does not, handoff() raises it.
"""
import ctypes
import os
import sys
import threading
import weakref
from pathlib import Path

from ..native import NativeUnavailable, built, extension, library
from .files import Reads, write_memory
from .lanes import BACKGROUND, READS, Lane
from .price import price

HERE = Path(__file__).resolve().parent
INCLUDE = HERE   # pool.h (PoolRef) and handoff_device.cuh, for a plugin's native code
SPIN_US, SPIN_MAX_US = 100, 3000          # a worker spins as long as the recent gaps between batches, within these
# The service spins this long after a job, then sleeps this long a pass. Longer than the gaps between the jobs of an
# engine that decodes (a step whose layers all hit posts none), because a sleep of 50 us can take the scheduler of a
# virtual machine milliseconds, and the device stands still for all of it.
IDLE_AFTER_US, IDLE_SLEEP_US = 20000, 50
JOB_BUDGET_MS = 20000                     # a handoff's job that runs longer fails the handoff: the device waits no more
MAX_CPUS = 4096
TASK = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t)


def memory_bytes():
    """The host's memory in bytes: {"total": its physical memory, "available": what a process can take that the OS
    can back, "binding": which observation set it}, 0 (and binding None) where the OS does not say. available is the
    tightest of Core's host memory observations (crit_plugins.host.memory: memory obtainable without paging, the
    commit headroom where the OS enforces commit, the cgroup's headroom), so every host allocation sized from it, Core's
    and the plugins', is one the OS admits."""
    from .memory import observe, parse_meminfo
    total = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            total = parse_meminfo(f.read()).get("MemTotal", 0)
    except OSError:
        if os.name == "nt":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                            ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                            ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]
            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total = int(status.total)
    limits = observe().limits()
    binding = min(limits, key=lambda k: (limits[k], k)) if limits else None
    return {"total": total, "available": limits[binding] if binding else 0, "binding": binding}


def _declare(lib):
    lib.crit_pool_create.restype = ctypes.c_void_p
    lib.crit_pool_create.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.crit_pool_destroy.restype = None
    lib.crit_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.crit_pool_run.restype = ctypes.c_int
    lib.crit_pool_run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, TASK, ctypes.c_void_p]
    lib.crit_pool_stats.restype = None
    lib.crit_pool_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.crit_host_core_leaders.restype = ctypes.c_int
    lib.crit_host_core_leaders.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.crit_host_pin_thread.restype = ctypes.c_int
    lib.crit_host_pin_thread.argtypes = [ctypes.c_int]
    lib.crit_host_core_siblings.restype = ctypes.c_int
    lib.crit_host_core_siblings.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.crit_host_threads_plan.restype = None
    lib.crit_host_threads_plan.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.crit_host_thread_enter.restype = ctypes.c_int
    lib.crit_host_thread_enter.argtypes = [ctypes.c_int64, ctypes.c_int]
    lib.crit_host_thread_leave.restype = None
    lib.crit_host_thread_leave.argtypes = [ctypes.c_int64]
    lib.crit_host_claim_cores.restype = None
    lib.crit_host_claim_cores.argtypes = []
    lib.crit_host_threads_stats.restype = None
    lib.crit_host_threads_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    return lib


class Pool:
    """The process's worker pool (pool.h): one worker per CPU of `cpus`, pinned to it where it is >= 0."""

    def __init__(self, lib, cpus, spin_us=SPIN_US, spin_max_us=SPIN_MAX_US):
        self.lib, self.cpus = lib, [int(c) for c in cpus]
        array = (ctypes.c_int * max(1, len(self.cpus)))(*self.cpus)
        self.handle = lib.crit_pool_create(array, len(self.cpus), int(spin_us), int(spin_us), int(spin_max_us))
        if not self.handle:
            raise NativeUnavailable("the host's worker pool did not start its threads")

    @property
    def workers(self):
        return len(self.cpus)

    @property
    def native(self):
        """(the address of the pool's C entry, the pool): pool.h's PoolRef, for native code built apart from Core."""
        return ctypes.cast(self.lib.crit_pool_run, ctypes.c_void_p).value, int(self.handle)

    def run(self, tasks, task):
        """task(i) for i in range(tasks) on the workers and the calling thread; returns when all have finished and
        raises the first exception a task raised. Python tasks hold the interpreter's lock one at a time: this is
        for tests and paths where the tasks release it (native calls). The tasks run with the caller's engine policy
        active (crit_plugins.policy.carried): the pool's threads serve every engine of the process."""
        from ..policy import carried
        errors = []
        task = carried(task)

        def one(_, index):
            try:
                task(index)
            except BaseException as error:   # noqa: BLE001 - raised below, on the caller's thread
                errors.append(error)

        self.lib.crit_pool_run(self.handle, int(tasks), TASK(one), None)
        if errors:
            raise errors[0]

    def stats(self):
        values = (ctypes.c_uint64 * 3)()
        self.lib.crit_pool_stats(self.handle, values)
        return {"workers": int(values[2]), "cpus": [c for c in self.cpus if c >= 0], "batches": int(values[0]),
                "wakes": int(values[1])}

    def close(self):
        if self.handle:
            self.lib.crit_pool_destroy(self.handle)
            self.handle = None


class Handoff:
    """Host work joined inside a device's stream (handoff.h): `slots` slots of `payload_bytes` bytes in mapped
    pinned memory, a handler that serves a posted slot on the host's service thread, and the join the device's
    stream waits in. Every call that touches the stream uses torch's current stream of the handoff's device, and
    but for an eager join each can be captured into a graph."""

    def __init__(self, host, native, device, label):
        self.host, self.native, self.device, self.label = host, native, device, label
        self.join_kind = native.join_kind()
        self.slots, self.payload_bytes, self.bytes = native.slots(), native.payload_bytes(), native.bytes()

    def words(self, slot):
        """The slot's device addresses (ready, done, status, payload): handoff_device.cuh's DeviceSlot, for the
        kernels that post its jobs and read their results."""
        return self.native.words(int(slot))

    def post(self, slot):
        """Raise the slot's doorbell from the stream (a one-thread kernel); a plugin's own kernel usually posts."""
        self.native.post(int(slot))

    def skip(self, slot):
        """The device answers the slot itself: no host work this time."""
        self.native.skip(int(slot))

    def join(self, slot):
        """The stream waits here until the slot is answered."""
        self.native.join(int(slot))

    def release(self):
        """Answer every pending and later doorbell as released (a shutdown, a stuck window): outputs of windows
        that saw it are invalid; rearm() starts the next window."""
        self.native.release()

    def rearm(self, timeout_ms=5000):
        return self.native.rearm(int(timeout_ms))

    def failed(self):
        """A handler that failed fails the handoff for good: every later doorbell is answered as failed."""
        return self.native.failed()

    def error(self):
        return self.native.error()

    def served(self):
        return self.native.served()

    def status(self):
        return {"join": self.join_kind, "slots": self.slots, "bytes": self.bytes, "served": self.served(),
                "failed": self.failed()}

    def close(self):
        """Answer every pending doorbell, let the device's streams drain, then give the slots back. Before the
        handler's library goes."""
        if self.native is None:
            return
        import torch
        self.native.release()
        torch.cuda.synchronize(self.device)
        self.host._left(self)
        self.native = None


def pool_library():
    """Core's host library (pool.cpp, threads.cpp), built here at its first use in a process or found built in crit_plugins.native's
    cache: host C++, the same whatever the device, which crit core build builds once an install
    (crit_plugins.native.core_libraries). NativeUnavailable where it does not build."""
    return _declare(library("crit_host", [HERE / "pool.cpp", HERE / "threads.cpp"], [HERE]))


def handoff_module():
    """Core's handoff (handoff_module.cu, handoff.cu), a torch extension for this machine's device, built at its first
    use in a process or found built: Core's, the same for every engine on the machine, which crit core build builds
    once an install. NativeUnavailable where it does not build."""
    return extension("crit_host_handoff", [HERE / "handoff_module.cu", HERE / "handoff.cu"], [HERE])


class Host:
    """The host's processors. cores: the first logical CPU of each physical core this process may run on (given
    for a test; read from the OS through the pool's library otherwise)."""

    def __init__(self, cores=None):
        self._lock = threading.RLock()
        self._building = threading.Lock()   # the library's build: what holds _lock (failures()) waits for no compile
        self._cores = None if cores is None else [int(c) for c in cores]
        self._given = cores is not None
        self._lib = self._why = None
        self._pool = None
        self._sized = None        # (workers, pin) the pool was made with
        self._module = None
        self._joins = {}          # device index -> the measured joins
        self._handoffs = {}       # owner/name -> Handoff
        self._reads = {}          # owner: path -> Reads
        self._budget_ms, self._service_pin, self._claim = JOB_BUDGET_MS, 0, 0
        self._service = None
        self._threads = threading.Lock()   # the lanes' threads, never held through a build or a measurement
        self._entered = {}        # a lane thread's OS id -> its role
        self._lanes = weakref.WeakSet()

    # -- the cores and the plan --------------------------------------------------------------------------------------
    def _library(self):
        """Core's host library (pool_library), built at first use; NativeUnavailable where it does not build. Built
        under a lock of its own, not _lock: an engine's health check (failures()) never waits for a compile."""
        with self._building:
            if self._lib is None:
                if self._why is not None:
                    raise NativeUnavailable(self._why)
                try:
                    lib = pool_library()
                except NativeUnavailable as error:
                    self._why = str(error)
                    raise
                with self._threads:   # the lanes that started before the library was there
                    self._lib = lib
                    for tid, role in self._entered.items():
                        lib.crit_host_thread_enter(tid, role)
            return self._lib

    @property
    def cores(self):
        if self._cores is None:   # read through the library, which may be built first: outside _lock
            try:
                lib = self._library()
                found = (ctypes.c_int * MAX_CPUS)()
                cores = list(found[:min(MAX_CPUS, lib.crit_host_core_leaders(found, MAX_CPUS))])
            except NativeUnavailable:
                cores = []
            with self._lock:
                if self._cores is None:
                    self._cores = cores
        return list(self._cores)

    def plan(self, workers=None, pin=None):
        """Who runs where: {"service": the CPU of the thread that answers the device's doorbells (None: not
        pinned), "workers": the pool's workers' CPUs (-1: a worker that is not pinned), "helpers": the CPUs every
        other thread of the engine that computes runs on while a batch or a job runs ([]: they are not moved),
        "torch": how many threads torch computes with}. workers: how many (None or -1: one per physical core but
        the service's); pin False pins and moves nothing. Where the OS does not name the cores, nothing is pinned and
        the workers are the hardware threads halved, less one."""
        cores = self.cores
        pin = True if pin is None else bool(pin)
        if workers is None or int(workers) < 0:
            workers = len(cores) - 1 if cores else max(0, (os.cpu_count() or 2) // 2 - 1)
        workers = max(0, int(workers))
        free = cores[1:] if pin else []
        return {"service": cores[0] if cores and pin else None,
                "workers": [free[i] if i < len(free) else -1 for i in range(workers)],
                "helpers": self._helpers(cores) if cores and pin else [],
                "torch": len(cores) or max(1, (os.cpu_count() or 2) // 2)}

    def _helpers(self, cores):
        """The service core's other hardware threads; the last core where it has none (or the cores were given)."""
        found, count = (ctypes.c_int * 64)(), 0
        if not self._given:
            count = self._library().crit_host_core_siblings(cores[0], found, 64)
        return list(found[:count]) or [cores[-1]]

    # -- the pool ----------------------------------------------------------------------------------------------------
    def pool(self, workers=None, pin=None):
        """The process's worker pool, made at the first call with the plan (workers, pin size it then). A later
        call gets the pool as it is, whatever it asks: one pool serves the process."""
        lib = self._library() if self._pool is None else None   # built outside _lock (_library)
        with self._lock:
            if self._pool is None:
                self._sized = (workers, pin)
                plan = self.plan(workers, pin)
                lib.crit_host_threads_plan((ctypes.c_int * max(1, len(plan["helpers"])))(*plan["helpers"]),
                                           len(plan["helpers"]))
                self._pool = Pool(lib, plan["workers"])
                torch = sys.modules.get("torch")
                if torch is not None and torch.get_num_threads() > plan["torch"]:
                    torch.set_num_threads(plan["torch"])   # one a core, not one a hardware thread
            return self._pool

    # -- every other thread ------------------------------------------------------------------------------------------
    def background(self, owner, name, threads=1):
        """A lane (lanes.py) of up to `threads` threads for `owner`'s work that computes beside the engine: it runs
        on any CPU while the host is quiet and leaves the workers' cores the moment a batch or a job needs them."""
        return self._lane(f"{owner}/{name}", threads, BACKGROUND)

    def readers(self, owner, name, depth):
        """A lane of up to `depth` threads that wait in the kernel: reads, mostly ones a step waits for. They
        compute nothing, so they stay where they are. A whole file is read through reads()."""
        return self._lane(f"{owner}/{name}", depth, READS)

    def _lane(self, label, threads, role):
        lane = Lane(self, label, threads, role)
        with self._threads:
            self._lanes.add(lane)
        return lane

    def _enter(self, role):
        """The calling thread is a lane's: listed for the library, which may be built later (a lane never waits for
        its compile)."""
        tid = threading.get_native_id()
        with self._threads:
            self._entered[tid] = role
            if self._lib is not None:
                self._lib.crit_host_thread_enter(tid, role)

    def _leave(self):
        tid = threading.get_native_id()
        with self._threads:
            if self._entered.pop(tid, None) is not None and self._lib is not None:
                self._lib.crit_host_thread_leave(tid)

    @property
    def native_threads(self):
        """(the address that starts a thread, the address that joins one): threads.h's ThreadsRef, for a plugin's
        native code built apart from Core (crit::host::Helper)."""
        lib = self._library()
        return tuple(ctypes.cast(entry, ctypes.c_void_p).value
                     for entry in (lib.crit_host_thread_start, lib.crit_host_thread_join))

    def price(self, device, ways, trials=24, busy=True):
        """What each of `ways` costs `device`'s stream (price.py)."""
        return price(device, ways, trials, busy)

    # -- handoffs ----------------------------------------------------------------------------------------------------
    def _handoff_module(self):
        with self._lock:
            if self._module is None:
                self._module = handoff_module()
            return self._module

    def joins(self, device):
        """The capturable joins of `device`, measured once a process: {"mapped", "stream_wait" (the driver's stream
        wait works in a captured graph), "stream_wait_us", "device_poll_us" (one post and join, None where not
        supported), "choice" (the cheaper: stream_wait, device_poll, or host_eager when neither), "detail"}."""
        import torch
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        with self._lock:
            if index not in self._joins:
                self._joins[index] = dict(self._handoff_module().measure_joins(index, 32, 50))
            return dict(self._joins[index])

    def handoff(self, device, owner, name, slots, payload_bytes, serve, context=0, join=None):
        """A handoff on `device`, listed as owner/name: `slots` slots of `payload_bytes` bytes, each served by
        serve, the address of a C function int(void* context, uint64 slot, void* payload, uint64 bytes,
        char* error, uint64 error_bytes) that returns 0 or 1 with the error's text. join: stream_wait, device_poll
        or host_eager; None takes the cheaper capturable one measured on the device. Raises NativeUnavailable where
        Core's handoff does not build."""
        import torch
        device = torch.device(device)
        if device.type != "cuda":
            raise NativeUnavailable(f"a handoff joins inside a CUDA stream: {device} has none")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with self._lock:
            module = self._handoff_module()
            kind = join or self.joins(device)["choice"]
            if self._service is None:   # the service thread's CPU and idle times, before its first handoff
                service = self.plan(*(self._sized or (None, None)))["service"]   # pinned as the pool's workers are
                pin = 0
                if service is not None:
                    try:
                        pin = ctypes.cast(self._library().crit_host_pin_thread, ctypes.c_void_p).value
                        self._claim = ctypes.cast(self._library().crit_host_claim_cores, ctypes.c_void_p).value
                    except NativeUnavailable:
                        service = None
                self._service = -1 if service is None else service
                self._service_pin = pin
                module.service(self._service, pin, IDLE_AFTER_US, IDLE_SLEEP_US, self._budget_ms, self._claim)
            label, n = f"{owner}/{name}", 1
            while label in self._handoffs:
                n += 1
                label = f"{owner}/{name}#{n}"
            native = module.Handoff(device.index, int(slots), int(payload_bytes), kind, int(serve), int(context))
            found = self._handoffs[label] = Handoff(self, native, device, label)
            return found

    def job_budget(self, milliseconds):
        """The longest a handoff's job may run before the service's watch fails its handoff and releases the
        device's waits (JOB_BUDGET_MS by default; 0: no watch). For every handoff of the process, from now on."""
        with self._lock:
            self._budget_ms = int(milliseconds)
            if self._service is not None:
                self._handoff_module().service(self._service, self._service_pin, IDLE_AFTER_US, IDLE_SLEEP_US,
                                               self._budget_ms, self._claim)

    def failures(self):
        """{owner/name: why} of the handoffs that failed (a handler that failed, a job past the job budget): what
        their windows computed since is invalid, and an engine that owns one stops serving."""
        with self._lock:
            handoffs = list(self._handoffs.items())
        return {label: handoff.native.error() for label, handoff in handoffs
                if handoff.native is not None and handoff.failed()}

    def _left(self, handoff):
        with self._lock:
            self._handoffs.pop(handoff.label, None)

    # -- file reads --------------------------------------------------------------------------------------------------
    def reads(self, owner, path, depth=None, direct=True):
        """Reads of the file at `path` for `owner` (files.py's Reads): positioned reads at a queue depth (8 by
        default), past the OS's page cache where the file system allows and direct asks. The owner closes it; the
        host's report lists it until then."""
        found = Reads(path, depth or 8, direct)
        with self._lock:
            self._reads[f"{owner}: {path}"] = found
        return found

    # -- what serves -------------------------------------------------------------------------------------------------
    def report(self):
        """The host as an engine's telemetry reads it: its cores and memory, the pool's workers and counters, the
        service thread's CPU, the lanes and how often their threads were moved off the workers' cores, each handoff's join and jobs, the measured joins, and what was built on this machine
        for it and for the plugins (crit_plugins.native's record)."""
        cores = len(self.cores)   # outside _lock: the first read builds the library
        with self._lock:
            out = {"cores": cores, "cpus": os.cpu_count() or 0, "memory": memory_bytes()}
            if self._pool is not None:
                out["pool"] = self._pool.stats()
            elif self._why is not None:
                out["pool"] = {"unavailable": self._why.splitlines()[0][:300]}
            if self._service is not None:
                out["service"] = {"cpu": self._service if self._service >= 0 else None,
                                  "job_budget_ms": self._budget_ms}
            with self._threads:
                lanes = {lane.label: lane.stats() for lane in self._lanes}
            if lanes:
                out["lanes"] = dict(sorted(lanes.items()))
            if self._lib is not None:
                counted = (ctypes.c_uint64 * 4)()
                self._lib.crit_host_threads_stats(counted)
                out["helpers"] = {"computing": int(counted[0]), "reading": int(counted[1]), "moved": int(counted[2])}
            if self._handoffs:
                out["handoffs"] = {label: handoff.status() for label, handoff in self._handoffs.items()}
            if self._joins:
                out["joins"] = {f"cuda:{index}": dict(found) for index, found in self._joins.items()}
            self._reads = {label: found for label, found in self._reads.items() if not found.closed}
            if self._reads:
                out["reads"] = {label: found.stats() for label, found in self._reads.items()}
            native = built()
            if native:
                out["native"] = native
            return out

    def close(self):
        """Stop the pool (a test's host): handoffs and whatever runs on the pool are their owners' to close first.
        The process's host is never closed: its threads end with the process."""
        with self._lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None


_current = None
_current_lock = threading.Lock()


def current():
    """The process's host."""
    global _current
    with _current_lock:
        if _current is None:
            _current = Host()
        return _current


__all__ = ["Handoff", "Host", "INCLUDE", "Lane", "NativeUnavailable", "Pool", "Reads", "current", "memory_bytes",
           "write_memory"]
