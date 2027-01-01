"""An engine's start, timed: where the seconds of a load go, and what it had to build first.

Starting an engine should take seconds, not minutes: every kernel, extension and plugin store a load builds is kept
in a cache and reopened by the next start (crit's kernel cache, Triton's, torch's extensions, the plugin cache). Core's
loader times each step of its load and counts what it added to those caches, and the engine's telemetry carries it
(`load.start`), so crit serve prints it, crit run serve --check judges it and crit Eval records it as a result:

    {"seconds": 41.2,                                   # Core's load, start to the engine's return
     "phases": {"resolve": 0.1, "plugins": 30.4, "checks": 0.6, "open": 0.2, "warm": 8.9, "settle": 1.0},
     "plugins": {"<model plugin>": 22.0, "<sampler>": 6.1, ...},   # each plugin's import and factory
     "built": {"crit_kernels": 2, "triton": 14, "plugin_cache": 0},     # new entries in each cache, where it is known
     "carried": {"crit_kernels": 11, "triton": 98},     # new entries copied from the package's compiled kernels
     "cold": True,                                      # the load built something: a later start reopens it
     "file_bytes": 458362908, "budget_seconds": 30.0,   # read from files, and what a warm start may take with them
     "reads": {"taken": 521, "ahead": 519, "bytes": 458362908, "waited_s": 0.02},   # tensors the load took from files,
                                                        # those there before it asked (crit_plugins.load_reads)
     "prepared": {"<plugin>": {"found": 40}}}           # tensors kept across starts (crit_plugins.prepared)

A start that builds nothing is warm; a warm start that still takes minutes rebuilds or recomputes something it could
keep. cache_folders names the caches; a folder that cannot be found is left out of `built`. An entry copied from the
compiled kernels the engine's package carries (crit_plugins.kernels.carried) is no build: `carried` counts those
(only where there are some).
"""
import os
from pathlib import Path

from crit_core import clock

# A warm start's budget: crit run serve --check and crit Eval say when a start that built nothing took longer. Its
# files' reading is in it up to HELD_BYTES; a start that has more to read (the experts a mixture keeps in host memory)
# may take a second for each READ_RATE bytes past them. An NVMe drive reads three to six times as fast into memory the
# host has at hand, and about at this rate where the host has to find the memory first (WSL just after another engine's
# close: 57 GiB of experts in 50 s, in 15 on a host at rest).
WARM_BUDGET_SECONDS = 30.0
HELD_BYTES = 16 << 30
READ_RATE = 1 << 30


def cache_folders(plugin_cache=None):
    """name -> the folder of each cache a load may add to: crit's kernels (CRIT_KERNEL_CACHE, else the cache home's),
    Triton's (TRITON_CACHE_DIR, else ~/.triton/cache), torch's extensions (TORCH_EXTENSIONS_DIR, where set or torch's
    builder is already imported) and the plugin cache the load is given (None: none)."""
    from crit_core import cache_home
    found = {"crit_kernels": Path(os.environ.get("CRIT_KERNEL_CACHE") or cache_home("kernels")),
             "triton": Path(os.environ.get("TRITON_CACHE_DIR") or Path.home() / ".triton" / "cache")}
    extensions = os.environ.get("TORCH_EXTENSIONS_DIR")
    if not extensions:
        try:
            from crit_plugins.compiles import _extension, _extension_root
            extensions = _extension_root(_extension())
        except ImportError:   # no builder installed: not counted
            extensions = None
    if extensions:
        found["torch_extensions"] = Path(extensions)
    if plugin_cache:
        found["plugin_cache"] = Path(plugin_cache)
    return found


# The caches that keep each item in a folder per plugin: their items are the names one level further down.
NESTED = ("plugin_cache",)


def _entries(folder, nested=False):
    """The names under `folder` (with `nested`, those under each of its folders too), or an empty set where there is
    none. Kernel caches keep one folder per build, the plugin cache a folder per plugin; a name starting with a dot is
    a cache's own housekeeping (crit's kernel cache's build locks and precompiled headers), not a build."""
    names = set()
    try:
        with os.scandir(folder) as top:
            for entry in top:
                if entry.name.startswith("."):
                    continue
                names.add(entry.name)
                if nested and entry.is_dir(follow_symlinks=False):
                    try:
                        names.update(f"{entry.name}/{inner}" for inner in os.listdir(entry.path))
                    except OSError:
                        pass
    except OSError:
        pass
    return names


def _file_bytes():
    try:
        from crit_plugins.host.files import read_bytes
    except ImportError:   # no plugins half: nothing counts the reads
        return 0
    return read_bytes()


def warm_budget(file_bytes):
    """The seconds a warm start that reads `file_bytes` from files may take."""
    return WARM_BUDGET_SECONDS + max(0, int(file_bytes) - HELD_BYTES) / READ_RATE


def budget_of(start):
    """The warm budget of a start (a report): its own, or the plain one where it has none."""
    return float((start or {}).get("budget_seconds") or WARM_BUDGET_SECONDS)


class Start:
    """One load's clock and its caches' entries when it began. lap(name) ends a phase: the seconds since the last lap
    (or the start) are `name`'s; plugin(id, seconds) records one plugin's import and factory; report() is the start
    as the module describes it. load_checks: 1 once the load ran the checks and sizing requests that every later start
    of the engine takes as done (crit_core.start_record), which counts as built."""

    def __init__(self, plugin_cache=None, clock=clock.now):
        self.clock = clock
        self.began = self.last = clock()
        self.phases, self.plugins = {}, {}
        self.load_checks = 0
        self.folders = cache_folders(plugin_cache)
        self.before = {name: _entries(folder, name in NESTED) for name, folder in self.folders.items()}
        self.read_before = _file_bytes()

    def lap(self, name):
        now = self.clock()
        self.phases[name] = self.phases.get(name, 0.0) + now - self.last
        self.last = now

    def plugin(self, plugin_id, seconds):
        self.plugins[plugin_id] = self.plugins.get(plugin_id, 0.0) + seconds

    def report(self):
        try:
            from crit_plugins.kernels import carried
            copied = carried()
        except ImportError:   # no plugins half: nothing was carried
            copied = {}
        new = {name: _entries(folder, name in NESTED) - self.before[name] for name, folder in self.folders.items()}
        built = {name: len(entries - copied.get(name, set())) for name, entries in new.items()}
        built["load_checks"] = self.load_checks
        found = {name: len(entries & copied.get(name, set())) for name, entries in new.items()}
        read = _file_bytes() - self.read_before
        return {"seconds": round(self.clock() - self.began, 3),
                "file_bytes": read, "budget_seconds": round(warm_budget(read), 1),
                "phases": {name: round(seconds, 3) for name, seconds in self.phases.items()},
                "plugins": {plugin_id: round(seconds, 3) for plugin_id, seconds in
                            sorted(self.plugins.items(), key=lambda item: -item[1])},
                "built": built, **({"carried": {k: v for k, v in found.items() if v}} if any(found.values()) else {}),
                "cold": any(built.values())}


def slowed(start):
    """Whether a start (a report) built something as it loaded: what its plugins timed is then a slower engine than any
    later start's. A start that only ran its load checks (load_checks) timed the engine as it is."""
    return any(count for name, count in start["built"].items() if name != "load_checks")


def over_budget(start, budget=None):
    """Whether a start (a report, or None) is warm and took longer than its budget (`budget` seconds where given): the
    one neither a cache nor its files' size explains."""
    budget = budget_of(start) if budget is None else budget
    return bool(start) and not start.get("cold") and float(start.get("seconds") or 0.0) > budget


def summary(start, total=None):
    """One line of a start: its seconds, cold or warm, its longest phases and plugins, what it built. total: the
    seconds from launch to ready where the caller measured more than Core's load (crit serve's process and files)."""
    if not start:
        return "no start measured"
    seconds = float(start.get("seconds") or 0.0)
    head = f"{total:.1f} s from launch ({seconds:.1f} s loading)" if total is not None else f"{seconds:.1f} s"
    phases = sorted((start.get("phases") or {}).items(), key=lambda item: -item[1])
    plugins = list((start.get("plugins") or {}).items())[:3]
    built = {name: count for name, count in (start.get("built") or {}).items() if count}
    parts = [", ".join(f"{name} {value:.1f} s" for name, value in phases[:4] if value >= .05)]
    if plugins:
        parts.append("plugins: " + ", ".join(f"{name} {value:.1f} s" for name, value in plugins))
    kind = ("cold, built " + ", ".join(f"{count} {name}" for name, count in built.items())) if built else "warm"
    carried = start.get("carried") or {}
    if carried:
        kind += ", carried " + ", ".join(f"{count} {name}" for name, count in carried.items())
    return f"{head}, {kind}" + "".join(f"; {part}" for part in parts if part)
