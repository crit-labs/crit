"""What an engine's starts find out and its later starts take over.

An engine starts again and again from the same files, with the same code, on the same device. Some of what a start
does only has to be done once, so Core keeps what came of it in crit's cache, one file an engine (start_record), and
the next start begins with it:

- `most`: the bytes the sizing requests' steps took, once the engine passed its first request's checks. A start that
  captures its graphs after the load takes both as done (crit_core.engine). They belong to the load's sizes (its
  context, its lanes, its longest prompt step): a start with others runs them once more.
- `decisions`: what the plugins' decisions were measured at (crit_plugins.decisions), so an engine measures each once. A
  decision's key holds the sizes it depends on. A start that built something (kernels, a plugin's stores) leaves none:
  it measured an engine slower than any later one.
- `reads`: what a start took from files, in order (LoadContext.reads), which the next one reads ahead of itself. It
  belongs to what decides which files a start reads (load_files). An engine that takes little is read as fast without:
  it keeps none.

The file is only a cache. One that cannot be read is an engine's first start, and one that cannot be written keeps
nothing.
"""
import hashlib
import json
import os
from pathlib import Path

START_RECORDS = "start-records"   # their folder in crit's cache
VERSION = 1
FILES = 256                       # the records kept, the last used
READS = 64 << 20                  # bytes taken from files from which on their order is kept
ORDERS = 4                        # the orders one record keeps, the last written


class StartRecord:
    """One engine's record: what the file at `path` holds (None: no file, and nothing is kept)."""

    def __init__(self, path=None):
        self.path = None if path is None else Path(path)
        self.decisions, self._reads, self._most = [], {}, {}
        if self.path is None:
            return
        from crit_plugins.decisions import by_name
        try:
            found = json.loads(self.path.read_text(encoding="utf-8"))
            if found["version"] == VERSION:
                by_name(found["decisions"], self.path)
                most = {str(sizes): {str(kind): int(took) for kind, took in steps.items()}
                        for sizes, steps in found["most"].items()}
                reads = {start: [(str(files[file]), int(offset), int(size), bool(host))
                                 for file, offset, size, host in spans]
                         for start, (files, spans) in found["reads"].items()}
                self.decisions = [row for row in found["decisions"] if "measurement" in row]
                self._reads, self._most = reads, most
                os.utime(self.path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
            pass

    def most(self, sizes):
        """{kind of step: bytes} of an earlier start with these sizes (load_sizes), or None."""
        return self._most.get(sizes)

    def keep_most(self, sizes, most):
        self._keep(most={**self._most, sizes: dict(most)})

    def keep_decisions(self, rows):
        self._keep(decisions=list(rows))

    def reads(self, start):
        """What the last such start (load_files) took from files, [(path, offset, size, host)]; empty where none did."""
        return self._reads.get(start, [])

    def keep_reads(self, start, order):
        reads = {other: kept for other, kept in self._reads.items() if other != start}
        if sum(size for _, _, size, _ in order) >= READS:
            reads[start] = list(order)
        self._keep(reads=dict(list(reads.items())[-ORDERS:]))

    def _keep(self, most=None, decisions=None, reads=None):
        """Write the file where this changes what it holds."""
        now = (self._most, self.decisions, self._reads)
        new = tuple(old if given is None else given for old, given in zip(now, (most, decisions, reads)))
        if self.path is None or new == now:
            return
        self._most, self.decisions, self._reads = new
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            part = self.path.with_suffix(f".{os.getpid()}.part")
            part.write_text(json.dumps({"version": VERSION, "most": self._most, "decisions": self.decisions,
                                        "reads": {start: _by_file(order) for start, order in self._reads.items()}}),
                            encoding="utf-8")
            part.replace(self.path)
            kept = sorted(self.path.parent.glob("*.json"), key=lambda path: path.stat().st_mtime)
            for path in kept[:-FILES]:
                path.unlink(missing_ok=True)
        except OSError:
            pass


def _by_file(order):
    """An order with each file's path once: [paths, [(its place among them, offset, size, host)]]."""
    files = {path: at for at, path in enumerate(dict.fromkeys(path for path, *_ in order))}
    return list(files), [(files[path], offset, size, int(host)) for path, offset, size, host in order]


def load_files(context):
    """What decides which files a load reads, as text: the folder its plugins keep theirs in, and whether it drafts."""
    return json.dumps([context.cache and str(context.cache), context.speculative])


def load_sizes(context):
    """What the sizes of a load's steps depend on, as text: `context` the load's LoadContext once its plugins are made."""
    steps = context.steps
    return json.dumps([context.context_tokens, steps.cap, context.speculative, context.memory.headroom, steps.largest()])


def _files(root, pattern="*"):
    """The files under `root` (`root` itself where it is one), each with its size and modification time."""
    root = Path(root)
    found = sorted(root.rglob(pattern)) if root.is_dir() else [root]
    return [(str(path), info.st_size, info.st_mtime_ns) for path in found
            if "__pycache__" not in path.parts and path.is_file() for info in (path.stat(),)]


def start_record(package, model, configuration, context):
    """The StartRecord of the engine that a load with this LoadContext makes. An engine is the package's and the model
    folder's files, the configuration, its kernels' tuning, crit's code (Core, the plugin library, the kernels' sources,
    Core's native library), torch, the device (its name and memory) and the switches in the environment (a CRIT_
    variable with a number: CRIT_PDL=0 tries another way of launching; a test's share of the device,
    crit_plugins.memory.BALLAST). A change of any of them is another engine, whose first start finds nothing."""
    try:
        import torch
        import crit_plugins
        from crit_core import cache_home
        from crit_core.native import step_library
        from crit_plugins.memory import BALLAST
        try:
            from crit_kernels.build import search_roots
            kernels = search_roots()
        except ImportError:   # Core without the kernel library
            kernels = []
        device = str(context.device)
        if device.startswith("cuda") and torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(torch.device(device))
            device = (device, properties.name, properties.total_memory, torch.version.cuda)
        library, tuning = step_library(), context.policy.tuning_folder()
        code = [_files(Path(file).parent, "*.py") for file in (__file__, crit_plugins.__file__)]
        engine = (_files(package), _files(model), json.dumps(configuration, sort_keys=True, default=str), code,
                  [_files(folder) for folder in kernels], _files(library) if library else None,
                  _files(tuning) if tuning else None, torch.__version__, device,
                  sorted((name, value) for name, value in os.environ.items()
                         if name.startswith("CRIT_") and value.isdigit() or name == BALLAST))
        name = hashlib.sha256(repr(engine).encode("utf-8")).hexdigest()
        return StartRecord(cache_home(START_RECORDS) / f"{name}.json")
    except (OSError, RuntimeError, AttributeError):
        return StartRecord()
