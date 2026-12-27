"""Triton kernels compiled ahead: the specializations an engine's earlier loads compiled, compiled again on threads
while the next load's plugins load, so its warm requests find them compiled.

A Triton kernel compiles on its first call with each new mix of argument types and constants (a specialization), on
the thread that calls it, one after another: a 35B MoE engine's first start compiled 102 in its warm requests, 33 s of
them, its kernels' modules imported half a minute to two minutes before. Core's compile recording keeps each
specialization (crit_plugins.compiles, Triton's specialization_data), crit_plugins.kernels records them beside the
engine's kernel order (a package carries them: kernels.carry), and the next load that builds kernels compiles each
once those builds are done and its kernel's module is imported, a few at once, until the load's end:

    ahead = start(entries, device, after)   # entries: the record's ({"kernel", "data"} each, entry()); after():
    ...                                     # whether to begin (the builds a plugin waits for have the cores first)
    ahead.finish()                          # the load's end: what is queued is dropped, what runs ends

A load that builds no kernel is warm: Triton's cache holds its compiles, its warm requests read them (after the
engine serves, where its checks are kept), and compiling ahead would only take the load's own thread's turns
(that engine's warm start: 17.4 s with them read ahead, 14.7 without), so it compiles nothing ahead.

Once a load's kernel packages are built, a process for each kernel, which asks no device, compiles the record's
specializations of it into Triton's cache folder (compile_built, crit_plugins.kernels._compile_triton), so the ones
here mostly read them from there instead of compiling beside the load's own Python on its threads.

A compile here only fills Triton's caches (the kernel's in-process cache and Triton's cache folder) the way the
kernel's first call would: one that fails, or a kernel called while it compiles, compiles on its call as before. A
record names a kernel without the tag of its module's top package (a kernel build's hash, a plugin's folder hash), so
a record made by another build or on another machine names the same kernels; a specialization for another GPU
(Triton's target) is skipped.
"""
import json
import os
import re
import sys
import threading

PREFIX = "crit-triton-ahead"   # the threads' names: Core's compile recording keeps none of their compiles
_TAG = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*?)_[0-9a-f]{12,}$")   # paged_kv_attention_d28f712f58a85f73


def name(kernel):
    """A kernel's "module:qualname" (Triton's registry key) without its top package's tag."""
    module, _, qualname = kernel.partition(":")
    top, dot, rest = module.partition(".")
    return _TAG.sub(r"\1", top) + f"{dot}{rest}:{qualname}"


def entry(kernel, data):
    """The record of one compile: its kernel ("module:qualname", name()) and Triton's specialization_data, a JSON text
    kept as text (its signature is in the kernel's argument order, which a record written with sorted keys would lose),
    without the kernel's name (the loading process's own goes in), with a constant's kernel untagged, and with no
    libdevice of Triton's own (the compiling machine's goes in, as it does for any kernel that names none)."""
    data = json.loads(data)
    data.pop("name", None)
    data["constant_vals"] = [{"jit_function": name(v["jit_function"])} if isinstance(v, dict) and "jit_function" in v
                             else v for v in data.get("constant_vals") or []]
    options = data.get("options")
    if isinstance(options, dict) and options.get("extern_libs"):
        triton = os.path.dirname(getattr(sys.modules.get("triton"), "__file__", "") or "")
        kept = [lib for lib in options["extern_libs"]
                if not (lib[0] == "libdevice" and triton and str(lib[1]).startswith(triton))]
        options["extern_libs"] = kept or None
    return {"kernel": name(kernel), "data": json.dumps(data)}


def registry():
    """Triton's kernels by "module:qualname" (every @triton.jit function registers itself), None before Triton is
    imported or where it keeps none."""
    jit = sys.modules.get("triton.runtime.jit")
    return getattr(jit, "_triton_jit_function_registry", None)


def kernels():
    """The kernels this process has, by name() (None: no Triton here, so none is known)."""
    found = registry()
    return None if found is None else {name(key) for key in list(found)}


def _target():
    """Triton's target of the current device as a specialization states it, or None."""
    try:
        return dict(sys.modules["triton.runtime.driver"].driver.active.get_current_target().__dict__)
    except Exception:  # noqa: BLE001 - no device or another Triton: no specialization is compiled
        return None


class Ahead:
    """The compiles of one load: a thread that waits for each kernel's module, a pool that compiles."""

    def __init__(self, entries, device=None, workers=None, after=None):
        from .host import current
        self._entries, self._futures, self._after = list(entries), [], after
        self._stop = threading.Event()
        self._index = _index(device)
        self._pool = current().background(PREFIX, "compile", workers or max(1, min(4, (os.cpu_count() or 4) // 3)))
        self._running = current().background(PREFIX, "wait").serve(self._run)

    def _run(self):
        while self._after is not None and not self._after() and not self._stop.wait(0.2):
            pass
        pending, seen, target = self._entries, -1, None
        while pending and not self._stop.is_set():
            found = registry()
            if found is None or len(found) == seen:
                self._stop.wait(0.1)
                continue
            seen = len(found)
            target = target or _target()
            if target is None:
                continue
            names = {name(key): key for key in list(found)}
            left = []
            for item in pending:
                data = _actual(item, names, target)
                if data is False:
                    continue   # another GPU's
                if data is None:
                    left.append(item)
                else:
                    try:
                        self._futures.append(self._pool.submit(_compile_on, self._index, found[names[item["kernel"]]],
                                                               data))
                    except RuntimeError:   # the pool shut down or broke: the kernels compile on their calls
                        return
            pending = left
            self._stop.wait(0.1)

    def finish(self):
        """The load's end: no kernel is waited for, a compile not begun is dropped, the ones running end. Returns
        {"compiled", "failed", "dropped"}: the specializations compiled, the ones whose compile failed, the ones not
        compiled (queued, or their kernel's module not imported). Idempotent."""
        self._stop.set()
        self._running.exception()   # waits for its end
        self._pool.shutdown(wait=True, cancel_futures=True)
        done = [f.exception() is None and f.result() for f in self._futures if not f.cancelled()]
        return {"compiled": sum(done), "failed": len(done) - sum(done), "dropped": len(self._entries) - len(done)}


def _actual(item, names, target):
    """The entry's specialization_data (text) for this process's kernel (its name, its constants' kernels); None while a
    kernel it names is not imported, False for another GPU's."""
    if item.get("kernel") not in names:
        return None
    try:
        data = json.loads(item["data"])
    except (KeyError, TypeError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("target") != target:
        return False
    values = []
    for value in data.get("constant_vals") or []:
        if isinstance(value, dict) and "jit_function" in value:
            if value["jit_function"] not in names:
                return None
            value = {"jit_function": names[value["jit_function"]]}
        values.append(value)
    module, _, qualname = names[item["kernel"]].partition(":")
    return json.dumps(dict(data, name=f"{module}.{qualname}", constant_vals=values))


def _index(device):
    """The CUDA device index of `device` (a torch.device or its text), None for the current one."""
    if isinstance(device, str):
        return int(device[5:]) if device.startswith("cuda:") and device[5:].isdigit() else None
    index = getattr(device, "index", None)
    return index if isinstance(index, int) else None


def _compile_on(index, kernel, data):
    """_compile() with the engine's device as the thread's current one (Triton compiles for that one's target)."""
    _on_device(index)
    return _compile(kernel, data)


def _on_device(index):
    """The compiling thread's current device: the engine's."""
    if index is not None:
        try:
            import torch
            torch.cuda.set_device(index)
        except Exception:  # noqa: BLE001, S110 - a compile for another target fails, and is left
            pass


def _compile(kernel, data):
    try:
        kernel.preload(data)
        return True
    except Exception:  # noqa: BLE001 - the kernel compiles on its first call, as without a record
        return False


def of_package(entries, package, capability):
    """The entries (entry() each) of kernels in a module of `package` (a kernel package's name, untagged) for a GPU
    of `capability` ('12.0'), for compile_built."""
    major, _, minor = str(capability).partition(".")
    try:
        arch = int(major) * 10 + int(minor or 0)
    except ValueError:
        return []
    found = []
    for item in entries or ():
        if not (isinstance(item, dict) and isinstance(item.get("kernel"), str) and isinstance(item.get("data"), str)):
            continue
        if item["kernel"].partition(":")[0].partition(".")[0] != package:
            continue
        try:
            target = json.loads(item["data"]).get("target")
        except (AttributeError, ValueError):
            continue
        if isinstance(target, dict) and target.get("backend") == "cuda" and target.get("arch") == arch:
            found.append(item)
    return found


class _Recorded:
    """Triton's driver in a process that asks no device (a kernel build's): the GPU the specializations name."""

    def __init__(self, target):
        self.target = target

    def get_current_device(self):
        return 0

    def get_current_target(self):
        return self.target


def compile_built(folder, package, entries, workers=None):
    """Compiles `entries` (of_package's) of the kernel built in `folder` as the module `package` (crit_kernels.build's
    build), in a process of its own (crit_plugins.kernels._compile_triton), into Triton's cache folder: the engine's
    compiles of them (an Ahead's, a first call's) then read them from there. The process asks no device: Triton's
    driver there answers the GPU the entries were recorded on. Returns how many compiled; one that fails (a constant
    naming another package's kernel) compiles in the engine as before."""
    import concurrent.futures
    import importlib
    entries = [item for item in entries or () if isinstance(item, dict) and isinstance(item.get("kernel"), str)]
    if not entries:
        return 0
    try:
        recorded = json.loads(entries[0]["data"])["target"]
        from triton.backends.compiler import GPUTarget
        from triton.runtime.driver import driver
        driver.set_active(_Recorded(GPUTarget(recorded["backend"], recorded["arch"], recorded["warp_size"])))
        from crit_kernels.build import import_build
        import_build(folder, package)   # as load_kernel does: its library, the kernel core's Triton helpers
        top = _TAG.sub(r"\1", package)
        for module in dict.fromkeys(item["kernel"].partition(":")[0] for item in entries):
            if module.partition(".")[0] == top:
                importlib.import_module(package + module[len(top):])
    except Exception:  # noqa: BLE001 - no Triton, a module that does not import here: the engine compiles them
        return 0
    found = registry() or {}
    names = {name(key): key for key in list(found)}

    def one(item):
        data = _actual(item, names, recorded)
        return bool(data) and _compile(found[names[item["kernel"]]], data)
    with concurrent.futures.ThreadPoolExecutor(workers or max(1, min(4, (os.cpu_count() or 4) // 3))) as pool:
        return sum(pool.map(one, entries))


def compiled():
    """The Triton cache folders of every kernel this process compiled or read from Triton's cache (its kernels'
    in-process caches): what a package carries of them (kernels.carry_compiled)."""
    from pathlib import Path
    found = set()
    for kernel in list((registry() or {}).values()):
        for caches in list(getattr(kernel, "device_caches", {}).values()):
            for made in list(caches[0].values()) if caches and isinstance(caches[0], dict) else ():
                paths = list((getattr(made, "metadata_group", None) or {}).values())
                if paths:
                    found.add(Path(paths[0]).parent)
    return sorted(found)


def seed(folder, cache):
    """Copies the Triton cache entries `folder` holds (a package's: kernels.carry_compiled) that Triton's cache folder
    `cache` lacks into it, each group file naming its files' new paths (Triton's name them by path). Returns the
    entries' names copied: a compile whose name is one of them (Triton's hash of its source, its options, Triton's
    version and the GPU) then reads it instead of compiling."""
    import shutil
    from pathlib import Path
    folder, cache = Path(folder), Path(cache)
    copied = []
    try:
        entries = sorted(entry for entry in folder.iterdir() if entry.is_dir())
    except OSError:
        return copied
    cache.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        target = cache / entry.name
        if target.exists():
            continue
        stage = cache / f".{entry.name}.tmp{os.getpid()}"   # (a dotted name: no entry of the cache's yet)
        shutil.rmtree(stage, ignore_errors=True)
        try:
            shutil.copytree(entry, stage)
            for group in stage.glob("__grp__*"):
                data = json.loads(group.read_text(encoding="utf-8"))
                data["child_paths"] = {name: str(target / Path(path).name)
                                       for name, path in (data.get("child_paths") or {}).items()}
                group.write_text(json.dumps(data), encoding="utf-8")
            stage.rename(target)
            copied.append(entry.name)
        except (OSError, ValueError, AttributeError):   # another process copied it, or a bad entry: Triton compiles
            shutil.rmtree(stage, ignore_errors=True)
    return copied


def start(entries, device=None, workers=None, after=None):
    """An Ahead compiling `entries` (the record's, entry() each) for the engine on `device` once after() (if given)
    is true, or None: no entries."""
    entries = [e for e in entries or () if isinstance(e, dict) and isinstance(e.get("kernel"), str)
               and isinstance(e.get("data"), str)]
    return Ahead(entries, device, workers, after) if entries else None
