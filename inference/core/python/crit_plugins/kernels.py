"""The kernels plugins run that no provider ships: crit's own kernels, built on this machine from crit's kernel library.

crit's kernels are source in crit's kernels/ folder (kernels/techniques/<family>/<id>/, a kernel.json each), templates whose knobs
(warps, tiles, splits, loads in flight) a sweep tunes for a model on a GPU (crit kernels sweep). Nothing is downloaded:
a kernel compiles for the current GPU the first time a plugin asks for it (crit_kernels.build, cached after that), with
the tuning table of the engine (CRIT_KERNEL_TUNING, a folder of <kernel id>.json files the sweep wrote, or
use_tuning()) or, without one, the kernel's default knobs. A plugin computes with a provider first (torch, cuBLASLt
through torch, FlashInfer, fla, ...), then with a crit kernel, and last with its plain torch fallback when the kernel
cannot be built here (no CUDA toolkit, an architecture it does not cover, crit's kernels package not installed).

A plugin declares each kernel it loads in its plugin.json:

    "kernels": [{"name": "grouped-experts", "fallback": "the same arithmetic in torch"}]

(name: the kernel's id in crit's library; fallback, required, says what the plugin runs without it; backend, optional,
the build it loads where that is not torch's own device backend), and asks for it once, when it is created, by name
from its own folder:

    from pathlib import Path
    from crit_plugins.kernels import load_kernel
    grouped = load_kernel("grouped-experts", folder=Path(__file__).parent)
    if grouped is None:
        ...  # the torch fallback; the engine's facts say so

A kernel the manifest does not declare is refused (PluginError): the manifest is the list of what the plugin loads.

A kernel whose structure aliases another kernel's (kernel.json "alias" with "kernel") forwards those calls to that
kernel, which crit's build loads with the same tuning folder (use_tuning(), CRIT_KERNEL_TUNING) and which is recorded
here too, under its own id with "via" naming the alias, for the plugins that loaded the aliasing kernel.

A plugin that needs one configuration a shape at every row count (a tuning picks by the row count) asks for the
kernel with its default knobs, whatever the engine's tuning: load_kernel(name, folder=..., tuned=False), recorded
beside the tuned record as name + UNTUNED.

Each request is recorded (loaded()), and the engine's facts carry the record under "kernels": per kernel the source it
came from (tuned: built with the engine's tuning table; built: built with its default knobs; fallback) and, for a
fallback, why. A tuning table swept on a GPU of another compute capability (the sweep records it) is not applied: the
kernel is built with its default knobs, recorded as built with the reason, and stderr says so once. On a GPU of the
compute capability a kernel's shipped table was swept on (crit_kernels.shipped: tunings/<capability>.json in the
kernel's folder, measured by earlier sweeps), the shapes the engine's tuning lacks take the table's entries: the
record says tuned and names the table under "shipped". A kernel asked for with tuned=False takes no table.

The engine also says how exact its rows must be (use_exactness(), from the configuration's "exactness": a level of
crit_plugins.exactness for the decode rows and one for the prompt rows). A plugin that can compute a phase's rows in
more than one way reads the level asked (asks("prompt")) where its own option leaves the choice open, takes the fastest
way that keeps it, and says what its rows keep in its exactness(); Core refuses an engine whose plugin keeps less than
the configuration asks. Where the configuration asks nothing, asks() is None and the plugin's options decide alone.

Exactness is the order of a row's sums and the operands summed: a plugin whose prompt rows would multiply other
operands than its decode rows (another activation precision) does not state them exact. The precision a plugin's
option left to choose takes follows the quality mode the engine states (use_quality_mode(), from the configuration's
"quality_mode": speed or preserve, the mode of the run that built it): a plugin whose precision option is left to
choose (a projections plugin's head) reads quality_mode() and takes the lower precision the speed mode starts from, and
the stored precision in preserve or where no mode is stated. The quality mode asks no level.

The prompt activations are asked as the exactness is (use_activations(), from the configuration's
"prompt_activations": the activations the engine's build plan declared, which crit run writes into the candidate). A
projections plugin whose activation option for a stored format is left to choose reads activation(format) first, and
the quality mode only where nothing is asked; Core refuses an engine whose facts' prompt_activations are not what the
configuration asks, so a plan and the engine it built cannot state two activations.

The tuning, the exactness, the quality mode and the activations are the engine's policy (crit_plugins.policy): Core's
loader gives each engine its own and activates it around every call into the engine's plugins, so the functions here
answer for the engine whose plugin calls them, and two engines in one process never see each other's. The use_*
functions set the active engine's, or outside any engine the process's own (tests, a quick try). The record of the
kernels requested (loaded()) is the engine's too; the built modules are the process's, shared by every engine that
asks for a kernel with the same tuning file.
"""
import atexit
import os
import sys
import threading
from pathlib import Path

from .exactness import PHASES, QUALITY_MODES, check_mode, keeps, label, setting
from .policy import current

SOURCES = ("tuned", "built", "fallback")

_lock = threading.RLock()   # re-entered when a kernel's alias loads its target during a load
_modules = {}    # (kernel id, tuning file) -> module, built once a process
_building = {}   # (kernel id, tuning file) -> the Future of prebuild()'s build of its package
_finishing = []  # the Futures compile_ahead waits for: prebuild()'s Triton compiles (_compile_triton)
_model = None    # use_model(): the engine whose recorded shapes pick the shipped tables' entries a build compiles
_seeded = set()  # the Triton cache entries this process copied from a package's compiled kernels (_use_compiled)
_built = {}      # the same keys -> (source, reason, tuning) of that build, which every engine asking for it records


def use_tuning(folder):
    """Build kernels with the tuning tables in folder (<kernel id>.json each, crit kernels sweep's output): the
    engine's tuning (the active engine's policy, else the process's). None: CRIT_KERNEL_TUNING, else the kernels'
    default knobs."""
    current().tuning = None if folder is None else Path(folder)


def use_model(folder, package=None):
    """Build kernels for the engine `package` of the checkpoint in `folder`: where an earlier load of it recorded the
    matrices it loaded (record_shapes), a kernel's shipped table (crit_kernels.shipped) gives a build the entries of
    those shapes alone, so it compiles the configurations the engine runs (a 35B MoE engine's prompt GEMM: 15 of 65), each
    shape with the entry the whole table gives it. With no record (a first load), the whole tables. The process's
    last: every kernel a process loads is built once for it (load_kernel's cache), whichever engine asks. Where the
    package carries compiled kernels (COMPILED, carry_compiled), its builds are copied in place of compiling them
    (_use_compiled)."""
    global _model
    if folder is None:
        _model = None
        _use_formats()
        _use_compiled()
        return
    record = _shapes_record(folder, package)
    carried = Path(package) / CARRIED if package else None
    compiled = Path(package) / COMPILED if package else None
    _model = {"folder": str(folder), "record": record, "used": record.is_file(),
              "kernels": record.with_name(record.stem + ".kernels.json"),
              "carried": carried if carried is not None and carried.is_file() else None,
              "compiled": compiled if compiled is not None and compiled.is_dir() else None}
    _use_formats()
    _use_compiled()


FORMATS_VARIABLE = "CRIT_KERNEL_FORMATS"   # crit_kernels.build's: {kernel id: [weight format]} the builds compile


def _use_formats():
    """Sets CRIT_KERNEL_FORMATS to the weight formats use_model's engine asked each kernel for (record_kernels, else
    its package's record), so this process's builds and the ones it starts compile those of a kernel's
    format-only code and no others (crit_kernels.build.built_formats; a call of another format builds every one);
    unset without an engine or a record of them."""
    import json
    formats = (_kernels_record()["formats"] or _carried().get("formats")) if _model else None
    if isinstance(formats, dict) and formats:
        os.environ[FORMATS_VARIABLE] = json.dumps(formats, sort_keys=True)
    else:
        os.environ.pop(FORMATS_VARIABLE, None)


CARRIED = "kernel-record.json"   # the record a package carries (carry): a first start builds as a later one does
COMPILED = "compiled"            # the compiled kernels a package carries (carry_compiled): a first start compiles none
CARRIED_BUILDS = "CRIT_KERNEL_CARRIED"   # crit_kernels.build's: the folders of carried builds it copies


def _use_compiled():
    """Where use_model's package carries compiled kernels (COMPILED): CRIT_KERNEL_CARRIED names its kernel builds, so
    this process's builds and the ones it starts copy a build of the same name instead of compiling it, and Triton's
    compiles in it go into Triton's cache folder, made on this GPU with this Triton (compiled.json), so its compiles
    read them. Unset without one. A carried build of another name (other sources, tuning, torch, CUDA, Python or GPU)
    is never read: a build's name holds what it depends on, and Triton's do too."""
    import json
    compiled = _model.get("compiled") if _model else None
    kernels = compiled / "kernels" if compiled is not None else None
    if kernels is not None and kernels.is_dir():
        os.environ[CARRIED_BUILDS] = str(kernels)
    else:
        os.environ.pop(CARRIED_BUILDS, None)
    triton = compiled / "triton" if compiled is not None else None
    if triton is None or not triton.is_dir():
        return
    try:
        made = json.loads((compiled / "compiled.json").read_text(encoding="utf-8"))
        import triton as triton_package
        from crit_kernels.build import device_arch
        if made.get("triton") != triton_package.__version__ or made.get("capability") != device_arch()[1]:
            return   # another Triton's or GPU's: none of its compiles would be read here
        from triton import knobs
        cache = knobs.cache.dir
    except Exception:  # noqa: BLE001 - no record, no Triton, no device: Triton compiles as before
        return
    from .ahead import seed
    with _lock:
        _seeded.update(seed(triton, cache))


def carried():
    """The cache entries this process copied from its package's compiled kernels instead of building them, by cache
    (crit_core.start's names): {"crit_kernels": {build}, "triton": {entry}}."""
    try:
        from crit_kernels.build import copied
        builds = copied()
    except (ImportError, AttributeError):
        builds = set()
    with _lock:
        return {"crit_kernels": builds, "triton": set(_seeded)}


def carry_compiled(folder):
    """Writes the compiled kernels this process's engine loaded into `folder` (a package's COMPILED, replaced): crit's
    kernel builds it was given (crit_kernels.build.given) under kernels/, the Triton cache entries of every Triton
    kernel it ran (ahead.compiled) under triton/, and compiled.json, what they were made with and on. A first start of
    the package copies them into this machine's caches instead of compiling them (_use_compiled), where they are the
    builds it would make. Returns compiled.json's content."""
    import json
    import platform
    import shutil
    from crit_kernels.build import device_arch, given
    from .ahead import compiled as triton_compiled
    folder = Path(folder)
    stage = folder.with_name(f".{folder.name}.tmp{os.getpid()}")
    shutil.rmtree(stage, ignore_errors=True)
    builds = sorted(given(), key=lambda path: path.name)
    for build in builds:
        shutil.copytree(build, stage / "kernels" / build.name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.lock", "*.tmp*"))
    entries = triton_compiled()
    for entry in entries:
        shutil.copytree(entry, stage / "triton" / entry.name)
    import torch
    triton = sys.modules.get("triton")
    value = {"capability": device_arch()[1], "device": torch.cuda.get_device_name(), "platform": platform.system(),
             "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
             "triton": getattr(triton, "__version__", None), "kernels": [build.name for build in builds],
             "triton_entries": len(entries)}
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "compiled.json").write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(folder, ignore_errors=True)
    stage.rename(folder)
    return value


def carry(package, capability=None):
    """Writes what use_model's engine recorded at its loads (its matrices, record_shapes; the order its kernels were
    asked in, their CUDA variants, the weight formats they were asked for and its Triton compiles, record_kernels)
    into `package` as CARRIED, or to `package` itself where it names a .json file: a first start of the package where
    no load recorded it yet then builds the kernels a later start builds, in the order it needs them (its shipped
    tables' entries for those matrices, the variants compiled ahead on a GPU of `capability`, the device's by default,
    those formats alone, its Triton compiles made ahead), where it built every table entry and format and compiled
    the variants and Triton's kernels one by one in its first requests. A load whose matrices differ says so and records its own. Returns the file written, or None: no
    engine, or none recorded."""
    import json
    if not _model or not _model["record"].is_file():
        return None
    try:
        matrices = json.loads(_model["record"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if capability is None:
        from crit_kernels.build import device_arch
        capability = device_arch()[1]
    path = Path(package)
    path = path if path.suffix == ".json" else path / CARRIED
    value = {"capability": capability, "matrices": matrices, **_kernels_record()}
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _carried(capability=None, model=None):
    """The record use_model's package (or `model`'s) carries (CARRIED), {} without one; its variants only for a GPU of
    `capability` (another GPU's device fields name other libraries)."""
    import json
    model = model or _model
    path = model.get("carried") if model else None
    if path is None:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(value, dict):
        return {}
    if capability is None or value.get("capability") != capability or not isinstance(value.get("variants"), dict):
        value = dict(value, variants={})
    return value


def _shapes_record(folder, package):
    """The file of the matrices an engine of `package` for the checkpoint `folder` loaded (record_shapes)."""
    import hashlib
    from crit_core import cache_home
    name = hashlib.sha256(f"{Path(folder).resolve()}\0{Path(package).resolve() if package else ''}".encode())
    return Path(cache_home("kernel-shapes")) / f"{name.hexdigest()[:24]}.json"


def _model_args(name=None, capability=None):
    """crit_kernels.build's model= and matrices= for use_model's engine (none without a record: its own, else the one
    its package carries), and with a kernel `name` the CUDA variants its loads used (record_kernels, else the
    package's for a GPU of `capability`), to compile them before a request needs them."""
    if not _model:
        return {}
    matrices = _model["record"] if _model["used"] else _model["carried"]
    args = {"model": _model["folder"], "matrices": str(matrices)} if matrices is not None else {}
    if name is not None:
        variants = _kernels_record()["variants"].get(name) or _carried(capability).get("variants", {}).get(name)
        if variants:
            args["variants"] = variants
    return args


def _asked_order():
    """The kernels use_model's engine asked for, in the order its loads first asked (record_kernels, else its
    package's record), or []: unknown."""
    if not _model:
        return []
    found = _kernels_record()["order"] or _carried().get("order")
    return [str(n) for n in found] if isinstance(found, list) else []


def _kernels_record(model=None):
    """{"order": [kernel id], "variants": {kernel id: [variant]}, "triton": [specialization], "formats": {kernel id:
    [weight format]}} use_model's engine (or `model`'s) recorded (record_kernels), empty without a record."""
    import json
    empty = {"order": [], "variants": {}, "triton": [], "formats": {}}
    try:
        found = json.loads((model or _model)["kernels"].read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return empty
    if not isinstance(found, dict):
        return empty
    order = found.get("order") if isinstance(found.get("order"), list) else []
    variants = found.get("variants") if isinstance(found.get("variants"), dict) else {}
    triton = found.get("triton") if isinstance(found.get("triton"), list) else []
    formats = found.get("formats") if isinstance(found.get("formats"), dict) else {}
    return {"order": [str(n) for n in order],
            "variants": {str(k): [dict(v) for v in vs] for k, vs in variants.items() if isinstance(vs, list)},
            "triton": [t for t in triton if isinstance(t, dict) and isinstance(t.get("data"), str)],
            "formats": {str(k): sorted(map(str, fs)) for k, fs in formats.items() if isinstance(fs, list)}}


def record_kernels(names=None, model=None, triton=()):
    """Records the kernels `names` (the active engine's, loaded(), in the order its plugins first asked for them)
    and the CUDA variants (a mixed kernel's libraries, compiled on their first use: crit_kernels.build) they loaded
    in this process, beside the shapes of use_model's engine (`model`: the one a call returned, for a later call
    outside the load), with what earlier loads recorded. Its next start builds them in that order, so the kernel a
    plugin waits for first is built first (a MoE engine's expert kernel, asked for as its plugins are made, was
    built after the longer ones its weights need later), and compiles their variants beside their builds (prebuild),
    where a first request compiled them one after another (its attention: 41 s of a first start's warm-up), and the
    weight formats the kernels that declare them were called with (their _crit_formats' used(), none where the
    engine ran only their other calls), which its next start's builds compile alone (_use_formats): its warm requests
    run what the engine runs, and a format first called later gets a build of every format then. `triton`:
    the Triton compiles the engine made ((kernel, specialization_data) each: Core's compile recording), which its next
    load compiles ahead (compile_ahead), with the earlier loads' (or its package's) whose kernel this process still
    has. Returns (names, model) for such a later call."""
    model = model or _model
    if not model:
        return None
    import json
    with _lock:
        if names is None:
            names = [label[:-len(UNTUNED)] if label.endswith(UNTUNED) else label for label in current().kernels]
        names = list(dict.fromkeys(names))
        modules = [(name, module) for (name, _), module in _modules.items() if name in names and module is not None]
    found = _kernels_record(model)
    order = names + [name for name in found["order"] if name not in names]
    variants = found["variants"]
    for name, module in modules:
        library = sys.modules.get(getattr(module, "__name__", "") + "._crit_cuda")
        used = getattr(library, "used", None)
        if not callable(used):
            continue
        kept = variants.setdefault(name, [])
        for variant in used():
            if variant not in kept:
                kept.append(variant)
    variants = {name: sorted(vs, key=lambda v: json.dumps(v, sort_keys=True)) for name, vs in variants.items() if vs}
    formats = found["formats"]
    for module in list(sys.modules.values()):   # every build's, the ones aliases forward to too
        if getattr(module, "__name__", "").endswith("._crit_formats") and callable(getattr(module, "used", None)):
            # none: the engine loaded the kernel for its other calls (a GEMV kernel's declared rows), so its next
            # build compiles no format's code
            formats[module.KERNEL] = sorted(set(formats.get(module.KERNEL, [])) | set(module.used()))
    if order:
        record = {"order": order, "variants": variants}
        if formats:
            record["formats"] = formats
        specializations = _specializations(triton, found["triton"] or _carried(model=model).get("triton") or [])
        if specializations:
            record["triton"] = specializations
        text = json.dumps(record, sort_keys=True)
        path = model["kernels"]
        try:
            if not (path.is_file() and path.read_text(encoding="utf-8") == text):
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_name(f"{path.name}.tmp{os.getpid()}")
                partial.write_text(text, encoding="utf-8")
                os.replace(partial, path)
        except OSError:
            pass
    return names, model


def _specializations(made, earlier):
    """The Triton specializations to record (crit_plugins.ahead's entries): this process's (`made`), then the earlier
    record's not among them whose kernel this process has (every kernel where Triton is not imported here)."""
    from . import ahead
    found, seen = [], set()
    kernels = ahead.kernels()
    for item in [ahead.entry(kernel, data) for kernel, data in made] + list(earlier):
        key = (item["kernel"], item["data"])
        if key in seen or (kernels is not None and item["kernel"] not in kernels):
            continue
        seen.add(key)
        found.append(item)
    return found


def compile_ahead(device=None):
    """Starts compiling the Triton specializations use_model's engine compiled at its loads (record_kernels, else its
    package's record) on threads, once the kernels prebuild() started are built and each kernel's module is imported
    (crit_plugins.ahead), so its warm requests find them compiled. Processes of their own compiled them into Triton's
    cache by then (_compile_triton), so here most only load. Returns the Ahead the load finishes at its end, or None:
    none recorded, or a warm start (prebuild built nothing: Triton's cache holds them)."""
    with _lock:
        builds = list(_finishing)
    if not _model or not builds:
        return None
    from .ahead import start
    return start(_kernels_record()["triton"] or _carried().get("triton"), device,
                 after=lambda: all(build.done() for build in builds))


def record_shapes(matrices):
    """Records the matrices ({N, K, format} each, an engine's facts "matrices") use_model's engine loaded, for the next
    build of its kernels. A load whose matrices differ from the record its kernels were built with says so: a shape
    the record lacks ran with its kernel's default knobs, and the next start builds for the new record."""
    if not _model or not isinstance(matrices, list) or not matrices:
        return
    import sys
    text = _shapes_text(matrices)
    path = _model["record"]
    try:
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            return
        built_for = path if _model["used"] else _model["carried"]
        if built_for is not None and _matrices_text(built_for) != text:
            print(f"crit: the engine loaded matrices its kernels were not built for ({built_for}): their shipped "
                  "tuning applies from the next start", file=sys.stderr)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.tmp{os.getpid()}")
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        pass


def _shapes_text(matrices):
    """record_shapes' text of `matrices`: each shape once, sorted, its fields in one order."""
    import json
    shapes = sorted({(int(m["N"]), int(m["K"]), str(m["format"])) for m in matrices})
    return json.dumps([{"N": n, "K": k, "format": f} for n, k, f in shapes])


def _matrices_text(path):
    """record_shapes' text of the matrices a record holds (its own, or a carried record's "matrices", which carry()
    writes with its keys sorted), or None."""
    import json
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(value, dict):
            value = value.get("matrices")
        return _shapes_text(value) if isinstance(value, list) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def tuning_file(name):
    """The tuning file for kernel `name` the active engine's kernels build with, or None."""
    folder = current().tuning_folder()
    if folder is None:
        return None
    path = folder / f"{name}.json"
    return path if path.is_file() else None


def use_exactness(value):
    """The exactness the engine asks of its rows (crit_plugins.exactness): a setting (strict, relaxed), one level
    (declared, exact, row-exact, repeatable) for both phases or {"decode": level, "prompt": level}, a phase left out
    taking the default (relaxed) setting's level. None: the engine asks nothing. Returns the levels asked, or None; ValueError for
    a setting, level or phase that does not exist."""
    current().exactness = None if value is None else setting(value)
    return exactness()


def exactness():
    """The levels the engine asks, {"decode": level, "prompt": level}, or None when it asks none."""
    asked = current().exactness
    return None if asked is None else dict(asked)


def exactness_setting():
    """The setting the levels the engine asks keep (crit_plugins.exactness.label: strict, or relaxed where a phase
    asks less), or None when it asks none. A precision option left to choose reads it beside quality_mode(): a speed
    engine in relaxed is built for the most tokens a second, and starts from 4-bit weights."""
    asked = exactness()
    return None if asked is None else label(asked)


def use_quality_mode(mode):
    """The quality mode the engine states (QUALITY_MODES: speed or preserve, the mode of the run that built it), or
    None: it states none. Returns the mode; ValueError for another name."""
    if mode is not None:
        check_mode(mode)
    current().quality_mode = mode
    return mode


def quality_mode():
    """The quality mode the engine states (speed or preserve), or None when it states none: a precision option left
    to choose then keeps the stored precision, as it does in preserve."""
    return current().quality_mode


KV_PAGE_BITS = 8   # the widest a key or value is stored in quality mode speed with exactness relaxed


def kv_pages_refused(bits, what="KV pages"):
    """Why KV pages of `bits` bits a stored key or value break the engine's rule, or None: in quality mode speed with
    exactness relaxed (an engine built for the most tokens a second) keys and values are kept in KV_PAGE_BITS bits at
    most, never 16 (docs/PLUGINS.md#precision). Every attention read moves them, so 16-bit pages give up the mode's
    largest lever and twice the KV memory. Preserve, strict and an engine that states no mode are not bound."""
    if quality_mode() == "speed" and exactness_setting() == "relaxed" and int(bits) > KV_PAGE_BITS:
        return (f"{what} in {int(bits)} bits: KV pages are {KV_PAGE_BITS} bits at most in quality mode speed with "
                "exactness relaxed (docs/PLUGINS.md#precision); choose 8-bit or 4-bit pages (fp8:row where the "
                "checkpoint stores no KV scales), or state exactness strict or quality preserve")
    return None


def asks(phase):
    """The level the engine asks for a phase ("decode": decode and verify rows; "prompt": prompt rows), or None when
    it asks none: the plugin's own options then decide."""
    if phase not in PHASES:
        raise ValueError(f"exactness is asked for the decode or the prompt phase, not {phase!r}")
    asked = current().exactness
    return None if asked is None else asked[phase]


def use_activations(value):
    """The prompt activations the engine is asked to serve (configuration "prompt_activations": what its build plan
    declared, which crit run writes into the candidate): one of crit_core.serving.PROMPT_ACTIVATIONS (bf16, fp16_acc,
    fp8, stored, pair) for every quantized format, or one per stored format ({"nvfp4": "stored", "fp8": "fp8"}; a format's
    {activation: share} mix asks nothing of it). None: the engine is asked nothing and the plugins' options decide.
    Core's loader refuses an engine whose facts serve other activations than asked. Returns the value."""
    current().activations = None if value is None else (value if isinstance(value, str) else dict(value))
    return activations_asked()


def activations_asked():
    """The prompt activations the engine is asked to serve (use_activations), or None."""
    asked = current().activations
    return asked if asked is None or isinstance(asked, str) else dict(asked)


def activation(format):
    """The prompt activation asked for a stored format's matrices ("stored": the format's own, W8A8 or W4A4; "fp8",
    "fp16_acc", "bf16"), or None where nothing is asked of it: a projections plugin whose activation option for the
    format is left to choose (auto) takes this one, so an engine serves what its plan declared."""
    asked = current().activations
    if asked is None:
        return None
    found = asked if isinstance(asked, str) else asked.get(format)
    return found if isinstance(found, str) else None


def allows(phase, level):
    """Whether rows of this level may run in the phase: the engine asks nothing there, or asks that level or a lower
    one. A plugin picks the fastest of its ways for which this holds."""
    asked = asks(phase)
    return asked is None or keeps(phase, level, asked)   # the decode rows' exact is row-exact (crit_plugins.exactness)


_orders = {}   # (kernel, structure) -> crit_kernels.select.order's answer


def order(name, structure, *fixed):
    """The order in which `structure` of crit's kernel `name` adds a row's terms, as the `order` and `declared` of
    crit_plugins.arithmetic.Arithmetic (crit_kernels.select.order: what its kernel.json states). fixed: what else of the
    matrix that order depends on (a split of K)."""
    if (name, structure) not in _orders:
        from crit_kernels import select
        _orders[name, structure] = select.order(name, structure)
    kind, declared = _orders[name, structure]
    return {"order": None if kind is None else (name, kind, *fixed), "declared": declared}


_warned = set()   # kernels whose fallback was reported on stderr


def _warn_fallback(name, plugin, reason):
    """Say once per process that a crit kernel is not here and its plugin runs the fallback: a plugin's fallback can be
    many times slower (a row a call, the provider's general kernel), and an engine that serves on it looks merely
    slow."""
    if name in _warned:
        return
    _warned.add(name)
    import sys
    print(f"crit: kernel {name} is not available here ({reason}); {plugin or 'its plugin'} runs its fallback, which "
          f"may be much slower. crit builds its kernels on first use: it needs crit installed, torch with CUDA, the "
          f"CUDA toolkit (nvcc) and ninja; `crit kernels build {name}` shows the build's errors.", file=sys.stderr)


def _record(name, source, plugin, reason=None, tuning=None, shipped=None):
    """Record a request of kernel `name` in the active engine's record (loaded())."""
    if source == "fallback":
        _warn_fallback(name, plugin, reason or "unavailable")
    record = {"source": source}
    if tuning:
        record["tuning"] = str(tuning)
    if shipped:
        record["shipped"] = str(shipped)
    if reason:
        record["reason"] = reason
    requests = current().kernels
    if plugin:
        record["plugins"] = sorted(set((requests.get(name) or {}).get("plugins", [])) | {plugin})
    requests[name] = record
    return record


def _outcome(key, label, source, plugin, reason=None, tuning=None, shipped=None):
    """A build's outcome: recorded for the engine asking, and kept with the module for the next engine that asks."""
    _built[key] = (source, reason, tuning, shipped)
    return _record(label, source, plugin, reason, tuning, shipped)


def _shipped(name, data):
    """The shipped table (crit_kernels.shipped) a build of kernel `name` with tuning `data` takes entries from on this
    GPU, or None."""
    try:
        from crit_kernels import build as build_module
        from crit_kernels import shipped
    except ImportError:
        return None
    try:
        _, manifest = build_module.find(name)
        _, where, taken = shipped.apply(name, manifest, data)
    except Exception:  # noqa: BLE001 - the record only: the build itself says what is wrong
        return None
    return where if taken else None


_manifests = {}   # (plugin folder, plugin.json's mtime and size) -> its checked manifest
_declared = {}    # (folder as given, kernel name) -> (plugin.json path, mtime, size, (entry, plugin id))


def declared(folder, name):
    """The entry {name, fallback, backend} the plugin in `folder` declares for kernel `name`, and the plugin's id;
    PluginError when its plugin.json does not declare it. The manifest is read once per folder (again when its
    plugin.json changes)."""
    from .manifest import MANIFEST, PluginError, load_manifest
    # A plugin asks for its kernels from its hot paths (a matmul a call), so the answer is kept by the folder as
    # given and checked against one stat of its plugin.json, without resolving the path again.
    known = _declared.get((str(folder), name))
    if known is not None:
        path, mtime, size, answer = known
        try:
            stat = os.stat(path)
        except OSError:
            stat = None
        if stat is not None and (stat.st_mtime_ns, stat.st_size) == (mtime, size):
            return answer
    given = str(folder)
    folder = Path(folder).resolve()
    stat = (folder / MANIFEST).stat()
    key = (str(folder), stat.st_mtime_ns, stat.st_size)
    manifest = _manifests.get(key)
    if manifest is None:
        manifest = _manifests[key] = load_manifest(folder)
    for kernel in manifest["kernels"]:
        if kernel["name"] == name:
            _declared[(given, name)] = (str(folder / MANIFEST), stat.st_mtime_ns, stat.st_size, (kernel, manifest["id"]))
            return kernel, manifest["id"]
    raise PluginError(f"{manifest['id']} loads the kernel {name}, which its plugin.json does not declare: add "
                      f'{{"name": "{name}", "fallback": "..."}} to its "kernels"')


def _alias_loaded(info):
    """crit_kernels.build's report of a target an alias loaded: recorded under the target's id, for the plugins that
    loaded the aliasing kernel."""
    with _lock:
        requests = current().kernels
        plugins = (requests.get(info["kernel"]) or {}).get("plugins") or []
        record = {"source": info["source"], "via": f"{info['kernel']}/{info['structure']}"}
        if info.get("tuning"):
            record["tuning"] = str(info["tuning"])
        known = requests.get(info["target"]) or {}
        merged = sorted(set(known.get("plugins") or []) | set(plugins))
        if merged:
            record["plugins"] = merged
        if known.get("source") and "via" not in known:   # the target loaded on its own too: keep that record
            known = dict(known, plugins=merged) if merged else dict(known)
            requests[info["target"]] = known
        else:
            requests[info["target"]] = record


def _connect(build_module):
    """crit's build takes this process's tuning folder for the targets aliases load, and reports them here."""
    build_module.use_tuning_source(lambda kernel_id: tuning_file(kernel_id))
    build_module.observe_aliases(_alias_loaded)


def _report_aliases(build_module, module):
    """Record the targets a kernel's aliases already loaded in this process (a cached package after forget())."""
    import sys
    aliases = sys.modules.get(getattr(module, "__name__", "") + "._crit_aliases")
    for structure in list(getattr(aliases, "_loaded", {})):
        build_module.alias_loaded(aliases.KERNEL, structure, aliases.ALIASES[structure])


UNTUNED = ":untuned"   # loaded()'s suffix of a kernel's record built with its default knobs on request (tuned=False)


def plugin_folder(module, default):
    """The folder of the plugin under whose package the module named `module` was imported: the nearest package of the
    name that carries a plugin manifest (crit_plugins.assemble.load_module's packages). Code a plugin imports from
    another technique's code folder (a source that is code only, copied to an engine's _sources) belongs to the
    importing plugin, whose plugin.json then declares the kernels that code loads. `default` for a module imported on
    its own (a technique's code run from its folder, its tests)."""
    parts = module.split(".")
    for end in range(len(parts) - 1, 0, -1):
        manifest = getattr(sys.modules.get(".".join(parts[:end])), "__crit_manifest__", None)
        if manifest is not None:
            return manifest["folder"]
    return default


def load_kernel(name, *, folder, tuned=True):
    """The Python package of crit's kernel `name`, built for this machine (with the engine's tuning when there is one),
    or None when it cannot be built here: the caller then runs its fallback. folder: the asking plugin's folder, whose
    plugin.json declares the kernel (declared()). tuned=False: built with its default knobs whatever the engine's
    tuning (a plugin that needs one configuration a shape at every row count, where a tuning picks by the row count),
    recorded in loaded() as `name` + UNTUNED (source built, or fallback with its reason), beside the tuned record."""
    _, plugin = declared(folder, name)
    tuning = tuning_file(name) if tuned else None
    label = name if tuned else name + UNTUNED
    key = (name, str(tuning)) if tuned else (name, UNTUNED)
    with _lock:
        if key in _modules:
            source, reason, built_tuning, built_shipped = _built[key]
            _record(label, source, plugin, reason, built_tuning, built_shipped)
            if _modules[key] is not None:
                from crit_kernels import build as build_module
                _report_aliases(build_module, _modules[key])
            return _modules[key]
        try:
            from crit_kernels import build as build_module
            from crit_kernels.build import load, read_tuning
        except ImportError:
            _outcome(key, label, "fallback", plugin, "crit's kernels package (crit_kernels) is not installed")
            _modules[key] = None
            return None
        if hasattr(build_module, "use_tuning_source"):
            _connect(build_module)
        building = _building.pop(key, None)
        if building is not None:   # prebuild()'s build of it: waited for (a failed one is built here, saying why)
            building.result()
        foreign = None
        try:
            data = read_tuning(tuning) if tuning else None
            check = getattr(build_module, "foreign_tuning", None)
            foreign = check(data) if (data and check) else None
            if foreign:   # swept on another GPU: its choices are no evidence here, so the default knobs
                build_module.warn_foreign_tuning(name, foreign)
                data = None
            import inspect
            takes = inspect.signature(load).parameters
            extra = (_model_args() if tuned and "matrices" in takes else
                     {"shipped": False} if not tuned and "shipped" in takes else {})
            module = load(name, tuning=data, **extra)
        except Exception as error:  # noqa: BLE001 - any failure to build or import is a fallback with its reason
            text = str(error).strip()
            reason = f"{type(error).__name__}: {text.splitlines()[-1] if text else ''}"[:300]
            _outcome(key, label, "fallback", plugin, reason)
            _modules[key] = None
            return None
        table = _shipped(name, data) if tuned else None
        if foreign and not table:
            _outcome(key, label, "built", plugin, f"default knobs: {foreign}")
        elif foreign:
            _outcome(key, label, "tuned", plugin, f"{foreign}: the shipped table for this GPU instead", shipped=table)
        else:
            _outcome(key, label, "tuned" if tuning or table else "built", plugin, tuning=tuning, shipped=table)
        if hasattr(build_module, "alias_loaded"):
            _report_aliases(build_module, module)
        _modules[key] = module
        return module


def prebuild(names, workers=None):
    """Starts building crit's kernels `names` (the ones an engine's plugins declare) that are not built yet, each in a
    process of its own, a few at once: on a machine that built none, they compiled one after another as the plugins
    first asked for them (13 kernels, 6 minutes of a first start). load_kernel() of one waits for its build. Where
    use_model's engine recorded the kernels its loads asked for (record_kernels, else its package's record), only
    those: a declared kernel none of its loads asked for (a format its checkpoint lacks) is built if a load asks for
    it (load_kernel), not beside the ones it waits for (a MoE engine's plugins declare two such kernels, two minutes
    of compiling each next to the rest). The builds ask no device (CRIT_BUILD_CAPABILITY), so they make no CUDA
    context beside the engine's. Returns how many were started."""
    try:
        from crit_kernels import build as build_module
    except ImportError:
        return 0
    if not hasattr(build_module, "built"):
        return 0
    try:
        capability = build_module.device_arch()[1]
    except Exception:  # noqa: BLE001 - no device: nothing to build for
        return 0
    todo, asked = [], _asked_order()
    with _lock:
        _finishing.clear()   # this load's builds (compile_ahead waits for them)
        for name in dict.fromkeys(names):
            if asked and name not in asked:
                continue
            tuning = tuning_file(name)
            key = (name, str(tuning))
            if key in _modules or key in _building:
                continue
            try:
                data = build_module.read_tuning(tuning) if tuning else None
                check = getattr(build_module, "foreign_tuning", None)
                if data and check and check(data):   # load_kernel builds the default knobs instead
                    data = None
                if build_module.built(name, tuning=data, **_model_args(name, capability)):
                    continue
            except Exception:  # noqa: BLE001, S112 - an optional prebuild: load_kernel builds it, says why
                continue
            todo.append((key, name, data))
        if not todo:
            return 0
        import concurrent.futures
        cores = os.cpu_count() or 4
        # In the order the engine's loads asked for them (record_kernels: a plugin made early waits for its kernel
        # while the later ones build), else the longest first (crit_kernels.build.weight: a kernel's CUDA files), so
        # the last to finish is a short one.
        weight = getattr(build_module, "weight", None)
        if asked:
            todo.sort(key=lambda item: asked.index(item[1]))
        elif weight is not None:
            todo.sort(key=lambda item: _weight(weight, item[1]), reverse=True)
        # CRIT_KERNEL_TUNING: the engine's tuning folder (or none), where the build of a kernel's alias targets finds
        # their tuning files as this process's (use_tuning_source), so it makes the build the engine loads.
        folder = current().tuning_folder()
        env = dict(os.environ, CRIT_BUILD_CAPABILITY=capability, CUDA_VISIBLE_DEVICES="",
                   TORCH_CUDA_ARCH_LIST=capability, PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
                   CRIT_KERNEL_TUNING=str(folder) if folder is not None else "")
        # One pool of compiler slots for every build (_jobserver: make's jobserver, which ninja joins): a few kernels
        # at a time, each compiling as many of its files at once as slots are free, so a kernel of many long files
        # gets the cores the others leave (a MoE engine's first build: one kernel's 16 files 3.5 minutes of compiler
        # work, the next ones 1 or 2). Without one, every kernel at once with a couple of compiler jobs each.
        # Half the cores' builds at once: with a quarter, the long single-file builds started last and left half the
        # cores idle at the end (a MoE engine's 13 kernels: the 9 its weights' load waits for 72 s -> 66 s, all
        # 109 s -> 102 s; all 13 at once: the 9 at 88 s, the early plugins' own later).
        planned = workers or max(1, min(len(todo), cores // 2))
        shared = _jobserver(cores - planned) if planned < cores else None
        if shared is not None:
            workers = planned
            env.pop("MAX_JOBS", None)   # a ninja given -j leaves the jobserver
            env.update(shared[0])
        else:
            workers = workers or max(1, min(len(todo), cores, 16))
            env["MAX_JOBS"] = str(max(2, cores // workers + 1))
        from .host import current as host
        pool = host().background("crit", "kernel-build", workers)
        atexit.register(pool.close)   # a process that ends first lets the builds end
        # With the order known, a build needed later runs a few steps below the ones before it (os.nice): the cores go
        # to the kernel a plugin waits for (and to the load's own work) before the ones its weights or warm requests
        # need. Without, every build alike.
        steps = 3 if asked else 0
        futures, begun = [], [threading.Event() for _ in todo]
        for i, (key, name, data) in enumerate(todo):
            _building[key] = concurrent.futures.Future()
            futures.append(pool.submit(_build_then_variants, name, data, env, _model_args(name, capability),
                                       min(19, steps * i), _building[key], begun[i]))
        pool.shutdown(wait=False)
        _finishing[:] = [_compile_triton(todo, [_building[key] for key, _, _ in todo], begun, env, capability)]
        if shared is not None:   # the FIFO goes once every build is done
            left = [len(futures)]
            count = threading.Lock()

            def finished(_):
                with count:
                    left[0] -= 1
                    last = left[0] == 0
                if last:
                    shared[1]()

            for future in futures:
                future.add_done_callback(finished)
    return len(todo)


def _weight(weight, name):
    try:
        return tuple(weight(name))
    except Exception:  # noqa: BLE001 - an unknown kernel: its build says why
        return (0, 0)


_ninja = []   # [folder or None] once looked for


def _ninja_folder():
    """The folder of a ninja that joins make's jobserver (1.13 and later; ninja's Python package's, else the PATH's),
    or None: an older one, or none. The builds' PATH puts it first."""
    if _ninja:
        return _ninja[0]
    import re
    import shutil
    import subprocess
    found = None
    candidates = []
    try:
        import ninja as package
        candidates.append(Path(package.BIN_DIR) / "ninja")
    except (ImportError, AttributeError):  # no ninja package, or one without its BIN_DIR: the PATH's
        pass
    if shutil.which("ninja"):
        candidates.append(Path(shutil.which("ninja")))
    for path in candidates:
        try:
            out = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        version = re.match(r"(\d+)\.(\d+)", out.strip())
        if version and (int(version[1]), int(version[2])) >= (1, 13):
            found = path.parent
            break
    _ninja.append(found)
    return found


_jobservers = iter(range(1 << 62))


def _jobserver(tokens):
    """A GNU make jobserver for the prebuild's compilers: a FIFO in crit's kernel cache holding `tokens` slots (each a
    compile beyond the one every running build has), named to ninja by MAKEFLAGS. (environment, close) or None: no
    FIFOs here (Windows), no ninja that joins one, or no slot to share. A jobserver this process was given (a make
    above it) is shared as it is, with nothing to close."""
    given = os.environ.get("MAKEFLAGS", "")
    if "--jobserver-auth" in given:
        return {"MAKEFLAGS": given}, lambda: None
    folder = _ninja_folder() if os.name == "posix" and tokens > 0 else None
    if folder is None:
        return None
    try:
        from crit_kernels.build import cache_root
        place = cache_root() / ".jobserver"
        place.mkdir(parents=True, exist_ok=True)
        for old in place.iterdir():   # a crashed process's FIFO
            try:
                os.kill(int(old.name.split("-")[0]), 0)
            except (ValueError, ProcessLookupError):
                old.unlink(missing_ok=True)
            except OSError:
                pass
        path = place / f"{os.getpid()}-{next(_jobservers)}"
        os.mkfifo(path)
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)   # held open: the slots stay while no compiler has it open
        os.write(fd, b"+" * tokens)
    except (OSError, ImportError):
        return None

    def close():
        os.close(fd)
        path.unlink(missing_ok=True)

    return {"MAKEFLAGS": f" -j{tokens + 1} --jobserver-auth=fifo:{path}",
            "PATH": os.pathsep.join([str(folder), os.environ.get("PATH", "")])}, close


def _build_then_variants(name, data, env, model, nice, built, begun=None):
    """prebuild()'s build of `name`: its package (_build_apart), which `built` then says is made (load_kernel waits for
    that alone), then the CUDA variants its engine's last load used (model's "variants"), compiled after it at the
    lowest priority. A variant is loaded at the engine's first call of it, not when its plugin is made, and a plugin's
    memory estimate waited for one: an attention kernel's flash tile, 40 s of nvcc that held up a first start's
    plugins and its weights' load for as long. `begun` (an Event) is set as it begins. Its exit code."""
    if begun is not None:
        begun.set()
    model = dict(model or {})
    variants = model.pop("variants", None)
    try:
        code = _build_apart(name, data, env, model, nice)
    except BaseException as error:
        built.set_exception(error)
        raise
    built.set_result(code)
    if variants and code == 0:   # a first call while they compile waits for them (crit_kernels.build's file lock)
        code = _build_apart(name, data, env, dict(model, variants=variants), 19)
    return code


IDLE = 0.35   # the share of the cores idle at which _compile_triton begins


def _compile_triton(todo, packages, begun, env, capability):
    """Compiles the Triton specializations use_model's engine compiled of each kernel of `todo` (prebuild's: _triton_of)
    into Triton's cache folder, each kernel's in a process of its own at the lowest priority (_build_apart:
    crit_plugins.ahead.compile_built), once every one of their builds has begun (`begun`, Events) and the cores are
    idle (IDLE of them over two seconds, _idle; where that cannot be read, once every one of `packages` is built);
    returns the Future of all of them, which compile_ahead waits for. Compiled on the engine's threads instead, they
    took its Python from the load (a MoE engine's 112: its first request 10 s instead of 2.4 beside them); beside the
    package builds, even at the lowest priority, they slowed the ones the weights' load waits for; after every package,
    they began too late for that engine's first request (its last package, which only that request needs, at 87 s)."""
    import concurrent.futures
    from .host import current as host
    done = concurrent.futures.Future()
    work = [(name, data, entries) for _, name, data in todo if (entries := _triton_of(name, capability))]
    if not work:
        done.set_result(0)
        return done
    model = _model_args()   # its packages' model= and matrices=, so the processes find the builds made

    def run():
        try:
            for event in begun:
                event.wait()
            idle = 0
            while idle < 2 and not all(package.done() for package in packages):
                share = _idle()
                if share is None:
                    concurrent.futures.wait(packages)
                    break
                idle = idle + 1 if share >= IDLE else 0
            with host().background("crit", "kernel-triton", len(work)) as each:
                codes = list(each.map(lambda item: _build_apart(item[0], item[1], env, model, 19, item[2]), work))
            done.set_result(max(codes))
        except BaseException as error:  # noqa: BLE001 - the Future says it
            done.set_exception(error)
    lane = host().background("crit", "kernel-triton-wait")
    lane.serve(run)
    atexit.register(lane.close)   # as the builds: a process that ends first lets them end
    return done


def _idle(seconds=1.0):
    """The share of the machine's CPU time spent idle over the next `seconds` (Linux's /proc/stat), or None where it
    cannot be read."""
    import time

    def read():
        with open("/proc/stat", encoding="ascii") as f:
            fields = [int(value) for value in f.readline().split()[1:]]
        return fields[3] + fields[4], sum(fields)   # idle and iowait, of all
    try:
        idle, total = read()
        time.sleep(seconds)
        idle2, total2 = read()
    except (OSError, ValueError, IndexError):
        return None
    return (idle2 - idle) / max(1, total2 - total)


def _build_apart(name, data, env, model=None, nice=0, triton=()):
    """crit_kernels.build.build(name, tuning=data, **model) in a process of its own, `nice` steps below this one's
    priority (POSIX: its compilers too), then there the Triton specializations `triton` of the built kernel
    (crit_plugins.ahead.compile_built), given on its input; its exit code."""
    import json
    import subprocess
    code = ("import json, os, sys\nfrom crit_kernels.build import build\n" +
            (f"os.nice({int(nice)})\n" if nice and os.name == "posix" else "") +
            "built = build(sys.argv[1], tuning=json.loads(sys.argv[2]), **json.loads(sys.argv[3]))\n" +
            ("from crit_plugins.ahead import compile_built\ncompile_built(*built[:2], json.load(sys.stdin))\n"
             if triton else ""))
    return subprocess.run([sys.executable, "-c", code, name, json.dumps(data), json.dumps(model or {})], env=env,
                          input=json.dumps(list(triton)).encode() if triton else None,
                          stdin=None if triton else subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode


def _triton_of(name, capability):
    """The Triton specializations use_model's engine compiled (record_kernels, else its package's record) of kernel
    `name`'s own modules, for a GPU of `capability` ('12.0'), which its build compiles (_build_then_variants)."""
    if not _model:
        return []
    try:
        from crit_kernels.build import find
        package = find(name)[1]["package"]
    except Exception:  # noqa: BLE001 - an unknown kernel: its build says why
        return []
    from .ahead import of_package
    return of_package(_kernels_record()["triton"] or _carried().get("triton"), package, capability)


def record_fallback(name, *, folder, reason):
    """Record that the plugin in `folder` runs its fallback for kernel `name` although the kernel may be built: a shape
    or format it does not cover (reason, a line of text). The engine's facts then say so, as for a kernel that is not
    available."""
    _, plugin = declared(folder, name)
    with _lock:
        _record(name, "fallback", plugin, reason)


def loaded():
    """Every crit kernel the active engine's plugins requested (outside any engine: the process's requests): kernel
    id -> {source, tuning, plugins, reason}; a kernel a plugin asked for with its default knobs (load_kernel(...,
    tuned=False)) as id + UNTUNED."""
    with _lock:
        return {name: dict(record) for name, record in current().kernels.items()}


def fallbacks():
    """The kernels that fell back, kernel id -> why."""
    return {name: record.get("reason", "") for name, record in loaded().items() if record["source"] == "fallback"}


def forget():
    """Drop the active engine's (else the process's) record and every cached module (tests, and a process that
    reloads its plugins)."""
    with _lock:
        current().kernels.clear()
        _modules.clear()
        _building.clear()
        _finishing.clear()
        _built.clear()
        _manifests.clear()
        _declared.clear()
        _orders.clear()


__all__ = ["CARRIED", "QUALITY_MODES", "SOURCES", "UNTUNED", "activation", "activations_asked", "allows", "asks",
           "carry", "compile_ahead", "declared", "exactness", "exactness_setting", "fallbacks", "forget",
           "load_kernel", "loaded", "order", "plugin_folder", "prebuild", "quality_mode", "record_fallback",
           "record_kernels", "record_shapes", "tuning_file", "use_activations", "use_exactness", "use_model",
           "use_quality_mode", "KV_PAGE_BITS", "kv_pages_refused", "use_tuning"]
