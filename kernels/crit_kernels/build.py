"""Build one of crit's kernels for this machine's GPU, with a tuning table or with its default knobs.

crit's kernels are source (kernels/techniques/<family>/<id>/, described by kernel.json); nothing is downloaded and crit
ships no binary. A CUDA kernel compiles on first use with torch's extension builder for the current device only (one
architecture, so a minute or two, not a matrix of builds), into a cache keyed by everything that changes the binary:
the kernel's files, the tuning, the device's architecture and the torch and CUDA versions. A Triton kernel needs no
compile step; its package is copied and its tuning written beside it.

Knobs: each structure in kernel.json declares compile-time knobs (CUDA) or launch parameters (Triton) with the values a
sweep may try and a default. A tuning table (crit kernels sweep) names, per shape key and row range, the knob values to
use; on a GPU of the compute capability a kernel's shipped table was swept on (crit_kernels.shipped), the table fills
the shapes the tuning lacks. The build writes it where the kernel's code reads it:

- CUDA: crit_tuning.h (included by the kernel's sources) defines, per structure S (its id with '-' as '_'),
  CRIT_CONFIGS_S(X) listing X(index, knob values in kernel.json order) for every configuration the table uses (index 0
  is always the default knobs), and crit_lookup_S(key, rows[, length]), the configuration index for a shape key, row
  count and (where the structure declares "lengths") length (0 where the table has no entry; a table entry without a
  "length" range holds for every length, and a call without a length, -1, matches every entry's). A sweep build defines CRIT_SWEEP_BUILD, so a kernel may instantiate only what the
  sweep calls. crit_reachable_S_F(index, value), for each key field F, says whether the lookup can answer `index` for
  a call whose F is `value` (index 0 always): a kernel that instantiates its configurations per a compile-time value
  of that field (a weight format) compiles only those (`if constexpr`), so the whole table of a format holds no
  instances for the others. In a sweep build, and for a structure holding configurations its table never names (a
  build with configs=, select() picking among them), every one is reachable.
- Triton: every launched kernel states the runtime arguments that follow the request (do_not_specialize, [] where
  none does: crit_kernels.specialization), or the build refuses the package. _crit_tuning.py in the package, with knobs(structure, key, rows, length=None) -> {knob: value},
  variants(structure, key) (every knob set a shape key gets over all row counts) and launch(kernel, structure, key,
  knobs, call), which launches a Triton kernel on a knob set and, at a compiled kernel's first launch, compiles the
  shape key's other knob sets too: a structure whose knobs follow the row count launches through it, so a request
  after load compiles nothing whatever its row count. A Triton kernel whose
  kernel.json has a "cuda" section holds CUDA sources too: they get crit_tuning.h as a CUDA kernel's do, and
  _crit_cuda.py in the package compiles them for the build's GPU, one shared library a variant (the compile-time
  choices its code makes a call by), into the build folder on the variant's first use (_CUDA_MODULE).

A structure may alias another kernel's structure (kernel.json "alias": {"kernel": id, "of": structure}, the same knobs
and defaults): the kernel's Python calls forward to that kernel, built with the alias's tuning table for that structure
(the target's own tuning where the alias's table is empty: the file use_tuning_source() names, which crit_plugins sets
to the engine's tuning folder, else CRIT_KERNEL_TUNING/<id>.json), and a sweep of the alias,
its builds with configs= and select() follow it there. The build writes _crit_aliases.py into the package (module(S):
the target's package for alias S, built on first use, reported to observe_aliases()' observers) and builds the
targets with the kernel (_ALIAS_MODULE).

Weight formats: a CUDA kernel that serves several weight formats may declare them (kernel.json "formats": {format:
[the sources only that format needs]}, empty where its code shares files with the others'). A build compiles the
formats its engine's loads asked for (CRIT_KERNEL_FORMATS: {kernel id: [format]}, which crit_plugins sets from the
engine's record) and none of the other formats' files: crit_formats.h defines CRIT_FORMAT_<format> (its name with
every other character than a letter, digit or '_' as '_') 1 or 0, so the kernel's dispatch instantiates and calls
only those, and _crit_formats.py in the package gives its Python calls ops_for(format), this build's ops or, for a
format it lacks, a build of every format's with the same tuning, compiled the first time one is asked for
(_FORMATS_MODULE). A kernel without the variable's entry, a sweep's build and a build for other architectures compile
every format.

Carried builds: an engine's package may carry the builds its loads used on its GPU (crit plugins compile:
crit_plugins.kernels.carry_compiled, from given()), and CRIT_KERNEL_CARRIED names the folders holding them (crit_plugins
sets it from the package). A build missing here whose name a carried folder holds is copied from there instead of
compiled: the name is the build key, which holds everything the build depends on, so on another GPU, or with other
sources, tuning, torch, CUDA or Python, the build's name differs and it compiles as before.

load(kernel_id) returns the kernel's Python package (its torch-ext/<package>/ with the ops registered), imported under
a name unique to the build, so builds with different knobs load side by side in one process (the sweep does).
"""
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import contextlib
import shutil
import sys
import threading
from pathlib import Path

from . import exactness

SCHEMA = "crit-kernel-v1"
TUNING_SCHEMA = "crit-kernel-tuning-v1"
_lock = threading.Lock()
_libraries = {}   # package -> the path its library was loaded from in this process (once: a second load of the
                 # same library from another path would register its ops again)


# The techniques and the workbench's starters in crit's kernels folder; "<id>/kernel.json" in any other root (a
# workbench root such as work/kernels, or one family's folder).
KERNEL_GLOBS = ("techniques/*/*/kernel.json", "starters/*/kernel.json", "*/kernel.json")


def library():
    """The kernels folder (core/, techniques/<family>/<id>/, starters/): a checkout's kernels/, or an installed crit's
    crit/library/kernels."""
    here = Path(__file__).resolve().parent.parent
    if any(here.glob(KERNEL_GLOBS[0])):
        return here
    spec = importlib.util.find_spec("crit.library.kernels")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("crit's kernel library is not installed (crit.library.kernels)")
    return Path(list(spec.submodule_search_locations)[0])


def manifests(root=None):
    """Every kernel's kernel.json, id -> (folder, manifest)."""
    root = Path(root) if root else library()
    found = {}
    for path in sorted(p for pattern in KERNEL_GLOBS for p in root.glob(pattern)):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != SCHEMA:
            raise ValueError(f"{path}: schema is {manifest.get('schema')!r}, expected {SCHEMA}")
        if manifest["id"] != path.parent.name:
            raise ValueError(f"{path}: id {manifest['id']!r} differs from its folder's name")
        wrong = exactness.problems(manifest)
        if wrong:
            raise ValueError(f"{path}: " + "; ".join(wrong))
        found[manifest["id"]] = (path.parent, manifest)
    return found


def search_roots(root=None):
    """The folders find() looks in, in order: root (when given), crit's kernels folder, then CRIT_KERNEL_PATH's folders
    (separated as PATH is: workbench roots holding <id>/kernel.json, which a workbench folder's kernel.py and tests
    add themselves)."""
    out = [Path(root)] if root else []
    try:
        out.append(library())
    except FileNotFoundError:
        if not out:
            raise
    out += [Path(p) for p in os.environ.get("CRIT_KERNEL_PATH", "").split(os.pathsep) if p]
    return out


def find(kernel_id, root=None):
    """The kernel's (folder, manifest): the first of search_roots(root) that holds it."""
    roots = search_roots(root)
    for folder in roots:
        found = manifests(folder) if folder.is_dir() else {}
        if kernel_id in found:
            return found[kernel_id]
    raise KeyError(f"no kernel {kernel_id!r} in {', '.join(str(r) for r in roots)} "
                   "(kernels/techniques/<family>/<id>/kernel.json, or <root>/<id>/kernel.json with --root)")


def c_name(structure):
    return structure.replace("-", "_")


FORMATS_VARIABLE = "CRIT_KERNEL_FORMATS"   # {kernel id: [weight format]} an engine's loads asked for (module docstring)
EVERY_FORMAT = "every"                      # build(formats=): every weight format, whatever the variable says
CARRIED_VARIABLE = "CRIT_KERNEL_CARRIED"    # folders of builds a package carries (module docstring), os.pathsep apart


def weight_formats(manifest):
    """{weight format: [source]}: the weight formats a CUDA kernel declares, each with the files it compiles only for
    that format (kernel.json "formats")."""
    found = manifest.get("formats") if manifest.get("language") == "cuda" else None
    return {str(f): list(sources) for f, sources in found.items()} if isinstance(found, dict) else {}


def built_formats(manifest, formats=None, sweep=False, archs=None):
    """The weight formats a build of the kernel compiles (weight_formats), sorted, or None: every format (a kernel
    that declares none, `formats` EVERY_FORMAT, a sweep's build, one for other architectures, and a kernel the
    engine's formats do not name). formats: a list, else the kernel's entry of CRIT_KERNEL_FORMATS."""
    declared = weight_formats(manifest)
    if not declared or formats == EVERY_FORMAT or sweep or archs:
        return None
    if formats is None:
        try:
            formats = json.loads(os.environ.get(FORMATS_VARIABLE) or "{}").get(manifest["id"])
        except (ValueError, AttributeError):
            formats = None
        if not isinstance(formats, list):
            return None
    return sorted(set(map(str, formats)) & set(declared))


def knob_names(manifest, structure):
    return list(manifest["structures"][structure].get("knobs", {}))


def defaults(manifest, structure):
    return {name: spec["default"] for name, spec in manifest["structures"][structure].get("knobs", {}).items()}


def default_tuning(manifest):
    """A tuning with every structure on its default knobs, plus each structure's default_rows (knob overrides by row
    range, shape-independent: the kernel's hand-set rules for an untuned build)."""
    structures = {}
    for sid, spec in manifest.get("structures", {}).items():
        base = defaults(manifest, sid)
        configs, table = [base], []
        for rule in spec.get("default_rows", []):
            config = dict(base, **rule["knobs"])
            if config not in configs:
                configs.append(config)
            table.append({"key": None, "rows": rule["rows"], "config": configs.index(config)})
        structures[sid] = {"configs": configs, "table": table}
    return {"schema": TUNING_SCHEMA, "kernel": manifest["id"], "structures": structures}


def changed_orders(manifest, tuning):
    """{structure: {order knob: {"default": value, "tuned": [values]}}}: the knobs that set a summation order ("order":
    true) which the tuning's own entries take off their defaults. Such an entry gives other bits than the untuned build,
    as precise ones: the engine's results change with it. Entries taken from the kernel's shipped table (the tuning's
    "shipped") are the untuned build's own and do not count."""
    found = {}
    for sid, given in (tuning.get("structures") or {}).items():
        spec = manifest.get("structures", {}).get(sid) or {}
        order = {name: knob["default"] for name, knob in (spec.get("knobs") or {}).items() if knob.get("order")}
        carried = [json.dumps(key, sort_keys=True) for key in (tuning.get("shipped") or {}).get(sid, ())]
        configs = given.get("configs") or []
        for entry in given.get("table") or []:
            if json.dumps(entry.get("key"), sort_keys=True) in carried:
                continue
            for name, default in order.items():
                value = configs[entry["config"]].get(name, default)
                if value != default:
                    values = found.setdefault(sid, {}).setdefault(name, {"default": default, "tuned": []})["tuned"]
                    if value not in values:
                        values.append(value)
    return found


def _complete(configs, base):
    """A structure's configurations as check_tuning reads them: each over `base` (its defaults), the defaults first
    (inserted where the tuning's first configuration is another), and the shift that puts on the table's indices."""
    configs = [dict(base, **c) for c in configs or []]
    if configs and configs[0] == base:
        return configs, 0
    return [dict(base), *configs], 1


def retire(manifest, tuning):
    """The tuning with each retired structure's table moved into the structure that replaced it (kernel.json
    "retired": {old: {into, defaults, key, rename, knobs, rows}}), the one-time migration of a tuning written before a
    structure left. An old table's entries name the new structure's configurations: each old configuration over the
    old defaults, its knobs renamed (rename) and the new structure's own knobs fixed (knobs); its key gains the fields
    `key` fixes, an entry for each of their values (weights: [1, 2], an entry a weight format); rows, where given,
    replaces the entries' row ranges (an old structure tuned for every row count at once). The old rule stays: its
    entries come first (the first match wins) where they name a configuration other than its defaults, and every one
    of them where the tuning gives the new structure no table. Entries for every shape (key None) are dropped: the new
    structure's own rules give those. Every other tuning is returned as it is."""
    retired = manifest.get("retired") or {}
    given = dict(tuning.get("structures") or {})
    if not set(given) & set(retired):
        return tuning
    for old in [s for s in given if s in retired]:
        spec, source = retired[old], given.pop(old) or {}
        into = spec["into"]
        if into not in manifest.get("structures", {}):
            raise ValueError(f"{manifest['id']}: retired structure {old} names {into}, which does not exist")
        base = defaults(manifest, into)
        target = given.get(into) or {}
        configs, shift = _complete(target.get("configs"), base)
        own = [dict(e, config=e["config"] + shift) for e in target.get("table") or []]
        old_configs, old_shift = _complete(source.get("configs"), dict(spec.get("defaults") or {}))
        rename, fixed = spec.get("rename") or {}, spec.get("knobs") or {}
        moved = []
        for entry in source.get("table") or []:
            index = entry["config"] + old_shift
            if entry.get("key") is None or (index == 0 and own):
                continue
            config = dict(base, **{rename.get(k, k): v for k, v in old_configs[index].items()}, **fixed)
            if config not in configs:
                configs.append(config)
            fields = [(name, list(values)) for name, values in (spec.get("key") or {}).items()]
            keys = [dict(entry["key"])]
            for name, values in fields:
                keys = [dict(k, **{name: v}) for k in keys for v in values]
            for key in keys:
                found = {"key": key, "rows": list(spec.get("rows") or entry["rows"]), "config": configs.index(config)}
                if entry.get("length") is not None:
                    found["length"] = list(entry["length"])
                moved.append(found)
        given[into] = {"configs": configs, "table": moved + own}
    return dict(tuning, structures=given)


def check_tuning(manifest, tuning):
    """The tuning, checked against the manifest: every knob a declared one with a declared value, config 0 the
    structure's defaults (filled in when missing), every table entry naming a configuration. A tuning written before
    a structure retired is migrated first (retire), and a knob a structure retired (retired_knobs) is dropped."""
    if tuning.get("schema") != TUNING_SCHEMA or tuning.get("kernel") != manifest["id"]:
        raise ValueError(f"tuning is {tuning.get('schema')} for {tuning.get('kernel')!r}, expected {TUNING_SCHEMA} for "
                         f"{manifest['id']!r}")
    tuning = retire(manifest, tuning)
    out = {}
    for sid, spec in manifest.get("structures", {}).items():
        given = (tuning.get("structures") or {}).get(sid) or {"configs": [], "table": []}
        knobs = spec.get("knobs", {})
        # A knob the structure retired (kernel.json "retired_knobs": {name: why}) leaves a tuning written before it
        # went: dropped from each configuration, so the table still loads and names the same entries.
        retired = spec.get("retired_knobs") or {}
        configs = [dict(defaults(manifest, sid), **{k: v for k, v in c.items() if k not in retired})
                   for c in given.get("configs") or []]
        if not configs or configs[0] != defaults(manifest, sid):
            configs.insert(0, defaults(manifest, sid))
            shift = 1
        else:
            shift = 0
        for config in configs:
            for name, value in config.items():
                if name not in knobs:
                    raise ValueError(f"{manifest['id']}/{sid}: tuning sets unknown knob {name!r}")
                if value not in knobs[name]["values"]:
                    raise ValueError(f"{manifest['id']}/{sid}: knob {name}={value!r} is not one of "
                                     f"{knobs[name]['values']}")
        table = []
        for entry in given.get("table") or []:
            index = entry["config"] + shift
            if not 0 <= index < len(configs):
                raise ValueError(f"{manifest['id']}/{sid}: a table entry names configuration {entry['config']}")
            lo, hi = entry["rows"]
            found = {"key": entry.get("key"), "rows": [int(lo), int(hi)], "config": index}
            if entry.get("length") is not None:
                found["length"] = [int(entry["length"][0]), int(entry["length"][1])]
            table.append(found)
        out[sid] = {"configs": configs, "table": table}
    for sid in (tuning.get("structures") or {}):
        if sid not in manifest.get("structures", {}):
            raise ValueError(f"{manifest['id']}: tuning names unknown structure {sid!r}")
    return {"schema": TUNING_SCHEMA, "kernel": manifest["id"], "structures": out}


def _literal(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    raise ValueError(f"a CUDA knob is an integer or a boolean, not {value!r}")


def tuning_header(manifest, tuning, sweep=False, swept=()):
    """crit_tuning.h for a CUDA kernel: the configurations and lookup per structure (module docstring). A sweep build
    defines CRIT_SWEEP_BUILD and CRIT_SWEEP_STRUCTURE_<S> for each structure it tunes, so a kernel may instantiate only
    those structures' calls."""
    lines = ["// Generated by crit_kernels.build from the kernel's tuning: do not edit.", "#pragma once", ""]
    if sweep:
        lines += ["#define CRIT_SWEEP_BUILD 1"] + [f"#define CRIT_SWEEP_STRUCTURE_{c_name(s)} 1" for s in swept] + [""]
    for sid, spec in manifest.get("structures", {}).items():
        name, knobs = c_name(sid), list(spec.get("knobs", {}))
        key = spec.get("key", [])
        t = tuning["structures"][sid]
        entries = " ".join(f"X({i}{''.join(', ' + _literal(c[k]) for k in knobs)})" for i, c in enumerate(t["configs"]))
        lines.append(f"// {sid}: X(index{''.join(', ' + k for k in knobs)})")
        lines.append(f"#define CRIT_CONFIGS_{name}(X) {entries}")
        lines.append(f"#define CRIT_CONFIG_COUNT_{name} {len(t['configs'])}")
        rows = []
        for e in t["table"]:
            k = e["key"]
            wild = 1 if k is None else 0
            values = [0] * len(key) if k is None else [int(k[f]) for f in key]
            span = e.get("length") or [0, 1 << 62]
            rows.append("{" + ", ".join([str(wild)] + [str(v) for v in values] + [str(e["rows"][0]), str(e["rows"][1]),
                                                                                   str(e["config"]), str(int(span[0])),
                                                                                   str(int(span[1]))]) + "}")
        width = len(key) + 6
        lines.append(f"static const long long crit_table_{name}[][{width}] = {{{', '.join(rows) or '{0}'}}};")
        lines.append(f"static const int crit_table_size_{name} = {len(t['table'])};")
        args = "".join(f"long long {f}, " for f in key)
        lines.append("// A sweep build selects one of its configurations at run time (crit_select_S, called through")
        lines.append("// ctypes by crit_kernels.build.select): it wins over the table while it is 0 or more.")
        lines.append("// Hidden: one variable per library, so two kernels with a structure of the same name, loaded in one")
        lines.append("// process, never share it (a default-visibility symbol would bind both to the first library's copy).")
        lines.append(f'__attribute__((visibility("hidden"))) inline int crit_selected_{name} = -1;')
        lines.append(f'extern "C" __attribute__((visibility("default"), used)) inline void crit_select_{name}(int i) {{')
        lines.append(f"  crit_selected_{name} = i;")
        lines.append("}")
        lines.append(f"// The configuration for a shape ({', '.join(key) or 'no key'}), row count and length: the first")
        lines.append("// entry whose key matches (or holds for every key), whose row range holds the rows and whose length")
        lines.append("// range the length (a length below 0: any), else 0 (defaults).")
        lines += _reachable(name, key, t, sweep)
        lines.append(f"static inline int crit_lookup_{name}({args}int rows, long long length = -1) {{")
        lines.append(f"  if (crit_selected_{name} >= 0) return crit_selected_{name};")
        lines.append(f"  const long long key[{max(len(key), 1)}] = {{{', '.join(key) or '0'}}};")
        lines.append("  (void)key;")
        lines.append(f"  for (int i = 0; i < crit_table_size_{name}; ++i) {{")
        lines.append(f"    const long long* e = crit_table_{name}[i];")
        lines.append("    bool match = e[0] != 0;")
        lines.append("    if (!match) {")
        lines.append("      match = true;")
        lines.append(f"      for (int j = 0; j < {len(key)}; ++j) match = match && e[1 + j] == key[j];")
        lines.append("    }")
        lines.append(f"    if (match && rows >= e[{len(key) + 1}] && rows <= e[{len(key) + 2}] && "
                     f"(length < 0 || (length >= e[{len(key) + 4}] && length <= e[{len(key) + 5}]))) "
                     f"return (int)e[{len(key) + 3}];")
        lines.append("  }")
        lines.append("  return 0;")
        lines.append("}")
        lines.append("")
    return "\n".join(lines) + "\n"


def _reachable(name, key, structure, sweep):
    """crit_reachable_<name>_<field>(index, value) for each key field (tuning_header): whether the lookup can answer
    configuration `index` for a call whose field is `value`. Index 0 (the defaults, the answer where no entry
    matches) always; another where a table entry with that value, or one for every key, names it. Every index in a
    sweep build and where a configuration is named by no entry (a build with configs=: select() picks any)."""
    configs, table = structure["configs"], structure["table"]
    named = {e["config"] for e in table}
    every = sweep or any(i not in named for i in range(1, len(configs)))
    lines = []
    for field in key:
        lines.append(f"static constexpr bool crit_reachable_{name}_{c_name(field)}(int index, long long value) {{")
        lines += ["  (void)index;", "  (void)value;"]
        if every:
            lines += ["  return true;", "}"]
            continue
        values = {}
        for e in table:
            found = values.setdefault(e["config"], set())
            if found is not None:
                if e["key"] is None:
                    values[e["config"]] = None   # an entry for every key: every value
                else:
                    found.add(int(e["key"][field]))
        lines.append("  switch (index) {")
        lines.append("    case 0: return true;")
        for index in range(1, len(configs)):
            found = values.get(index, set())
            test = "true" if found is None else " || ".join(f"value == {v}" for v in sorted(found)) or "false"
            lines.append(f"    case {index}: return {test};")
        lines += ["    default: return false;", "  }", "}"]
    return lines


def tuning_module(manifest, tuning):
    """_crit_tuning.py for a Triton kernel: knobs(structure, key, rows, length=None), variants(structure, key) and
    launch(kernel, structure, key, knobs, call)."""
    keys = {sid: spec.get("key", []) for sid, spec in manifest.get("structures", {}).items()}
    return ('"""Generated by crit_kernels.build from the kernel\'s tuning: do not edit."""\n'
            "import json\n\n"
            f"TUNING = json.loads({json.dumps(json.dumps(tuning['structures'], sort_keys=True))})\n"
            f"KEYS = json.loads({json.dumps(json.dumps(keys, sort_keys=True))})\n"
            "SELECTED = {}   # structure -> configuration index a sweep selected (crit_kernels.build.select)\n\n\n"
            "def knobs(structure, key, rows, length=None):\n"
            "    \"\"\"The knob values for a shape key (a mapping of the structure's key fields, or None), row count and\n"
            "    length (None: any): the first table entry whose key matches (or holds for every key), whose row range\n"
            "    holds rows and whose length range (none: every length) the length, else the structure's defaults.\"\"\"\n"
            "    t = TUNING[structure]\n"
            "    if structure in SELECTED:\n"
            "        return dict(t['configs'][SELECTED[structure]])\n"
            "    fields = KEYS[structure]\n"
            "    for e in t['table']:\n"
            "        k = e['key']\n"
            "        if (k is None or (key is not None and all(int(k[f]) == int(key[f]) for f in fields))) \\\n"
            "                and e['rows'][0] <= rows <= e['rows'][1] \\\n"
            "                and (length is None or 'length' not in e or e['length'][0] <= length <= e['length'][1]):\n"
            "            return dict(t['configs'][e['config']])\n"
            "    return dict(t['configs'][0])\n\n\n"
            "def variants(structure, key):\n"
            "    \"\"\"Every knob set knobs() gives a shape key over all row counts and lengths, each once: the structure's\n"
            "    defaults and the configurations of the table entries whose key matches (or holds for every key); a\n"
            "    sweep's selection alone while one is set.\"\"\"\n"
            "    t = TUNING[structure]\n"
            "    if structure in SELECTED:\n"
            "        return [dict(t['configs'][SELECTED[structure]])]\n"
            "    fields = KEYS[structure]\n"
            "    picked = [0]\n"
            "    for e in t['table']:\n"
            "        k = e['key']\n"
            "        if e['config'] not in picked and \\\n"
            "                (k is None or (key is not None and all(int(k[f]) == int(key[f]) for f in fields))):\n"
            "            picked.append(e['config'])\n"
            "    return [dict(t['configs'][i]) for i in picked]\n\n\n"
            "COMPILED = set()   # the compiled kernels launch() has seen (their ids; Triton keeps them alive)\n\n\n"
            "def launch(kernel, structure, key, knobs, call):\n"
            "    \"\"\"Launch a Triton kernel on one knob set: call(knobs) gives the launch's (grid, arguments, options).\n"
            "    The first launch of a compiled kernel (its shape, its arguments' types and its options) also compiles\n"
            "    and loads the kernel for every other knob set the tuning holds for the shape key (variants), each with\n"
            "    its own arguments and options, launching none: a later call whose row count reads another table entry\n"
            "    compiles nothing, so what a structure launches on a request is what its first call compiled. A knob\n"
            "    set whose tiles this device's shared memory cannot hold is not loaded: it cannot run here, and a call\n"
            "    that asks for it fails, or steps down on its own launch (crit_kcore.fit).\"\"\"\n"
            "    grid, args, options = call(knobs)\n"
            "    compiled = kernel.run(*args, grid=grid, warmup=False, **options)\n"
            "    if id(compiled) not in COMPILED:\n"
            "        COMPILED.add(id(compiled))\n"
            "        for other in variants(structure, key):\n"
            "            if other != knobs:\n"
            "                grid, args, options = call(other)\n"
            "                ready = kernel.run(*args, grid=grid, warmup=True, **options)\n"
            "                load = getattr(ready, '_init_handles', None)\n"
            "                if load is not None:\n"
            "                    try:\n"
            "                        load()\n"
            "                    except Exception as error:   # Triton's OutOfResources, by name: no import here\n"
            "                        if type(error).__name__ != 'OutOfResources' or 'shared memory' not in str(error):\n"
            "                            raise\n"
            "                        continue\n"
            "                COMPILED.add(id(ready))\n"
            "    return compiled\n")


IGNORED = {"tests", "benchmarks", "bench.py", "tunings", "entry.json"}   # a kernel's files that never reach its build
# (tunings: its shipped tables, crit_kernels.shipped, which reach a build as its tuning; entry.json: its facts, crit.techniques)
# A workbench folder's own files at its top (crit kernels new, crit eval workbench): its measurement adapter and
# harness, the copy of the build crit-eval profiles, and their results.
WORKBENCH = {"kernel.py", "harness.py", "build", "check.json", "bench.json", "profile.json", "profile-ncu.txt"}


def _ignored(relative):
    """Whether a kernel's file (its path in the kernel's folder) is outside its build."""
    parts = relative.parts
    return bool(IGNORED & set(parts)) or (bool(parts) and parts[0] in WORKBENCH)


def _files_digest(folder):
    """The digest of what a kernel's build is made of: every file but its docs, tests, benchmarks and sweep bench, so
    editing those neither rebuilds the kernel nor stales a tuning."""
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                       and not p.name.endswith(".pyc") and p.suffix != ".md"
                       and not _ignored(p.relative_to(folder))):
        h.update(path.relative_to(folder).as_posix().encode())
        h.update(b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()


def core_folder(root=None):
    """The kernel core: building blocks every kernel may use, no algorithm in them (kernels/core/: CUDA headers in
    include/crit_kcore, Triton helpers in python/crit_kcore)."""
    return (Path(root) if root else library()) / "core"


def core_root(folder):
    """The kernels folder whose core a kernel's folder builds with: the nearest one above it that holds a core
    (crit's kernels/ for kernels/techniques/<family>/<id> and kernels/starters/<id>), else crit's own (a workbench
    folder outside crit)."""
    for parent in Path(folder).resolve().parents:
        if (parent / "core" / "include" / "crit_kcore").is_dir():
            return parent
    return library()


_CORE_HEADER = re.compile(r'#\s*include\s*[<"]crit_kcore/(\w+)\.cuh[>"]')
_CORE_MODULE = re.compile(r"(?:from\s+crit_kcore\s+import\s+(\([^)]*\)|[^\n#]+)|crit_kcore\.(\w+))")


def _core_used(text):
    """The core areas a source names: (CUDA headers, Triton modules)."""
    headers = set(_CORE_HEADER.findall(text))
    modules = set()
    for names, dotted in _CORE_MODULE.findall(text):
        if dotted:
            modules.add(dotted)
        for name in names.replace("(", " ").replace(")", " ").split(","):   # "a as b" names a
            if name.split() and not name.split()[0].startswith("#"):
                modules.add(name.split()[0])
    return headers, modules


def _core_digest(root=None, folder=None):
    """The digest of the core blocks a kernel uses: the headers and Triton modules its sources name, with the ones
    those name in turn, so a core edit rebuilds (and stales the tuning of) only the kernels that use what changed.
    folder None: the whole core."""
    core = core_folder(root)
    if not core.is_dir():
        return ""
    if folder is None:
        return _files_digest(core)
    files = _core_files(core, folder)
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.relative_to(core).as_posix().encode())
        h.update(b"\0")
        h.update(path.read_bytes())
    return h.hexdigest() if files else ""


def _core_files(core, folder):
    """The core files a kernel's sources name, with the ones those name in turn."""
    include, python = core / "include" / "crit_kcore", core / "python" / "crit_kcore"
    headers, modules = set(), set()
    for path in folder.rglob("*"):
        if (path.is_file() and path.suffix in (".cu", ".cuh", ".h", ".hpp", ".cpp", ".py")
                and not _ignored(path.relative_to(folder))):
            found = _core_used(path.read_text(errors="replace"))
            headers |= found[0]
            modules |= found[1]
    files, todo = set(), [include / f"{h}.cuh" for h in headers] + [python / f"{m}.py" for m in modules]
    if modules:
        todo.append(python / "__init__.py")
    while todo:
        path = todo.pop()
        if path in files or not path.is_file():
            continue
        files.add(path)
        h2, m2 = _core_used(path.read_text(errors="replace"))
        todo += [include / f"{h}.cuh" for h in h2] + [python / f"{m}.py" for m in m2]
    return files


def source_digest(kernel_id, root=None):
    """The digest of a kernel's files: a tuning names it, so a tuning made for other source is noticed."""
    folder, _ = find(kernel_id, root)
    return hashlib.sha256((_files_digest(folder) + _core_digest(core_root(folder), folder)).encode()).hexdigest()


def device_arch():
    """The current CUDA device's architecture as nvcc names it (sm_120a style for sm_90 and later, whose
    architecture-specific instructions crit's kernels may use), and its capability string ('12.0'). CRIT_BUILD_CAPABILITY
    ('12.0') names it instead of the device: a build in a process of its own (crit_plugins.kernels.prebuild) asks no
    device, so it makes no CUDA context beside the engine's."""
    given = os.environ.get("CRIT_BUILD_CAPABILITY")
    if given:
        major, minor = (int(part) for part in given.split("."))
        return (f"{major}{minor}a" if major >= 9 else f"{major}{minor}"), f"{major}.{minor}"
    import torch
    major, minor = torch.cuda.get_device_capability()
    num = f"{major}{minor}"
    return (num + "a" if major >= 9 else num), f"{major}.{minor}"


def device_capability():
    """The current CUDA device's capability string ('12.0'), or None where there is no CUDA device to ask; a build told
    its capability (CRIT_BUILD_CAPABILITY, device_arch) answers that, so it picks the shipped table the device would."""
    if os.environ.get("CRIT_BUILD_CAPABILITY"):
        return device_arch()[1]
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return device_arch()[1]
    except Exception:  # noqa: BLE001 - no torch, no driver: nothing to compare a tuning with
        return None


def foreign_tuning(tuning, capability=None):
    """Why a tuning was not made on this GPU (a phrase), or None when it was or that cannot be told. The sweep writes the
    GPU's name and compute capability into every tuning; knob choices measured on one GPU generation are no evidence
    for another (docs/CONTRIBUTION_CRITERIA.md), so a tuning swept on another capability is not applied where the
    tuning is found implicitly (an engine's tuning folder, CRIT_KERNEL_TUNING): the kernel builds with its default knobs
    and says so. A tuning without a capability (written by hand, or before the sweep recorded it) is taken as it is.
    capability: this GPU's ('12.0'), else the current CUDA device's."""
    made = (tuning or {}).get("capability")
    if not made:
        return None
    here = capability or device_capability()
    if here is None or str(made) == str(here):
        return None
    return (f"its tuning was swept on {tuning.get('device') or 'another GPU'} (compute capability {made}), not on this "
            f"GPU (compute capability {here})")


_foreign_warned = set()   # kernels whose foreign tuning was reported on stderr


def warn_foreign_tuning(kernel_id, reason, kept=False):
    """Say once per process and kernel that its tuning comes from another GPU: dropped for the default knobs, or kept
    (kept=True) where a command was given the tuning explicitly."""
    if kernel_id in _foreign_warned:
        return
    _foreign_warned.add(kernel_id)
    then = ("it is used as given, but its choices are not evidence for this GPU" if kept else
            "it builds with its default knobs instead")
    print(f"crit: kernel {kernel_id}: {reason}; {then}. `crit kernels sweep {kernel_id} --model CHECKPOINT --out "
          f"TUNING` tunes it on this GPU.", file=sys.stderr)


def cache_root():
    from crit_core import cache_home
    return Path(os.environ.get("CRIT_KERNEL_CACHE") or cache_home("kernels"))


def _generator_digest():
    """The digest of the code that writes a build's generated files (crit_tuning.h, _crit_tuning.py), so a change to
    what they hold rebuilds instead of reusing a build made with the old ones."""
    import inspect
    return hashlib.sha256((inspect.getsource(tuning_header) + inspect.getsource(tuning_module)).encode()).hexdigest()


def core_sdk_include(manifest=None):
    """Core's public headers (crit/*.h) for a kernel whose kernel.json says "core_include": true (a kernel that runs
    Core's rules on the device, such as its sampler's draws): CRIT_CORE_INCLUDE, else the crit checkout's inference/core/include
    beside kernels/. None for any other kernel."""
    if manifest is not None and not manifest.get("core_include"):
        return None
    found = os.environ.get("CRIT_CORE_INCLUDE")
    if found:
        return Path(found)
    checkout = library().parent / "inference" / "core" / "include"
    if checkout.is_dir():
        return checkout
    # An installed crit's wheel carries no C++: Core's headers are in the source `crit core build` fetched (the
    # installed release's tag), which every engine's Core library is built from.
    from crit_core.native import core_source
    core = core_source()
    return core / "include" if core is not None else checkout


def host_include(manifest=None):
    """Core's host-memory headers for plugins' native code (crit_plugins.host.INCLUDE: handoff_device.cuh, pool.h)
    for a kernel whose kernel.json says "host_include": true (a kernel that posts to or joins one of the host's
    handoffs): CRIT_HOST_INCLUDE, else the crit checkout's inference/core/python/crit_plugins/host beside kernels/. None for any
    other kernel."""
    if manifest is not None and not manifest.get("host_include"):
        return None
    found = os.environ.get("CRIT_HOST_INCLUDE")
    if found:
        return Path(found)
    checkout = library().parent / "inference" / "core" / "python" / "crit_plugins" / "host"
    if checkout.is_dir():
        return checkout
    from crit_plugins.host import INCLUDE   # an installed crit-core's package data
    return Path(INCLUDE)


def _includes(manifest):
    """The Core header folders a kernel builds with beyond the kernel core (core_include, host_include)."""
    return [i for i in (core_sdk_include(manifest), host_include(manifest)) if i is not None]


def _core_sdk_digest(manifest):
    """The digest of the Core headers a kernel with core_include or host_include builds with ("" for the others)."""
    h = hashlib.sha256()
    for include, pattern in ((core_sdk_include(manifest), "crit/**/*.h"), (host_include(manifest), "*.[hc]*")):
        if include is None:
            continue
        for path in sorted(include.glob(pattern)):
            if path.suffix in (".h", ".cuh"):
                h.update(str(path.relative_to(include)).encode() + path.read_bytes())
    return h.hexdigest()


def _build_key(folder, manifest, tuning, sweep, archs=None, swept=(), formats=None):
    import torch
    parts = [_files_digest(folder), _core_digest(core_root(folder), folder), _generator_digest(), json.dumps(tuning, sort_keys=True), str(sweep), ",".join(sorted(swept)),
             torch.__version__,
             str(torch.version.cuda), platform.python_version(), platform.system()]
    if formats is not None:   # only a build of some formats' key holds them: every format's is as before
        parts.append("formats " + ",".join(formats))
    if manifest["language"] == "cuda" or _mixed(manifest):
        parts.append(",".join(archs) if archs else device_arch()[0])
    if _mixed(manifest):
        parts.append(hashlib.sha256(_CUDA_MODULE.encode()).hexdigest())
    if manifest.get("core_include") or manifest.get("host_include"):   # only such kernels' keys hold it
        parts.append(_core_sdk_digest(manifest))
    if cross_aliases(manifest):   # only these kernels' keys hold it: every other kernel's key is as before
        import inspect
        parts.append(hashlib.sha256((_ALIAS_MODULE + inspect.getsource(alias_build_args) +
                                     inspect.getsource(_target_tuning_file)).encode()).hexdigest())
        parts.append(json.dumps(cross_aliases(manifest), sort_keys=True))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def cross_aliases(manifest):
    """The structures that alias another kernel's structure: {structure: {"kernel": id, "of": structure}}."""
    return {sid: {"kernel": spec["alias"]["kernel"], "of": spec["alias"]["of"]}
            for sid, spec in manifest.get("structures", {}).items()
            if isinstance(spec.get("alias"), dict) and spec["alias"].get("kernel")}


def _alias_specs(manifest, tuning, sweep, swept, root=None):
    """Each alias structure's target and the tuning it carries across: its configurations and table in this build, and
    whether the build is a sweep's of it (then the target's build is the sweep's of the target structure, the same
    configurations in the same order, so select() indices agree)."""
    out = {}
    for sid, target in cross_aliases(manifest).items():
        _, other = find(target["kernel"], root)
        if target["of"] not in other.get("structures", {}):
            raise ValueError(f"{manifest['id']}/{sid} aliases {target['kernel']}/{target['of']}, which does not exist")
        if other["structures"][target["of"]].get("knobs", {}) != manifest["structures"][sid].get("knobs", {}):
            raise ValueError(f"{manifest['id']}/{sid} and {target['kernel']}/{target['of']} it aliases differ in "
                             "their knobs")
        t = tuning["structures"][sid]
        out[sid] = dict(target, configs=t["configs"], table=t["table"], sweep=bool(sweep and sid in swept))
    return out


_tuning_source = None    # kernel id -> the tuning file to build it with, or None (use_tuning_source)
_alias_observers = []    # callables told of every target an alias loads (observe_aliases)


def use_tuning_source(source):
    """Where an alias's target finds its own tuning: source(kernel_id) gives the tuning file (or None: its defaults).
    crit_plugins sets it to the engine's (use_tuning(), CRIT_KERNEL_TUNING); None goes back to CRIT_KERNEL_TUNING."""
    global _tuning_source
    _tuning_source = source


def observe_aliases(observer):
    """observer(record) for every target an alias loads: {"kernel": the alias's kernel, "structure", "target",
    "of", "source": "tuned" or "built", "tuning": what tuned it (a file, or the alias's table) or None}."""
    if observer not in _alias_observers:
        _alias_observers.append(observer)


def _target_tuning_file(kernel_id):
    if _tuning_source is not None:
        found = _tuning_source(kernel_id)
        return Path(found) if found else None
    folder = os.environ.get("CRIT_KERNEL_TUNING")
    path = Path(folder) / f"{kernel_id}.json" if folder else None
    return path if path and path.is_file() else None


def alias_loaded(kernel_id, structure, spec):
    """Tell the observers that alias `structure` of kernel_id loaded its target (called by _crit_aliases.module)."""
    if spec["sweep"]:
        source, tuning = "built", None
    elif spec["table"]:
        source, tuning = "tuned", f"{kernel_id}'s tuning of {structure}"
    else:
        path = _target_tuning_file(spec["kernel"])
        source, tuning = ("tuned", str(path)) if path else ("built", None)
    record = {"kernel": kernel_id, "structure": structure, "target": spec["kernel"], "of": spec["of"],
              "source": source, "tuning": tuning}
    for observer in list(_alias_observers):
        observer(dict(record))


def alias_build_args(spec, root=None):
    """build()'s arguments for an alias's target (an _alias_specs entry): a sweep's build of the target structure with
    the alias's configurations, else the target's tuning with the alias's configurations and table for that structure
    where it names a table or more configurations than the defaults (a build with configs=: select() picks among them),
    the target's own tuning file in CRIT_KERNEL_TUNING, or its defaults, otherwise."""
    if spec["sweep"]:
        return {"configs": {spec["of"]: spec["configs"][1:]}, "sweep": True, "root": root}
    _, manifest = find(spec["kernel"], root)
    path = _target_tuning_file(spec["kernel"])
    tuning = read_tuning(path) if path else None
    foreign = foreign_tuning(tuning) if tuning else None
    if foreign:   # found implicitly, in the engine's tuning folder: another GPU's choices are not applied here
        warn_foreign_tuning(spec["kernel"], foreign)
        tuning = None
    tuning = tuning or default_tuning(manifest)
    if spec["table"] or len(spec["configs"]) > 1:   # a table, or configurations a select() picks from (configs=)
        tuning = dict(tuning, structures=dict(tuning.get("structures") or {},
                                              **{spec["of"]: {"configs": spec["configs"], "table": spec["table"]}}))
    return {"tuning": tuning, "root": root}


# _crit_aliases.py, written into the package of a kernel with structures that alias another kernel's (cross_aliases):
# module(S) is the target's package for alias S, built (alias_build_args) and imported on first use; select(S, i)
# selects configuration i of the target structure (a sweep's build).
_ALIAS_MODULE = """\"\"\"Generated by crit_kernels.build for a kernel whose structures alias other kernels' structures: do
not edit. module(structure): the target kernel's package for an alias structure (ALIASES), built with the tuning the
alias carries across; select(structure, index): a sweep's configuration of the target structure.\"\"\"
import json
import threading

ALIASES = json.loads(__ALIASES__)
KERNEL = __KERNEL__
ROOT = __ROOT__
SELECTED = {}
_loaded = {}
_lock = threading.Lock()


def module(structure):
    found = _loaded.get(structure)
    if found is None:
        from crit_kernels import build as kbuild
        with _lock:
            found = _loaded.get(structure)
            if found is None:
                spec = ALIASES[structure]
                found = kbuild.load(spec["kernel"], **kbuild.alias_build_args(spec, ROOT))
                kbuild.alias_loaded(KERNEL, structure, spec)
                if structure in SELECTED:
                    kbuild.select(found, spec["of"], SELECTED[structure])
                _loaded[structure] = found
    return found


def select(structure, index):
    if index < 0:
        SELECTED.pop(structure, None)
    else:
        SELECTED[structure] = int(index)
    found = _loaded.get(structure)
    if found is not None:
        from crit_kernels import build as kbuild
        kbuild.select(found, ALIASES[structure]["of"], index)
"""


def formats_header(declared, formats=None):
    """crit_formats.h: CRIT_FORMAT_<format> 1 for each weight format the build compiles (every one where formats is
    None), 0 for the others, so a kernel's dispatch leaves out the calls whose files it does not compile."""
    lines = ["// Generated by crit_kernels.build: the weight formats this build compiled (kernel.json's formats):",
             "// do not edit.", "#pragma once"]
    lines += [f"#define CRIT_FORMAT_{re.sub(r'[^0-9A-Za-z_]', '_', f)} {int(formats is None or f in formats)}"
              for f in sorted(declared)]
    return "\n".join(lines) + "\n"


# _crit_formats.py, written into the package of a CUDA kernel that declares weight formats: ops_for(format)
# for its Python calls, used() for crit_plugins' record.
_FORMATS_MODULE = """\"\"\"Generated by crit_kernels.build for a kernel that declares its weight formats: do not edit. BUILT: the formats this build compiled (None: every one). ops_for(format): the ops that run a format, this
build's, or for a format it lacks a build of every format's with the same tuning, compiled the first time one is
asked for; used(): the formats asked for in this process (crit_plugins.kernels records an engine's, and its next start
builds those).\"\"\"
import threading

from ._ops import ops as _own

KERNEL = __KERNEL__
ROOT = __ROOT__
BUILT = __BUILT__
_used = set()
_every = []
_lock = threading.Lock()


def ops_for(name):
    _used.add(name)
    if BUILT is None or name in BUILT:
        return _own
    if not _every:
        with _lock:
            if not _every:
                from crit_kernels.build import every_format
                _every.append(every_format(__name__.rsplit(".", 1)[0], name))
    return _every[0]


def used():
    return sorted(_used)
"""


def every_format(package, asked):
    """The ops of a build of every weight format of the kernel whose loaded build `package` (a module name) lacks the
    format `asked`: the same tuning, built (once, with its own key) and imported here. Said on stderr: the engine's
    loads did not ask for the format before, and its next start builds it with the others."""
    module = sys.modules[package]
    formats = sys.modules[package + "._crit_formats"]
    out = Path(module.__file__).resolve().parents[1]
    tuning = json.loads((out / "tuning.json").read_text(encoding="utf-8"))
    print(f"crit: {formats.KERNEL} was built for the weight formats its engine's loads asked for "
          f"({', '.join(formats.BUILT) or 'none'}), not {asked}: building it with every format", file=sys.stderr,
          flush=True)
    every = load(formats.KERNEL, tuning=tuning, shipped=False, root=formats.ROOT, formats=EVERY_FORMAT)
    return importlib.import_module(every.__name__ + "._ops").ops


def _mixed(manifest):
    """A kernel of another language (Triton) that holds CUDA sources too (kernel.json "cuda")."""
    return manifest["language"] != "cuda" and bool(manifest.get("cuda"))


def _templates():
    return Path(__file__).resolve().parent / "templates"


# _crit_cuda.py, written into a mixed kernel's package (kernel.json "cuda"): its CUDA sources compiled for the build's
# GPU, one shared library a variant, on the variant's first use (or ahead of it: build(variants=...)), into the build
# folder, with the build's crit_tuning.h and its copy of the core headers it uses.
_CUDA_MODULE = '''"""Generated by crit_kernels.build for a kernel with CUDA sources beside its Triton modules: do not edit.

library(**variant): the kernel's CUDA sources compiled as one shared library for a variant (kernel.json "cuda"
"variant": the compile-time defines CRIT_VARIANT_<name> the package picks a call by; "device": fields filled from the
GPU's properties), for this build's GPU, with this build's crit_tuning.h, cached in the build folder and loaded with
ctypes (called on the caller's stream, so CUDA graphs capture its launches); two variants asked for at once compile
side by side. used(): the variants this process loaded, each with its device fields (crit_plugins.kernels records an
engine's, so its next start compiles them before a request needs them). select(structure, index): a sweep's
configuration for every library of this build (crit_select_<S>), loaded or not yet loaded."""
import ctypes
import json
import os
import platform
import shutil
import subprocess
import threading
from pathlib import Path

CONFIG = json.loads(__CONFIG__)
BUILD = Path(__file__).resolve().parent.parent
SELECTED = {}   # structure -> configuration index (crit_kernels.build.select)
_lock = threading.Lock()
_loaded = {}
_used = {}        # name -> the full variant of a loaded library
_compiling = {}   # name -> the lock its compile holds


def _nvcc():
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    found = Path(home) / "bin" / ("nvcc.exe" if platform.system() == "Windows" else "nvcc") if home else None
    if found is None or not found.exists():
        which = shutil.which("nvcc")
        found = Path(which) if which else None
    if found is None:
        raise RuntimeError(f"{CONFIG['kernel']}'s CUDA sources compile with nvcc: none on PATH or in CUDA_HOME")
    return found


def device_fields(device=None):
    """The variant's fields read from the GPU (kernel.json "cuda" "device": field -> torch device property)."""
    import torch
    props = torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device())
    return {name: int(getattr(props, prop)) for name, prop in CONFIG["device"].items()}


def name(variant):
    return "-".join(f"{k}{int(v)}" for k, v in sorted(variant.items())) or "all"   # (a kernel without variants)


def check(variant, device_too=True):
    want = set(CONFIG["variant"]) | (set(CONFIG["device"]) if device_too else set())
    if set(variant) != want:
        raise ValueError(f"{CONFIG['kernel']}: a CUDA variant names {sorted(want)}, not {sorted(variant)}")
    for k, values in CONFIG["variant"].items():
        if values and int(variant[k]) not in values:
            raise ValueError(f"{CONFIG['kernel']}: variant field {k}={variant[k]} is not one of {values}")


def path(variant, archs=None):
    """Where the variant's library is (compiled or not)."""
    archs = archs or CONFIG["archs"]
    return BUILD / "cuda" / (name(variant) + ("" if archs == CONFIG["archs"] else "-" + "-".join(archs)) +
                             (".dll" if platform.system() == "Windows" else ".so"))


def compile_variant(variant, archs=None):
    """The variant's library path, compiled now when it is not in the build folder yet. A process that asks for one
    another process is compiling (an engine's start compiles its variants ahead, beside the engine) waits for that
    compile and takes its library (a lock file beside it; Windows: none, the first compile to finish kept)."""
    archs = archs or CONFIG["archs"]
    out = path(variant, archs)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        return _compile_variant(variant, archs, out)
    lock = os.open(str(out.with_name(out.name + ".lock")), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return out if out.exists() else _compile_variant(variant, archs, out)
    finally:
        os.close(lock)


def _compile_variant(variant, archs, out):
    tmp = out.with_name(out.name + f".tmp{os.getpid()}.{threading.get_ident()}")
    gencode = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in archs]
    # -fno-gnu-unique: a process loads several variants' libraries, which hold the same inline and template symbols;
    # GNU-unique binding would make every library use the first one's.
    pic = [] if platform.system() == "Windows" else ["-Xcompiler", "-fPIC", "-Xcompiler", "-fno-gnu-unique"]
    command = [str(_nvcc()), "-O3", "-std=c++17", "-shared", *pic, *gencode, "-I", str(BUILD / "include"),
               "-I", str(BUILD / "cuda" / "src"), *CONFIG["flags"],
               *[f"-DCRIT_VARIANT_{k}={int(v)}" for k, v in sorted(variant.items())],
               *[str(BUILD / "cuda" / "src" / s) for s in CONFIG["sources"]], "-o", str(tmp)]
    run = subprocess.run(command, capture_output=True, text=True)
    if run.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{CONFIG['kernel']} CUDA variant {name(variant)} did not compile:\\n{run.stderr[-4000:]}")
    os.replace(tmp, out)
    return out


def library(device=None, **variant):
    """The variant's library (variant: the kernel.json "cuda" "variant" fields; the device ones are read here)."""
    full = dict(variant, **device_fields(device))
    key = name(full)
    found = _loaded.get(key)
    if found is not None:
        return found
    with _lock:
        one = _compiling.setdefault(key, threading.Lock())
    with one:   # this variant's compile: another variant's goes on beside it
        found = _loaded.get(key)
        if found is None:
            check(full)
            found = ctypes.CDLL(str(compile_variant(full)))
            with _lock:
                for structure, index in SELECTED.items():
                    _apply(found, structure, index)
                _loaded[key] = found
                _used[key] = {k: int(v) for k, v in full.items()}
    return found


def used():
    """The variants this process loaded, each with its device fields."""
    with _lock:
        return [dict(variant) for variant in _used.values()]


def _apply(lib, structure, index):
    function = getattr(lib, "crit_select_" + structure.replace("-", "_"), None)
    if function is not None:
        function(int(index))


def select(structure, index):
    with _lock:
        if index < 0:
            SELECTED.pop(structure, None)
        else:
            SELECTED[structure] = int(index)
        for lib in _loaded.values():
            _apply(lib, structure, index)
'''


def _stage_cuda(folder, manifest, tuning, sweep, swept, stage, package, archs):
    """A mixed kernel's CUDA part in the build folder: crit_tuning.h and the core headers its sources use in include/,
    its sources in cuda/src/, and the package's _crit_cuda.py (_CUDA_MODULE) that compiles them a variant at a time."""
    spec = manifest["cuda"]
    include = stage / "include"
    include.mkdir(exist_ok=True)
    (include / "crit_tuning.h").write_text(tuning_header(manifest, tuning, sweep, swept))
    core = core_folder(core_root(folder))
    for path in _core_files(core, folder) if core.is_dir() else ():
        if path.suffix == ".cuh":
            target = include / path.relative_to(core / "include")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target)
    src = stage / "cuda" / "src"
    for s in spec["sources"]:
        target = src / s
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(folder / s, target)
    config = {"kernel": manifest["id"], "sources": list(spec["sources"]), "flags": list(spec.get("flags", [])),
              "variant": spec.get("variant", {}), "device": spec.get("device", {}),
              "archs": list(archs) if archs else [device_arch()[0]]}
    (stage / package / "_crit_cuda.py").write_text(
        _CUDA_MODULE.replace("__CONFIG__", json.dumps(json.dumps(config, sort_keys=True))))


def _cuda_module(out, package):
    """A mixed build's _crit_cuda module, loaded on its own (it imports nothing from its package)."""
    path = Path(out) / package / "_crit_cuda.py"
    name = f"_crit_cuda_{Path(out).name.replace('-', '_')}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def _cuda_variants(out, package, manifest, variants, archs):
    """Compile a mixed build's variants ahead of their use: `variants` (kernel.json "cuda" "variant" fields; the
    device's filled in), or with archs (a build check) the manifest's "check" variants for those architectures."""
    module = _cuda_module(out, package)
    if archs:
        for variant in manifest["cuda"].get("check", []):
            module.check(variant, device_too=False)
            module.compile_variant(dict(variant), archs=list(archs))
        return
    fields = None
    wanted = []
    for variant in variants or []:
        if not set(module.CONFIG["device"]) <= set(variant):   # the device's fields, read here
            fields = module.device_fields() if fields is None else fields
            variant = dict(variant, **fields)
        module.check(variant)
        wanted.append(dict(variant))
    _side_by_side([lambda variant=variant: module.compile_variant(variant) for variant in wanted])


def _side_by_side(calls):
    """Run the compiles `calls` at once: the first on this process's own slot, every other on a slot of make's
    jobserver where MAKEFLAGS names one (crit_plugins.kernels.prebuild's), else up to a core each."""
    if len(calls) <= 1:
        for call in calls:
            call()
        return
    import concurrent.futures
    shared = re.search(r"--jobserver-auth=fifo:(\S+)", os.environ.get("MAKEFLAGS", ""))
    width = len(calls) if shared else min(len(calls), os.cpu_count() or 1)

    def run(index, call):
        if index == 0 or not shared:
            return call()
        with _jobserver_slot(shared[1]):
            return call()
    with concurrent.futures.ThreadPoolExecutor(width) as pool:
        for future in [pool.submit(run, i, call) for i, call in enumerate(calls)]:
            future.result()


@contextlib.contextmanager
def _jobserver_slot(fifo):
    """One slot of make's jobserver at `fifo`, held for the block (nothing held where the FIFO cannot be opened)."""
    try:
        fd = os.open(fifo, os.O_RDWR)
    except OSError:
        yield
        return
    try:
        token = os.read(fd, 1)   # waits for a free slot
        try:
            yield
        finally:
            os.write(fd, token)
    finally:
        os.close(fd)


def _resolved(kernel_id, folder, manifest, tuning, knobs, configs, sweep, root, archs, shipped, model=None,
              matrices=None, formats=None):
    """build()'s tuning as it builds it, the structures swept, the build key, the package's folder and name, and the
    weight formats it compiles (built_formats; None, every one's, where that build is made and theirs is not: an
    engine's first start, which recorded the formats, made it)."""
    if knobs is not None:
        tuning = {"schema": TUNING_SCHEMA, "kernel": kernel_id,
                  "structures": {sid: {"configs": [dict(defaults(manifest, sid), **(knobs.get(sid) or {}))],
                                       "table": [{"key": None, "rows": [0, 1 << 30], "config": 0}]}
                                 for sid in manifest.get("structures", {})}}
        tuning = check_tuning(manifest, tuning)
        # check_tuning puts the defaults first when the sweep's configuration differs from them: point every row at
        # the sweep's configuration, the last one.
        for t in tuning["structures"].values():
            for e in t["table"]:
                e["config"] = len(t["configs"]) - 1
    elif configs is not None:
        structures = {}
        for sid in manifest.get("structures", {}):
            base = defaults(manifest, sid)
            listed = [base] + [dict(base, **c) for c in configs.get(sid, []) if dict(base, **c) != base]
            structures[sid] = {"configs": listed, "table": []}
        tuning = check_tuning(manifest, {"schema": TUNING_SCHEMA, "kernel": kernel_id, "structures": structures})
    else:
        foreign = foreign_tuning(tuning) if (tuning and not archs) else None
        if foreign:   # given explicitly (crit kernels build --tuning, gates --tuning): kept, with a warning
            warn_foreign_tuning(kernel_id, foreign, kept=True)
        if shipped and not archs:   # the shapes the tuning lacks from the table swept on this capability, if any
            from . import shipped as shipped_tables
            tuning = shipped_tables.apply(kernel_id, manifest, tuning, root, model=model, matrices=matrices)[0]
        else:
            tuning = check_tuning(manifest, tuning) if tuning else default_tuning(manifest)
    swept = sorted(configs) if (sweep and configs) else sorted(knobs) if (sweep and knobs) else []
    formats = built_formats(manifest, formats, sweep, archs)
    key = _build_key(folder, manifest, tuning, sweep, archs, swept, formats)
    if formats is not None and not _seeded(cache_root() / f"{kernel_id}-{key}"):
        every = _build_key(folder, manifest, tuning, sweep, archs, swept)
        if _seeded(cache_root() / f"{kernel_id}-{every}"):   # built already, it runs these too
            key, formats = every, None
    out = cache_root() / f"{kernel_id}-{key}"
    package = f"{manifest['package']}_{key}"
    return tuning, swept, key, out, package, formats


def _seeded(out):
    """Whether the build `out` is made: made here, or copied now from a carried build of its name (CARRIED_VARIABLE),
    without its compiled bytecode, locks and partial files."""
    if (out / "complete").exists():
        return True
    for root in os.environ.get(CARRIED_VARIABLE, "").split(os.pathsep):
        carried = Path(root) / out.name if root else None
        if carried is None or not (carried / "complete").is_file():
            continue
        stage = out.with_name(out.name + f".tmp{os.getpid()}.{threading.get_ident()}")
        shutil.rmtree(stage, ignore_errors=True)
        try:
            shutil.copytree(carried, stage, ignore=shutil.ignore_patterns("__pycache__", "*.lock", "*.tmp*"))
            stage.rename(out)
            with _lock:
                _copied.add(out.name)
        except OSError:   # another process copied it meanwhile, or the copy failed: it is compiled as before
            shutil.rmtree(stage, ignore_errors=True)
        return (out / "complete").exists()
    return False


_given = {}      # build folder name -> folder: the builds build() gave this process (given())
_copied = set()  # the names of the builds this process copied from carried ones (_seeded)


def copied():
    """The names of the builds this process copied from carried ones instead of compiling them."""
    with _lock:
        return set(_copied)


def given():
    """The builds build() gave this process (made, found or copied from a carried one), each its folder: the ones an
    engine loaded, which its package carries (crit_plugins.kernels.carry_compiled)."""
    with _lock:
        return list(_given.values())


def weight(kernel_id, root=None):
    """How long a kernel's build compiles, roughly, to start the longest builds first (crit_plugins.kernels.prebuild):
    (its CUDA files, their bytes). A file is one compile, the build's files compile side by side, and a kernel of many
    files is one whose template copies were split across them (mma-rows: 17 files, about 45 s for a first build). A
    Triton kernel's build compiles nothing (0, 0)."""
    folder, manifest = find(kernel_id, root)
    sources = [folder / s for s in manifest.get("sources", []) if s.endswith(".cu")]
    return len(sources), sum(s.stat().st_size for s in sources if s.is_file())


def built(kernel_id, *, tuning=None, shipped=True, root=None, model=None, matrices=None, variants=None, formats=None):
    """Whether build(kernel_id, tuning=, shipped=, model=, matrices=, variants=, formats=) would find its package built
    (and the targets its aliases forward to, and the CUDA variants given with their device fields): load() then only
    imports it."""
    folder, manifest = find(kernel_id, root)
    tuning, swept, _, out, package, _ = _resolved(kernel_id, folder, manifest, tuning, None, None, False, root, None,
                                                  shipped, model, matrices, formats)
    if not _seeded(out):
        return False
    if variants and _mixed(manifest):
        module = _cuda_module(out, package)
        if not all(module.path(variant).exists() for variant in variants):
            return False
    if cross_aliases(manifest):
        for spec in _alias_specs(manifest, tuning, False, swept, root).values():
            args = alias_build_args(spec, root)
            if not built(spec["kernel"], tuning=args.get("tuning"), shipped=args.get("shipped", True), root=root):
                return False
    return True


def build(kernel_id, *, tuning=None, knobs=None, configs=None, sweep=False, root=None, verbose=False, archs=None,
          variants=None, shipped=True, model=None, matrices=None, formats=None):
    """Compile (CUDA) or stage (Triton) kernel_id and return (package folder, package name, build key) without
    importing it. tuning: a tuning dict for this kernel (None: its default tuning); knobs: {structure: {knob: value}},
    a single configuration per structure, which replaces the tuning; configs: {structure: [knob dicts]}, several
    configurations a structure holds at once (the sweep's builds: the defaults are index 0, the given ones follow in
    order, select() picks one at run time), which replaces the tuning; sweep: define
    CRIT_SWEEP_BUILD; archs: compile for these architectures (nvcc names: 80, 86, 89, 90a, 100a, 120a) instead of the
    current device's, to check that the kernel builds for every one it claims (such a build is not for loading; a
    mixed kernel compiles its kernel.json "cuda" "check" variants); variants: a mixed kernel's CUDA variants to compile
    now rather than on first use, side by side (a sweep's builds, before it holds the GPU; an engine's start, the
    variants its last load used: crit_plugins.kernels.prebuild), with the device's fields or read from the device
    here; shipped: with tuning (or none), the table
    the kernel carries for this GPU's compute capability fills the shapes the tuning lacks (crit_kernels.shipped; False:
    the tuning as given, or the default knobs: an untuned build); model and matrices: a checkpoint folder and a file of
    the matrices an engine of it loaded, whose shapes pick the shipped table's entries (crit_kernels.shipped.apply:
    the configurations that engine runs, not every one swept); formats: the weight formats to compile of a kernel with
    declared formats (built_formats: None, the engine's in CRIT_KERNEL_FORMATS; EVERY_FORMAT)."""
    folder, manifest = find(kernel_id, root)
    if manifest["language"] != "cuda":   # every launched Triton kernel says which arguments follow the request
        from .specialization import problems
        unsaid = problems(folder / "torch-ext" / manifest["package"])
        if unsaid:
            raise ValueError(f"{kernel_id}: " + "; ".join(unsaid) + " (crit_kernels.specialization: an argument that "
                             "follows the request and stays specialized compiles a kernel on a request)")
    tuning, swept, key, out, package, formats = _resolved(kernel_id, folder, manifest, tuning, knobs, configs, sweep,
                                                          root, archs, shipped, model, matrices, formats)
    done = out / "complete"
    if not done.exists():
        with _build_lock(out):   # one compile a build, however many processes ask for it at once
            if not _seeded(out):
                _build_package(kernel_id, folder, manifest, tuning, sweep, swept, archs, root, verbose, out, package,
                               formats)
    # The targets the package forwards to, built with it (before a sweep holds the GPU), after it: a first start builds
    # the target in a process of its own, and this one waits for it (_build_lock) with its own files compiled.
    if cross_aliases(manifest) and not archs:
        for spec in _alias_specs(manifest, tuning, sweep, swept, root).values():
            build(spec["kernel"], verbose=verbose, **alias_build_args(spec, root))
    if _mixed(manifest) and (variants or archs):
        _cuda_variants(out, package, manifest, variants, archs)
    if not archs:
        with _lock:
            _given[out.name] = out
    return out, package, key


@contextlib.contextmanager
def _build_lock(out):
    """Held while the build `out` is made (a lock file in the kernel cache's .locks): a process that asks for the same
    build waits for it and then finds it made, instead of compiling it beside it. A first start builds an engine's
    kernels at once, and decode-gemv three times over (fp8-block-rows and int-block-experts build it, the target of
    their aliases, besides its own build). Windows: no lock, the first build to finish kept."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    folder = out.parent / ".locks"
    folder.mkdir(parents=True, exist_ok=True)
    lock = os.open(str(folder / f"{out.name}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def _build_package(kernel_id, folder, manifest, tuning, sweep, swept, archs, root, verbose, out, package, formats=None):
    """Compile (CUDA) or stage (Triton) the package into a scratch folder and rename it to `out` (build())."""
    stage = out.with_name(out.name + f".tmp{os.getpid()}")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    pkg = stage / package
    shutil.copytree(folder / "torch-ext" / manifest["package"], pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_ops.py"))
    (stage / "tuning.json").write_text(json.dumps(tuning, indent=1, sort_keys=True))
    if manifest["language"] == "cuda":
        _compile(folder, manifest, tuning, sweep, stage, package, verbose, archs, swept, formats)
        (pkg / "_ops.py").write_text(
            "import torch\n\n"
            f"ops = getattr(torch.ops, {package!r})\n\n\n"
            "def add_op_namespace_prefix(op_name: str) -> str:\n"
            f"    return f\"{package}::{{op_name}}\"\n")
    else:
        (pkg / "_ops.py").write_text("ops = None\n\n\ndef add_op_namespace_prefix(op_name: str) -> str:\n"
                                     "    return op_name\n")
        if _mixed(manifest):
            _stage_cuda(folder, manifest, tuning, sweep, swept, stage, package, archs)
    (pkg / "_crit_tuning.py").write_text(tuning_module(manifest, tuning))
    if weight_formats(manifest):
        (pkg / "_crit_formats.py").write_text(
            _FORMATS_MODULE.replace("__KERNEL__", repr(kernel_id)).replace("__ROOT__", repr(str(root)) if root else "None")
            .replace("__BUILT__", "None" if formats is None else repr(tuple(formats))))
    if cross_aliases(manifest):
        specs = _alias_specs(manifest, tuning, sweep, swept, root)
        (pkg / "_crit_aliases.py").write_text(
            _ALIAS_MODULE.replace("__ALIASES__", json.dumps(json.dumps(specs, sort_keys=True)))
            .replace("__KERNEL__", repr(kernel_id)).replace("__ROOT__", repr(str(root)) if root else "None"))
    (stage / "complete").write_text(json.dumps({"kernel": kernel_id, "package": package}))
    if out.exists():
        shutil.rmtree(stage, ignore_errors=True)   # another process built it meanwhile
    else:
        try:
            stage.rename(out)
        except OSError:
            shutil.rmtree(stage, ignore_errors=True)


# The torch and Python headers kernels' bindings include (crit_kcore/torch.cuh's, the torch-ext registration's and the
# CUDA context and guard), precompiled once for a compiler, torch and set of host flags: the same on every GPU, and
# most of a binding file's compile (4-6 s each, about 20 files in an engine's kernels).
_BINDING_HEADERS = ("Python.h", "torch/library.h", "ATen/core/Tensor.h", "ATen/ops/empty.h", "ATen/ops/from_blob.h",
                    "ATen/ops/zeros.h", "ATen/cuda/CUDAContext.h", "c10/cuda/CUDAGuard.h", "optional", "vector")


def _host_flags(cxx):
    """The flags torch's extension builder gives a kernel's host (.cpp) files with extra_cflags `cxx`, but the
    extension's name and its -I folders (a precompiled header does not depend on them); None where its builder cannot
    say."""
    import inspect
    import tempfile
    from torch.utils import cpp_extension
    write = getattr(cpp_extension, "_write_ninja_file_to_build_library", None)
    if write is None:
        return None
    try:
        with tempfile.TemporaryDirectory() as scratch:
            ninja = Path(scratch) / "build.ninja"
            given = {"path": str(ninja), "name": "crit_binding", "sources": [str(Path(scratch) / "a.cpp")],
                     # an arch of nvcc's own, or the builder asks the device for one (the host flags do not change)
                     "extra_cflags": list(cxx), "extra_cuda_cflags": ["-gencode=arch=compute_80,code=sm_80"],
                     "extra_sycl_cflags": [], "extra_ldflags": [],
                     "extra_include_paths": [], "with_cuda": True, "with_sycl": False, "is_standalone": False}
            takes = inspect.signature(write).parameters
            write(**{k: v for k, v in given.items() if k in takes})
            line = next(line for line in ninja.read_text().splitlines() if line.startswith("cflags = "))
    except Exception:  # noqa: BLE001 - no precompiled header: the bindings parse their headers as they did
        return None
    import shlex
    flags = shlex.split(line[len("cflags = "):])
    return [f for f in flags if not f.startswith(("-DTORCH_EXTENSION_NAME=", "-I"))]


_binding_headers = {}


def binding_header(cxx, wait=False):
    """["-include", header] for a kernel's host files where the host compiler is GCC: the header includes
    _BINDING_HEADERS, and GCC reads its precompiled form (header.gch beside it, .binding-pch in the kernel cache) where it
    is there and was made by this compiler with these flags (GCC checks; it parses the header where not, the same
    declarations either way). The first build to ask starts the precompile in the background, and files compiled once
    it is done use it; wait: precompile it now, or wait for the precompile another process runs
    (precompile_bindings). [] on Windows and other compilers. CRIT_KERNEL_PCH=0: never."""
    if platform.system() == "Windows" or os.environ.get("CRIT_KERNEL_PCH", "1") == "0":
        return []
    key = tuple(cxx)
    if key in _binding_headers and not wait:
        return _binding_headers[key]
    _binding_headers[key] = found = []
    try:
        import subprocess
        import torch
        from torch.utils import cpp_extension
        compiler = shutil.which(cpp_extension.get_cxx_compiler()) or ""
        version = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=30).stdout
        if not compiler or "Free Software Foundation" not in version:
            return found
        flags = _host_flags(cxx)
        if flags is None:
            return found
        text = "// Generated by crit_kernels.build (binding_header): do not edit.\n" + "".join(
            f"#include <{h}>\n" for h in _BINDING_HEADERS)
        digest = hashlib.sha256(json.dumps([os.path.realpath(compiler), version, torch.__version__,
                                            getattr(torch.version, "git_version", ""),
                                            str(Path(torch.__file__).resolve().parent), flags, text]).encode())
        folder = cache_root() / ".binding-pch" / digest.hexdigest()[:24]
        header = folder / "crit_binding.h"
        if not header.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            partial = folder / f"crit_binding.h.tmp{os.getpid()}"
            partial.write_text(text, encoding="utf-8")
            os.replace(partial, header)
        if not (folder / "crit_binding.h.gch").is_file():
            _precompile(compiler, flags, header, wait)
        found += ["-include", str(header)]
    except Exception:  # noqa: BLE001 - the bindings parse their headers as they did
        del found[:]
    return found


def _precompile(compiler, flags, header, wait=False):
    """Start GCC precompiling `header` into header.gch in the background, unless another process is (a lock file
    held while it runs); it writes a scratch file and renames it, so a compile never reads half of one. wait: run it
    here, after waiting for the lock where another process holds it (and precompile only if it left no header.gch)."""
    import subprocess
    try:
        import fcntl
    except ImportError:
        return
    lock = os.open(str(header) + ".lock", os.O_CREAT | os.O_RDWR, 0o644)
    gch = str(header) + ".gch"
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except OSError:
        os.close(lock)
        return
    if wait and os.path.isfile(gch):
        os.close(lock)
        return
    scratch = f"{gch}.tmp{os.getpid()}"
    command = " ".join(__import__("shlex").quote(a) for a in [compiler, *flags, "-x", "c++-header", str(header),
                                                                 "-o", scratch])
    # The lock is the child's too (pass_fds): it is held until the precompile ends, wherever this process is by then.
    child = subprocess.Popen(["sh", "-c", f'{command} >/dev/null 2>&1 && mv -f "$1" "$2"; rm -f "$1"', "sh", scratch,
                              gch], pass_fds=(lock,), stdin=subprocess.DEVNULL, start_new_session=True)
    os.close(lock)
    if wait:
        child.wait()


HOST_FLAGS = ["-O3", "-DCUDA_KERNEL"]   # every kernel's host flags, before its kernel.json's cxx_flags (_compile)


def precompile_bindings():
    """Precompile the torch headers kernels' bindings include (binding_header) for the host flags of a kernel that
    adds none, and wait for it: they are the same on any GPU, so `crit core build` makes them once and a first start's
    bindings read them instead of each parsing torch's headers (3-4 s a file instead of 10-14). The header's path, or
    None where there is nothing to precompile (Windows, another compiler, CRIT_KERNEL_PCH=0) or it failed."""
    given = binding_header(HOST_FLAGS, wait=True)
    if not given or not Path(given[1] + ".gch").is_file():
        return None
    return Path(given[1])


def _compile(folder, manifest, tuning, sweep, stage, package, verbose, archs=None, swept=(), formats=None):
    from torch.utils import cpp_extension
    arch, capability = device_arch() if not archs else (None, None)
    allowed = [c.rstrip("a") for c in manifest.get("capabilities", [])]
    if not archs and allowed and capability not in allowed:
        raise RuntimeError(f"{manifest['id']} builds for compute capabilities {', '.join(manifest['capabilities'])}, "
                           f"not this device's {capability}")
    include = stage / "include"
    include.mkdir()
    (include / "crit_tuning.h").write_text(tuning_header(manifest, tuning, sweep, swept))
    shutil.copy(_templates() / "registration.h", include / "registration.h")
    declared = weight_formats(manifest)
    if declared:
        (include / "crit_formats.h").write_text(formats_header(declared, formats))
    left_out = {s for f, files in declared.items() if formats is not None and f not in formats for s in files}
    # Device files first, in kernel.json's order (the longest to compile first): torch's builder starts them in this
    # order, and the host files after them find binding_header's precompiled torch headers ready on a first build.
    sources = [str(folder / s) for s in sorted(manifest["sources"], key=lambda s: not s.endswith(".cu"))
               if s not in left_out]
    gencode = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in (archs or [arch])]
    # No --split-compile: with it nvcc gives the same source other code from one build to the next (2026-12-24: a kernel
    # of mma-rows 2.8 or 3.4 us a launch by the build), and a tuning's times would not be its engine's.
    flags = ["-O3", *gencode, "-DCUDA_KERNEL"] + manifest.get("cuda_flags", [])
    cxx = HOST_FLAGS + manifest.get("cxx_flags", [])
    if platform.system() == "Windows":
        cxx = ["/O2", "/DCUDA_KERNEL"] + manifest.get("cxx_flags", [])
    cxx = cxx + binding_header(cxx)
    ldflags = [f"-l{lib}" for lib in manifest.get("libraries", [])]
    build_dir = stage / "build"
    build_dir.mkdir()
    core_include = str(core_folder(core_root(folder)) / "include")
    cpp_extension.load(name=package, sources=sources, extra_include_paths=[str(include), core_include, str(folder),
                                                                           str(folder / "torch-ext")] +
                       [str(i) for i in _includes(manifest)],
                       extra_cflags=cxx, extra_cuda_cflags=flags, extra_ldflags=ldflags, build_directory=str(build_dir),
                       is_python_module=False, with_cuda=True, verbose=verbose)
    built = list(build_dir.glob(f"{package}*.so")) + list(build_dir.glob(f"{package}*.pyd"))
    if not built:
        raise RuntimeError(f"{manifest['id']}: the build left no library in {build_dir}")
    _libraries[package] = str(built[0])   # torch's builder loaded it from there: import_build must not load it again
    shutil.copy(built[0], stage / package / built[0].name)
    shutil.rmtree(build_dir, ignore_errors=True)


def import_build(out, package):
    """Import a built package (the folder build() returned): its library first, so its ops are registered."""
    with _lock:
        if package in sys.modules:
            return sys.modules[package]
        pkg = Path(out) / package
        import torch
        if package not in _libraries:
            for lib in sorted(pkg.glob(f"{package}*.so")) + sorted(pkg.glob(f"{package}*.pyd")):
                torch.ops.load_library(str(lib))
                _libraries[package] = str(lib)
        for candidate in (core_folder() / "python",):
            if candidate.is_dir() and str(candidate) not in sys.path:
                sys.path.append(str(candidate))   # Triton kernels import crit_kcore
        spec = importlib.util.spec_from_file_location(package, pkg / "__init__.py", submodule_search_locations=[str(pkg)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[package]
            raise
        return module


def load(kernel_id, *, tuning=None, knobs=None, configs=None, sweep=False, root=None, verbose=False, shipped=True,
         model=None, matrices=None, formats=None):
    """The kernel's Python package, built for this machine (build()) and imported."""
    out, package, _ = build(kernel_id, tuning=tuning, knobs=knobs, configs=configs, sweep=sweep, root=root,
                            verbose=verbose, shipped=shipped, model=model, matrices=matrices, formats=formats)
    return import_build(out, package)


def select(module, structure, index):
    """Make a build made with configs= run configuration `index` of `structure` for every call (-1: back to its
    table). CUDA: crit_select_<S> in its library; Triton: its _crit_tuning.SELECTED. `index` counts the build's
    configurations, the structure's defaults first (a configs= entry equal to the defaults is that first one, not
    one more): an index past them is refused, naming them, where a launch raised IndexError at its first call."""
    import ctypes
    tuning_module_ = sys.modules.get(module.__name__ + "._crit_tuning")
    if tuning_module_ is not None and index >= 0 and structure in getattr(tuning_module_, "TUNING", {}):
        built = tuning_module_.TUNING[structure]["configs"]
        if index >= len(built):
            raise IndexError(f"{structure} was built with {len(built)} configurations (its defaults first, a configs= "
                             f"entry equal to them not again), not {index + 1}: {built}")
    if tuning_module_ is not None:
        if index < 0:
            tuning_module_.SELECTED.pop(structure, None)
        else:
            tuning_module_.SELECTED[structure] = index
    aliases = sys.modules.get(module.__name__ + "._crit_aliases")   # an alias: the target structure's build
    if aliases is not None and structure in aliases.ALIASES:
        aliases.select(structure, index)
    cuda_module = sys.modules.get(module.__name__ + "._crit_cuda")   # a mixed kernel's CUDA libraries
    if cuda_module is not None:
        cuda_module.select(structure, index)
    # The library as this process loaded it (the same path: another path would load and register it again).
    path = _libraries.get(module.__name__)
    if path is not None:
        function = getattr(ctypes.CDLL(path), "crit_select_" + c_name(structure), None)
        if function is not None:
            function(int(index))


def read_tuning(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != TUNING_SCHEMA:
        raise ValueError(f"{path}: not a {TUNING_SCHEMA} file")
    return data


__all__ = ["SCHEMA", "TUNING_SCHEMA", "alias_build_args", "alias_loaded", "build", "cross_aliases", "observe_aliases",
           "select", "use_tuning_source", "cache_root", "check_tuning", "core_root", "default_tuning", "defaults",
           "device_capability", "find", "foreign_tuning",
           "import_build", "library", "load", "manifests", "read_tuning", "retire", "search_roots", "source_digest",
           "tuning_header",
           "tuning_module", "warn_foreign_tuning"]
