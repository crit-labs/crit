"""Decisions a plugin takes from a measurement: recorded once, replayed after.

A plugin sometimes chooses between two ways to do one thing by timing both on this machine as it loads: who computes
a missed expert, where a prompt chunk's knee lies, how a layer's work splits between the host and the device. Two
loads of the same package then resolve a near-tie differently, and where the two ways do not give the same bits (an
arithmetic that follows the choice, a kernel structure below `exact`) the same request gets another text in another
process. A single-process repeat check cannot see it. So nothing an engine computes may depend on how fast something
ran in this process: a measured choice is a decision, settled through this module.

    from crit_plugins import decisions
    misses = decisions.settle(
        "my-plugin", "misses",                                   # the plugin and the decision's name
        key={"device": name, "hidden": 4096, "format": "nvfp4"},  # what the choice depends on besides the timing
        measure=lambda: {"cpu_us": 131.0, "link_us": 188.0},     # runs only when no record answers
        decide=lambda found: "cpu" if found["cpu_us"] < 0.8 * found["link_us"] else "link")

settle() returns the recorded choice where the engine's record holds this decision with the same key, and neither
measures nor decides again. Otherwise it measures, decides and keeps the result for the report. The record is a JSON
file the package carries: its configuration's "decisions" names it inside the package ("decisions":
"decisions.json"), written by `crit plugins decisions PACKAGE --model MODEL` from one load of the engine, and Core's
loader applies it before any plugin is made, so the package Eval measured decides as the package served does.
Without it CRIT_DECISIONS names a file for a quick try, and without either the engine measures on this machine
(below); the report then says so. Each engine settles its own decisions (its policy's Record, crit_plugins.policy):
two engines in one process never answer from each other's record.

The engine's telemetry carries the report under "decisions": every decision with its key, its choice, where the
choice came from ("recorded", "kept" or "measured"), the measurement, and one digest over all the choices. Two
processes whose texts part show different digests when a decision is why.

A choice is JSON (a string, a number, a list or an object of those), and so is a key. A decision that only changes
speed and never a bit (a spin time, a thread count) needs none of this.

A measurement is only as good as the engine it was taken on. The process's first load of an engine pays what no later
load does (stores built from the checkpoint, its pages read cold, kernels compiled): a spans calibration taken there
timed 2.45 s per 512 tokens where a warm load times 0.9. So every decision says how it was measured (`conditions`:
the process's load it was measured in, and whether that was the first), a record whose decision was measured on a
first load does not answer (the decision is measured again and the report says the record was cold), and `crit
plugins decisions` loads the engine twice and records the second, warm load.

A measurement is also only the engine's it was taken on: a prompt-span calibration timed with one set of kernel tables
or KV pages is another engine's after either changes, though its key (the device, the shapes, the context) is the same.
So a record names the engine it was measured on (`engine`: engine_identity, the digest of the package's configuration,
tuning tables and plugins, without the record and the compiled kernels), and a record made for another engine does not
answer: its decisions are measured again and the report says why. A record that names no engine (written before it
did) answers as before.

A decision no record answers is measured once on a machine, not at every start: a start that built nothing leaves what
it measured to the engine's later starts, in this process or another (crit_core.start_record: the same files, code and
device). They decide from that measurement (follow()), the decision's source "kept": a prompt-span calibration takes
seconds, and measured again a near-tie may fall the other way. The choice is made again, because it may also follow what
a start finds (the device memory that is free). A configuration whose "decisions" is null measures every decision at
every load, as `crit plugins decisions` asks for its warm load.
"""
import hashlib
import json
import os
import threading
from pathlib import Path

VERSION = 1
SOURCES = ("recorded", "kept", "measured")
FIELDS = ("plugin", "name", "key", "choice", "measurement", "conditions")   # a decision as a record holds it


class DecisionError(ValueError):
    pass


def _plain(value, what):
    """value through JSON, so a recorded value and a fresh one compare equal: tuples as lists, keys as text."""
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise DecisionError(f"{what} is JSON (text, numbers, lists and objects of them): {error}") from None


def _mark(plugin, name, key):
    """What tells a decision from any other: the plugin's, its name and its key."""
    return plugin, name, json.dumps(key, sort_keys=True)


class Record:
    """One engine's decisions (crit_plugins.policy.Policy.decisions): the record it settles from (`path`, the
    package's file, else CRIT_DECISIONS), what earlier starts of the engine measured (follow()) and what it settled.
    load: the engine's number among the process's loads (a decision measured in the first load says so)."""

    def __init__(self, path=None, load=1, identity=None):
        self.path = None if path is None else Path(path)
        self.load = int(load)
        self.identity = identity   # the engine settling from it (engine_identity), or None where Core gave none
        self._foreign = None       # why the record answers nothing here: it was made for another engine
        self._lock = threading.Lock()
        self._recorded = {}   # (plugin, name) -> [{"key", "choice", "measurement", "conditions"}, ...] read from the
        #                       record: one a key (a decision keyed by the context, recorded at each one it serves)
        self._read = None     # the file _recorded was read from
        self._followed = {}   # _mark() -> the decision an earlier start measured
        self._settled = {}    # (plugin, name) -> the decision as report() gives it

    def file(self):
        """The record this engine settles from, or None."""
        if self.path is not None:
            return self.path
        from .policy import DECISIONS
        return Path(os.environ[DECISIONS]) if os.environ.get(DECISIONS) else None

    def _load(self):
        path = self.file()
        if path == self._read:
            return
        self._recorded.clear()
        self._foreign = None
        if path is not None and path.is_file():
            self._recorded.update(read(path))
            made = recorded_engine(path)
            if made is not None and self.identity is not None and made != self.identity:
                self._foreign = (f"the record was made for another engine ({made[:12]}, not {self.identity[:12]}: its "
                                 "configuration, tuning tables or plugins changed since): crit plugins decisions "
                                 "records it again")
        self._read = path

    def follow(self, rows):
        """Decide from what earlier starts of the engine measured too (`rows`: their known()), where its record does
        not answer. DecisionError for rows that are no decisions."""
        found = by_name(rows, "an earlier start's decisions")
        with self._lock:
            self._followed = {_mark(plugin, name, row["key"]): {"plugin": plugin, "name": name, **row}
                              for (plugin, name), kept in found.items() for row in kept}

    def known(self):
        """What a later start of the engine may follow: the decisions this one follows and those it measured."""
        with self._lock:
            measured = {_mark(row["plugin"], row["name"], row["key"]): {k: row[k] for k in FIELDS}
                        for row in self._settled.values() if row["source"] == "measured"}
            return [row for _, row in sorted({**self._followed, **measured}.items())]

    def settle(self, plugin, name, *, key, measure, decide):
        """settle() for this engine (the module's settle())."""
        if not isinstance(key, dict):
            raise DecisionError(f"{plugin}.{name}: key is a dict of what the choice depends on")
        key = _plain(key, f"{plugin}.{name}'s key")
        with self._lock:
            self._load()
            known = self._settled.get((plugin, name))
            if known is not None and known["key"] == key:
                return known["choice"]
            rows = self._recorded.get((plugin, name)) or []
            foreign = self._foreign
            kept = self._followed.get(_mark(plugin, name, key))
        recorded = next((row for row in rows if row["key"] == key), rows[0] if rows else None)
        cold = None if recorded is None else foreign or _cold(recorded.get("conditions") or {})
        if recorded is not None and recorded["key"] == key and cold is None:
            row = {"plugin": plugin, "name": name, "key": key, "choice": recorded["choice"], "source": "recorded",
                   "measurement": recorded["measurement"], "conditions": recorded.get("conditions") or {}}
        else:
            if kept is not None:
                source, measurement, conditions = "kept", kept["measurement"], kept["conditions"]
            else:
                source, measurement = "measured", _plain(measure(), f"{plugin}.{name}'s measurement")
                conditions = {"load": self.load, "first_load": self.load <= 1}
            row = {"plugin": plugin, "name": name, "key": key,
                   "choice": _plain(decide(measurement), f"{plugin}.{name}'s choice"), "source": source,
                   "measurement": measurement, "conditions": conditions}
            if recorded is not None:
                row["stale"] = cold or "the record holds this decision for another key"
        with self._lock:
            self._settled[(plugin, name)] = row
        return row["choice"]

    def settled(self, plugin, name):
        """The decision as this engine settled it, or None (the module's settled())."""
        with self._lock:
            row = self._settled.get((plugin, name))
        return None if row is None else dict(row)

    def report(self):
        """This engine's report (the module's report())."""
        with self._lock:
            rows = [dict(row) for _, row in sorted(self._settled.items())]
        path = self.file()
        return {"record": None if path is None else str(path), "decisions": rows, "digest": digest(rows),
                "measured": sum(row["source"] == "measured" for row in rows)}


def _record():
    from .policy import current
    return current().decisions


def use_record(path, identity=None):
    """Settle decisions from the record at path (a package's decisions file). None: CRIT_DECISIONS, else no record.
    Forgets what was settled before, as a new engine's load starts, and counts a load (a decision measured in the
    process's first load says so). Inside an engine (crit_plugins.policy) it sets that engine's record, outside any
    the process's own; Core's loader gives each engine its record in its policy instead. identity: the engine's
    (engine_identity), which a record made for another engine does not answer."""
    from .policy import _LOADS, current
    current().decisions = Record(path, next(_LOADS), identity)


def record_file():
    """The record the active engine (else the process) settles from, or None."""
    return _record().file()


def read(path):
    """A record file's decisions as {(plugin, name): [{"key", "choice", "measurement", "conditions"}, ...]}, one a
    key; DecisionError for a file that is not one, or that holds one decision twice for one key."""
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DecisionError(f"{path} is no decisions record: {error}") from None
    rows = value.get("decisions") if isinstance(value, dict) else None
    if not isinstance(value, dict) or value.get("version") != VERSION or not isinstance(rows, list):
        raise DecisionError(f"{path} is no decisions record of version {VERSION} (crit plugins decisions writes one)")
    return by_name(rows, path)


def by_name(rows, where):
    """Decisions as {(plugin, name): [{"key", "choice", "measurement", "conditions"}, ...]}, one a key;
    DecisionError for rows that are none, or that hold one decision twice for one key. where: what holds them."""
    found = {}
    for row in rows:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k] for k in ("plugin", "name")) \
                or "choice" not in row or not isinstance(row.get("key"), dict):
            raise DecisionError(f"{where}: a decision is {{plugin, name, key, choice}}, not {row!r}")
        kept = found.setdefault((row["plugin"], row["name"]), [])
        key = _plain(row["key"], f"{where}: {row['plugin']}.{row['name']}'s key")
        if any(other["key"] == key for other in kept):
            raise DecisionError(f"{where}: {row['plugin']}.{row['name']} is recorded twice for one key")
        kept.append({"key": key, "choice": row["choice"], "measurement": row.get("measurement"),
                     "conditions": row.get("conditions") or {}})
    return found


def recorded_engine(path):
    """The engine a record was made for (its `engine`, engine_identity), or None where it names none."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    found = value.get("engine") if isinstance(value, dict) else None
    return found if isinstance(found, str) else None


# What a package holds that its decisions' measurements do not depend on: the record and the kernels' record
# themselves, compiled kernels (carried builds, built objects) and caches.
_NOT_ENGINE_FOLDERS = ("compiled", "__pycache__")
_NOT_ENGINE_FILES = ("manifest.json", "kernel-record.json")
_BUILT = (".so", ".cubin", ".ptx", ".o", ".a", ".pyc", ".fatbin")


def engine_identity(package, configuration):
    """The engine a package's decisions are measured on, as one digest: its configuration (without "decisions", the
    record's own name) and every file of it but the decisions record, the kernels' record, compiled kernels and
    caches: the plugins, their sources and options, the tuning tables. Two packages with the same identity time
    their decisions on the same engine."""
    package = Path(package)
    named = configuration.get("decisions")
    record = (package / named).resolve() if isinstance(named, str) else (package / "decisions.json").resolve()
    rows = []
    for path in sorted(package.rglob("*")):
        relative = path.relative_to(package)
        if (not path.is_file() or path.resolve() == record or relative.as_posix() == "configuration.json"
                or relative.as_posix() in _NOT_ENGINE_FILES or path.suffix in _BUILT
                or any(part in _NOT_ENGINE_FOLDERS for part in relative.parts)):
            continue
        rows.append([relative.as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()])
    kept = {key: value for key, value in configuration.items() if key != "decisions"}
    text = json.dumps({"configuration": kept, "files": rows}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def merge(*reports):
    """The decisions of several engines' reports (report()["decisions"]) as one record's rows: each decision once a
    key, the first report's where two hold it (a decision whose key names no context is one row whatever context
    each engine served)."""
    found = {}
    for rows in reports:
        for row in rows:
            found.setdefault(_mark(row["plugin"], row["name"], row["key"]), row)
    return list(found.values())


def _cold(conditions):
    """Why a recorded decision's measurement is not one to replay (a first, cold load's), or None."""
    if "first_load" not in conditions:
        return ("the record does not say how this decision was measured (a record written before decisions carried "
                "their conditions was measured on a first, cold load): crit plugins decisions records it again")
    if conditions["first_load"]:
        return ("the record measured this decision on a first load (cold: stores built, pages read cold, kernels "
                "compiled)")
    return None


def settle(plugin, name, *, key, measure, decide):
    """The choice of decision `name` of `plugin`: the record's where it holds this decision with an equal key, else
    decide(measure()). key: a dict of everything the choice depends on besides the measurement (the device, the
    shapes, the format, the options that bound it); a record with another key is not this decision and is measured
    again, and so is one measured on a first load (module docstring). The second call of an engine returns the
    first's choice without measuring. The engine is the active one (crit_plugins.policy), else the process."""
    return _record().settle(plugin, name, key=key, measure=measure, decide=decide)


def settled(plugin, name):
    """The decision `name` of `plugin` as the active engine settled it ({key, choice, source, measurement}), or
    None."""
    return _record().settled(plugin, name)


def digest(rows):
    """One hash over the choices of rows (each decision's plugin, name, key and choice, in order of plugin and name):
    equal in two processes that decided alike."""
    text = json.dumps([[r["plugin"], r["name"], r["key"], r["choice"]]
                       for r in sorted(rows, key=lambda r: (r["plugin"], r["name"]))], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def report():
    """{"record": the file or None, "decisions": [each settled decision], "digest", "measured": how many of them this
    engine measured}: what the engine's telemetry carries (of the active engine, else the process's). measured above
    0 means another load may decide otherwise."""
    return _record().report()


def write(path, rows=None, identity=None):
    """Write the settled decisions (or rows) as a record at path, made for the engine `identity` names
    (engine_identity), and return how many it holds."""
    rows = report()["decisions"] if rows is None else rows
    kept = [{k: row[k] for k in FIELDS if k in row} for row in rows]
    text = json.dumps({"version": VERSION, "decisions": kept, **({"engine": identity} if identity else {})},
                      indent=2, sort_keys=True) + "\n"
    Path(path).write_text(text, encoding="utf-8", newline="\n")
    return len(kept)
