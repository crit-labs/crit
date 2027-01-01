"""Reusable measurements: Eval results, serve --check reports, plugin tests and A/B comparisons kept by what they
measured, so a measurement whose key is unchanged is not taken again.

A measurement's key is the content it depends on, and nothing else: its kind; its subject (a package's manifest
digest or a route digest for Eval, serve --check and A/B; a plugin's closure, the SHA-256 of every file of its
part, for a plugin test); the GPU (name and compute capability); the checkpoint (its manifest's or Eval's model
identity); the protocol (crit Eval's protocol, version and code for an Eval, crit's version for the rest); for an Eval
the environment it ran in (crit.environment: crit's code, the libraries, the driver, the switches); and the options
that change what is measured (the parts, stage, context, quality terms and headroom of an Eval). Its digest names
it. A measurement is reused only where every field of its key is the same: a lookup with any field changed finds
nothing, and says which fields differ from the nearest kept one, so a refusal reads as a reason. A reused
measurement is labelled where it lands (`reused`: the key digest, where it was measured and why it applies), and
nothing about how Eval measures changes.

An Eval is reused whole, when asked for. Without asking, a round that does not certify takes one part of an earlier one:
the fixed texts' scores (`eval-scores`), which follow from the engine's arithmetic alone. What is kept is the journal of
the round that scored them, its subject the engine without the package's name (crit.engine.routes.package_digest), and
crit-eval carries them (crit_eval.run.carry). Everything timed is measured in every round.

A store is a folder (a workspace's measurements/, an engine's measurements/):

    <kind>/<key digest>.json   {key, key_sha256, result: {path, sha256} | summary, source, recorded_at}
"""
from pathlib import Path

from crit.records import digest, now, read_json, write_json

KINDS = ("eval", "eval-scores", "serve-check", "plugin-test", "ab")
KEY_FIELDS = ("kind", "subject", "gpu", "checkpoint", "protocol", "environment", "options")
NAMED = ("environment", "options")   # the fields a refusal names by what differs in them
FOLDER = "measurements"


def measurement_key(kind, subject, gpu, checkpoint, protocol, options=None, environment=None):
    """A measurement's key (module docstring), checked. environment: crit.environment's, for a kind keyed by it."""
    if kind not in KINDS:
        raise ValueError(f"A measurement is one of {', '.join(KINDS)}, not {kind!r}")
    if not isinstance(subject, dict) or not subject:
        raise ValueError("A measurement's subject names what it measured: a package, route or plugin digest")
    return {"kind": kind, "subject": subject, "gpu": _gpu(gpu), "checkpoint": checkpoint, "protocol": protocol,
            "options": options or {}, **({"environment": environment} if environment is not None else {})}


def _gpu(gpu):
    if not gpu:
        return None
    return {"device": gpu.get("device"), "compute_capability": gpu.get("compute_capability")}


def differences(key, other):
    """The key fields in which two keys differ (subject, gpu and so on; the environment and the options by name)."""
    found = [field for field in KEY_FIELDS if field not in NAMED and key.get(field) != other.get(field)]
    for field in NAMED:
        mine, theirs = key.get(field) or {}, other.get(field) or {}
        found += [f"{field}.{name}" for name in sorted(set(mine) | set(theirs)) if mine.get(name) != theirs.get(name)]
    return found


class MeasurementStore:
    def __init__(self, root):
        self.root = Path(root)

    def _path(self, kind, key_sha):
        return self.root / kind / f"{key_sha}.json"

    def record(self, key, result=None, summary=None, source=None):
        """Keep a measurement under its key: `result` {path, sha256} of the retained result it is, or `summary` for a
        measurement whose record is small (a check's state). The newest of one key replaces the older."""
        key_sha = digest(key)
        entry = {"key": key, "key_sha256": key_sha, "recorded_at": now(), "source": source or {},
                 **({"result": result} if result else {}), **({"summary": summary} if summary is not None else {})}
        write_json(self._path(key["kind"], key_sha), entry, max_bytes=16 << 20)
        return entry

    def keep(self, entry, **source):
        """Keep a measurement recorded elsewhere (a workspace's, as crit engine add takes a run's route), as it was,
        with `source` added (the workspace its result path is relative to)."""
        path = self._path(entry["key"]["kind"], entry["key_sha256"])
        if digest(entry["key"]) != entry["key_sha256"]:
            raise ValueError(f"A kept measurement's key does not hash to its key_sha256 ({entry['key_sha256'][:12]})")
        write_json(path, {**entry, "source": {**entry.get("source", {}), **source}}, max_bytes=16 << 20)

    def find(self, key):
        """The measurement kept under exactly `key`, else None."""
        path = self._path(key["kind"], digest(key))
        return read_json(path, max_bytes=16 << 20) if path.is_file() else None

    def entries(self, kind=None):
        kinds = [kind] if kind else KINDS
        for name in kinds:
            for path in sorted((self.root / name).glob("*.json")) if (self.root / name).is_dir() else []:
                yield read_json(path, max_bytes=16 << 20)

    def nearest(self, key):
        """The kept measurement of the same kind and subject whose key differs in the fewest fields, with those
        fields: (entry, fields), or (None, None) where none measured that subject."""
        found = [(entry, differences(key, entry["key"])) for entry in self.entries(key["kind"])
                 if entry["key"].get("subject") == key["subject"]]
        if not found:
            return None, None
        return min(found, key=lambda pair: (len(pair[1]), pair[0]["recorded_at"]))

    def lookup(self, key):
        """{"reuse": entry} for a measurement whose key is unchanged, else {"refused": why}: the nearest kept
        measurement of the subject and the fields that differ, or that none measured it."""
        entry = self.find(key)
        if entry is not None:
            return {"reuse": entry, "why": "every field of its key is unchanged (" + ", ".join(KEY_FIELDS) + ")"}
        near, fields = self.nearest(key)
        if near is None:
            return {"refused": f"no {key['kind']} of this subject is kept"}
        return {"refused": f"the nearest kept {key['kind']} of this subject ({near['key_sha256'][:12]}, "
                           f"{near['recorded_at']}) differs in {', '.join(fields)}", "nearest": near["key_sha256"]}

    def of_subjects(self, subjects):
        """{kind: [entry]} of the kept measurements whose subject is one of `subjects`."""
        found = {}
        for entry in self.entries():
            if entry["key"]["subject"] in subjects:
                found.setdefault(entry["key"]["kind"], []).append(entry)
        return found


def route_measurements(store, package_sha, files):
    """{kind: [entry]} of the measurements that hold for a route: those of its package (Eval, serve --check, A/B, by
    the package digest it was measured as) and the plugin tests of the plugin closures it pins."""
    closures = plugin_closures(files)
    found = {}
    for entry in store.entries():
        subject = entry["key"]["subject"]
        if ((package_sha and subject == {"package_sha256": package_sha})
                or ("plugin" in subject and closures.get(subject["plugin"]) == subject.get("closure"))):
            found.setdefault(entry["key"]["kind"], []).append(entry)
    return found


def counts(found):
    """{kind: count} of route_measurements' result, for a report."""
    return {kind: len(entries) for kind, entries in sorted(found.items())}


def reused_label(entry, why):
    """What a reused measurement carries where it lands."""
    return {"key_sha256": entry["key_sha256"], "measured_at": entry["recorded_at"], "source": entry["source"],
            "why": why}


def plugin_closures(files):
    """{plugin part: closure digest} of a route's or package's files ({path, sha256} rows), the subjects of its
    plugin tests (crit.engine.routes.plugin_versions)."""
    from crit.engine.routes import plugin_versions
    return {part: digest(paths) for part, paths in plugin_versions(files).items()}


def invalidated(before_files, after_files, before_digest, after_digest):
    """What changing a route's files from `before_files` to `after_files` invalidates and keeps: the route-level
    measurements (Eval, serve --check, A/B, keyed by its digest) go with any change of its digest; a plugin's tests go
    only where its closure changed."""
    old, new = plugin_closures(before_files), plugin_closures(after_files)
    changed = sorted(part for part in set(old) | set(new) if old.get(part) != new.get(part))
    kept = sorted(part for part in old if new.get(part) == old[part])
    route_changed = before_digest != after_digest
    return {"route_measurements": "invalidated" if route_changed else "kept",
            "plugin_tests_invalidated": changed, "plugin_tests_kept": kept}
