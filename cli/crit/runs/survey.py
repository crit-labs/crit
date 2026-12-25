"""Read runs as their records stand, old ones too: every fact a survey needs, each read on its own, so a record a run
lacks or that does not parse costs that fact only and is listed in `unreadable` (what, and why) rather than failing the
survey. Nothing here verifies a run (crit run show does); it reads what is there.
"""
from datetime import datetime, timezone
from functools import cached_property
import json
from pathlib import Path

RUN_FILE = "run.json"
DEPTH = 4   # how far below a given path a survey looks for runs (a session folder, its runs/ or work/, a run)


def run_folders(paths):
    """Every run folder (one holding run.json) at or below each path, at most DEPTH levels down, once each."""
    found = {}
    for path in paths:
        path = Path(path).expanduser().absolute()
        if (path / RUN_FILE).is_file():
            found[path.resolve()] = path
            continue
        frontier = [path]
        for _ in range(DEPTH):
            frontier = [child for folder in frontier if folder.is_dir()
                        for child in sorted(folder.iterdir()) if child.is_dir() and not child.name.startswith(".")]
            for folder in frontier:
                if (folder / RUN_FILE).is_file():
                    found[folder.resolve()] = folder
            frontier = [folder for folder in frontier if not (folder / RUN_FILE).is_file()]
    return sorted(found.values())


def when(value):
    """A record's timestamp as an aware datetime, or None."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class RunView:
    """One run's records, read leniently (module docstring)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.unreadable = []
        self.run = self.json(RUN_FILE) or {}
        self.run_id = self.run.get("run_id") or self.folder.name
        self.spec = self.run.get("spec") or {}

    def json(self, relative, quiet=False):
        """The JSON record at `relative`, or None (noted in `unreadable` unless `quiet` or simply absent and quiet)."""
        path = self.folder / relative
        if not path.is_file():
            if not quiet:
                self.unreadable.append({"record": relative, "why": "absent"})
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.unreadable.append({"record": relative, "why": f"{type(exc).__name__}: {exc}"[:300]})
            return None

    def jsonl(self, relative):
        """The JSON lines at `relative` ([] when absent); a line that does not parse is noted and skipped."""
        path = self.folder / relative
        if not path.is_file():
            return []
        rows = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                self.unreadable.append({"record": f"{relative}:{number}", "why": f"JSONDecodeError: {exc}"[:300]})
        return rows

    def candidates(self):
        """The run's candidate ids, in order."""
        folder = self.folder / "candidates"
        return sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []

    def outcome(self, candidate):
        return self.json(f"candidates/{candidate}/outcome.json", quiet=True)

    def candidate(self, candidate):
        return self.json(f"candidates/{candidate}/candidate.json", quiet=True)

    @cached_property
    def events(self):
        """The run's events in order; one that does not read is noted and left out."""
        found = (self.json(path.relative_to(self.folder).as_posix()) for path in
                 sorted(self.folder.glob("events/event-*.json")))
        return [event for event in found if event is not None]

    def state(self):
        """Where the run's events leave it (crit.run.events.standing)."""
        from crit.run.events import standing
        return standing(self.events)

    def cost(self):
        return self.json("cost.json", quiet=True)

    def device(self):
        """The run's GPU: the context's device name (and compute capability from its device file, when readable)."""
        context = (self.spec.get("hardware_constraints") or {}).get("context") or {}
        found = {"device": context.get("device"), "compute_capability": None}
        if context.get("device_file") and Path(context["device_file"]).is_file():
            try:
                probe = json.loads(Path(context["device_file"]).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                probe = {}   # the name from the run's context stands
            found["device"] = found["device"] or probe.get("device")
            found["compute_capability"] = probe.get("compute_capability")
        return found if found["device"] or found["compute_capability"] else None

    def architecture(self):
        """The run's architecture as its recon or preflight named it (the model plugin, else config model_type)."""
        for path in sorted((self.folder / "preflight").glob("*/preflight.json")) if (self.folder / "preflight").is_dir() else []:
            value = self.json(path.relative_to(self.folder).as_posix(), quiet=True) or {}
            plugin = (value.get("facts") or {}).get("model_plugin")
            if plugin:
                return plugin
        recon = self.json("work/recon.json", quiet=True) or {}
        config = recon.get("config") or {}
        return config.get("model_type") or None

    def attempts(self):
        """Every attempt's reservation and result: [{candidate_id, attempt_id, operation, reserved_at, ended_at,
        outcome}], results that are absent given as None."""
        rows = []
        for reservation in sorted(self.folder.glob("candidates/*/attempts/*/reservation.json")):
            relative = reservation.relative_to(self.folder).as_posix()
            value = self.json(relative, quiet=True) or {}
            result = self.json(relative.replace("reservation.json", "result.json"), quiet=True) or {}
            rows.append({"candidate_id": value.get("candidate_id") or reservation.parts[-4],
                         "attempt_id": value.get("attempt_id") or reservation.parent.name,
                         "operation": value.get("operation"), "reserved_at": when(value.get("reserved_at")),
                         "ended_at": when(result.get("ended_at")), "outcome": result.get("outcome")})
        return rows
