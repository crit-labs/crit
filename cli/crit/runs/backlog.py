"""What runs learned about crit, as records, and the backlog they add up to.

A run keeps `feedback.jsonl` at its root: one `feedback_item` per line, each {schema_version, record_kind, run_id,
recorded_at, kind, source, summary, and where they apply: check, scenario, slot, plugin, kernel, gpu, architecture,
candidate_id, evidence}. The kinds (KINDS):

    preflight_failed   a preflight scenario that failed on the library's defaults (crit run preflight)
    check_failed       a serve --check item that failed, with its detail (crit run serve --check, as it records it)
    fallback           a serve --check fallback: a plugin that fell back from what its plan declared
    candidate_failed   a candidate sealed failed or check_failed, with the cause its seal gives
    own_plugin         a plugin the engine wrote (no library plugin fills its slot that way), with its slot
    changed_plugin     a library plugin the engine changed, with the files it changed
    own_kernel         a plan lever that is the engine's own code beside a yardstick (no kernel crit had served it)
    opportunity        an opportunity the run's stop record ranked
    toolkit            an item the agent added with crit run ... feedback (a fixed shape: kind toolkit, a summary
                       and where it applies)

crit run writes them as it goes: serve --check appends its failed items and fallbacks, crit run ... feedback the
agent's, and crit run ... stop the rest (derive: what the run's records hold of each other kind) with a `settled` line
that names the kinds it settled. A run that predates feedback records, or one not stopped yet, has the kinds its file
does not settle derived from its records by the same derive, so every run answers alike and an older run says what it
could not read. crit runs backlog adds them up across runs: counts by kind, slot, plugin, kernel, check, scenario, GPU
and architecture, most frequent first, each with the runs it comes from.
"""
import json
from pathlib import Path

from crit.records import now

from .survey import RunView, run_folders

FEEDBACK = "feedback.jsonl"
KINDS = ("preflight_failed", "check_failed", "fallback", "candidate_failed", "own_plugin", "changed_plugin",
         "own_kernel", "opportunity", "toolkit")
WHERE = ("check", "scenario", "slot", "plugin", "kernel", "gpu", "architecture", "candidate_id")
GROUPS = ("kind", "slot", "plugin", "kernel", "check", "scenario", "gpu", "architecture")
# What crit run ... stop settles (everything derive reads; serve --check's and the agent's are written as they come).
SETTLED_AT_STOP = ("preflight_failed", "candidate_failed", "own_plugin", "changed_plugin", "own_kernel", "opportunity")
AS_THEY_COME = ("check_failed", "fallback")


def item(run_id, kind, source, summary, **where):
    """A feedback_item record, checked."""
    if kind not in KINDS:
        raise ValueError(f"A feedback item's kind is one of {', '.join(KINDS)}, not {kind!r}")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 4000:
        raise ValueError("A feedback item's summary is 1-4000 characters of text")
    unknown = sorted(set(where) - set(WHERE) - {"evidence"})
    if unknown:
        raise ValueError(f"A feedback item says where it applies by {', '.join(WHERE)}, not {', '.join(unknown)}")
    return {"schema_version": 1, "record_kind": "feedback_item", "run_id": run_id, "recorded_at": now(), "kind": kind,
            "source": source, "summary": summary.strip(),
            **{k: v for k, v in where.items() if v not in (None, "", [], {})}}


def append(root, items):
    """Append items to the run's feedback.jsonl."""
    if not items:
        return
    with open(Path(root) / FEEDBACK, "a", encoding="utf-8", newline="\n") as stream:
        for row in items:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def toolkit(root, run_id, summary, slot=None, plugin=None, kernel=None, check=None):
    """crit run ... feedback: the agent's item about crit, in the fixed shape."""
    found = item(run_id, "toolkit", "crit run feedback", summary, slot=slot, plugin=plugin, kernel=kernel, check=check)
    append(root, [found])
    return found


def check_items(run_id, candidate_id, report, evidence, architecture=None, gpu=None):
    """serve --check's items that teach something about crit: each failed item (check_failed; a pre-check hint marked)
    and each fallback item that did not pass."""
    found = []
    for row in report:
        name, state = row.get("name") or "", row.get("state")
        if name.startswith("fallback") and state not in ("passed", "skipped"):
            found.append(item(run_id, "fallback", "crit run serve --check", row.get("detail") or name, check=name,
                              candidate_id=candidate_id, architecture=architecture, gpu=gpu, evidence=evidence))
        elif state == "failed":
            plugin = name[len("plugin_test_"):] if name.startswith("plugin_test_") else None
            found.append(item(run_id, "check_failed", "crit run serve --check",
                              f"{name}: {row.get('detail') or 'failed'}"[:4000], check=name.split("@")[0],
                              plugin=plugin, candidate_id=candidate_id, architecture=architecture, gpu=gpu,
                              evidence=evidence))
    return found


def _gpu_name(view):
    found = view.device()
    return (found or {}).get("device")


def recorded_check(run_id, report_path):
    """The line serve --check writes after its items: that report's failed items and fallbacks are in the file."""
    return {"schema_version": 1, "record_kind": "feedback_settled", "run_id": run_id, "recorded_at": now(),
            "kinds": list(AS_THEY_COME), "report": report_path}


def derive(view, kinds=KINDS, recorded=()):
    """The feedback items of `kinds` that a run's records hold (module docstring), for any run, old ones too; the
    serve --check reports in `recorded` are in the run's file already and are not read again."""
    run_id, gpu, architecture = view.run_id, _gpu_name(view), view.architecture()
    found = []
    if "preflight_failed" in kinds and (view.folder / "preflight").is_dir():
        for path in sorted((view.folder / "preflight").glob("*/preflight.json")):
            relative = path.relative_to(view.folder).as_posix()
            for row in (view.json(relative) or {}).get("items") or []:
                if row.get("state") == "failed":
                    found.append(item(run_id, "preflight_failed", "crit run preflight",
                                      f"{row.get('scenario')}: {row.get('detail') or 'failed'}"[:4000],
                                      scenario=row.get("scenario"), architecture=architecture, gpu=gpu,
                                      evidence=relative))
    if kinds_wanted(kinds, AS_THEY_COME):
        for path in sorted(view.folder.glob("candidates/*/logs/serve-check-*.json")):
            relative = path.relative_to(view.folder).as_posix()
            if relative in recorded:
                continue
            report = (view.json(relative) or {}).get("checks") or []
            found += [row for row in check_items(run_id, path.parts[-3], report, relative, architecture, gpu)
                      if row["kind"] in kinds]
    for candidate in view.candidates():
        outcome = view.outcome(candidate) or {}
        if "candidate_failed" in kinds and outcome.get("lifecycle") in ("failed", "check_failed"):
            found.append(item(run_id, "candidate_failed", "crit run seal",
                              f"{outcome['lifecycle']}: {(outcome.get('failure') or {}).get('message') or 'no cause given'}"[:4000],
                              candidate_id=candidate, architecture=architecture, gpu=gpu,
                              evidence=f"candidates/{candidate}/outcome.json"))
    if kinds_wanted(kinds, ("own_plugin", "changed_plugin")):
        found += [row for row in _plugin_items(view, architecture, gpu) if row["kind"] in kinds]
    if "own_kernel" in kinds:
        for path in sorted(view.folder.glob("plans/*/plan.json")):
            relative = path.relative_to(view.folder).as_posix()
            for lever in (view.json(relative, quiet=True) or {}).get("levers") or []:
                if isinstance(lever, dict) and lever.get("yardstick"):
                    found.append(item(run_id, "own_kernel", "crit run plan",
                                      f"{lever.get('id')}: {(lever['yardstick'] or {}).get('detail') or 'own code'}"[:4000],
                                      kernel=lever.get("id"), architecture=architecture, gpu=gpu, evidence=relative))
    if "opportunity" in kinds:
        for event in sorted(view.folder.glob("events/event-*.json")):
            value = view.json(event.relative_to(view.folder).as_posix(), quiet=True) or {}
            if value.get("event_type") != "run_stopped":
                continue
            for rank, row in enumerate((value.get("detail") or {}).get("opportunities") or [], 1):
                summary = row if isinstance(row, str) else (row.get("summary") or row.get("title") or json.dumps(row)[:400])
                found.append(item(run_id, "opportunity", "crit run stop", f"#{rank} {summary}"[:4000],
                                  architecture=architecture, gpu=gpu))
    return found


def kinds_wanted(kinds, these):
    return any(kind in kinds for kind in these)


def _plugin_items(view, architecture, gpu):
    """own_plugin and changed_plugin of the run's selected candidate (else its newest packaged one), by crit plugins
    status against this checkout's library."""
    candidate = view.state().get("selected_candidate_id")
    packaged = [c for c in view.candidates() if (view.folder / "candidates" / c / "package" / "plugins").is_dir()]
    candidate = candidate if candidate in packaged else (packaged[-1] if packaged else None)
    if candidate is None:
        return []
    from crit.plugins import status
    plugins = view.folder / "candidates" / candidate / "package" / "plugins"
    configuration = (view.candidate(candidate) or {}).get("configuration") or {}
    slots = {plugin: slot for slot, plugin in ((configuration.get("plugins") or {}).get("use") or {}).items()}
    try:
        rows = status(plugins)
    except (OSError, ValueError) as exc:
        view.unreadable.append({"record": f"candidates/{candidate}/package/plugins", "why": f"crit plugins status: {exc}"[:300]})
        return []
    found = []
    for row in rows:
        if row["state"] == "own":
            found.append(item(view.run_id, "own_plugin", "crit plugins status",
                              f"{row['name']} fills {slots.get(row['name'], 'no slot of the selection')} with the "
                              "engine's own code", plugin=row["name"], slot=slots.get(row["name"]),
                              candidate_id=candidate, architecture=architecture, gpu=gpu))
        elif row["state"] in ("changed", "differs"):
            found.append(item(view.run_id, "changed_plugin", "crit plugins status",
                              f"{row['name']} changed from the library: {', '.join(row.get('files') or [])[:3000]}",
                              plugin=row["name"], slot=slots.get(row["name"]), candidate_id=candidate,
                              architecture=architecture, gpu=gpu))
    return found


def settle(root, run_id):
    """crit run ... stop: derive the kinds the run's records settle at its end and write them, with the `settled`
    line naming them."""
    view = RunView(root)
    found = derive(view, SETTLED_AT_STOP)   # serve --check's kinds stay per report (recorded_check)
    append(root, found + [{"schema_version": 1, "record_kind": "feedback_settled", "run_id": run_id,
                           "recorded_at": now(), "kinds": list(SETTLED_AT_STOP)}])
    return found


def items_of(view):
    """A run's feedback items: its file's, and those of the kinds its file does not settle derived from its records
    (an older run's every kind but toolkit; a running one's stop kinds). Returns (items, derived kinds)."""
    rows = view.jsonl(FEEDBACK)
    kept = [row for row in rows if row.get("record_kind") == "feedback_item"]
    marks = [row for row in rows if row.get("record_kind") == "feedback_settled"]
    settled = {kind for row in marks if not row.get("report") for kind in row.get("kinds") or []}
    recorded = {row["report"] for row in marks if row.get("report")}
    missing = [kind for kind in KINDS if kind != "toolkit" and kind not in settled]
    return kept + derive(view, missing, recorded), missing


def aggregate(paths):
    """The backlog of the runs under `paths`: per group (GROUPS), every value with its count and runs, most frequent
    first; the items; what each run derived and what could not be read."""
    items, runs, unreadable = [], [], []
    for folder in run_folders(paths):
        view = RunView(folder)
        found, derived = items_of(view)
        items += [{**row, "folder": str(folder)} for row in found]
        runs.append({"run_id": view.run_id, "folder": str(folder), "items": len(found), "derived": derived})
        unreadable += [{"run": view.run_id, **entry} for entry in view.unreadable]
    groups = {}
    for group in GROUPS:
        counted = {}
        for row in items:
            value = row.get(group)
            if value is None:
                continue
            entry = counted.setdefault(value, {"value": value, "count": 0, "runs": set()})
            entry["count"] += 1
            entry["runs"].add(row["folder"])
        groups[group] = [{**entry, "runs": sorted(entry["runs"])}
                         for entry in sorted(counted.values(), key=lambda e: (-e["count"], str(e["value"])))]
    return {"runs": runs, "groups": groups, "items": items, "unreadable": unreadable}


def text(report, top=10):
    """The backlog as lines: each group's most frequent values with their counts and runs."""
    if not report["runs"]:
        return ["No runs found under the given paths."]
    lines = [f"{len(report['runs'])} runs, {len(report['items'])} feedback items"]
    for group, rows in report["groups"].items():
        if not rows:
            continue
        lines.append(f"\nby {group}:")
        for row in rows[:top]:
            lines.append(f"  {row['count']:4d}  {row['value']}  ({len(row['runs'])} runs: "
                         + ", ".join(Path(r).name for r in row["runs"][:4]) + (" ..." if len(row["runs"]) > 4 else "") + ")")
    derived = [r for r in report["runs"] if r["derived"]]
    if derived:
        lines.append(f"\n{len(derived)} runs had kinds derived from their records (older runs, or not stopped yet)")
    if report["unreadable"]:
        lines.append(f"\nCould not read {len(report['unreadable'])} records:")
        lines += [f"  {e['run']}: {e['record']} ({e['why']})" for e in report["unreadable"][:50]]
    return lines
