"""crit runs starts: whether starting from an engine pays. Each run records what it started from in its request
(`onto_engine`, with `port` for a port to another GPU; `origin_engine` for --from-engine; neither, from scratch:
start_of) and, once `crit run cost` accounted it, what it took (cost.json, which states its start too). This compares
the runs of each start: active hours (wall hours where cost.json has no idle stretches), agent tokens and
API-equivalent USD, both for the whole run and up to its first qualifying candidate (the first sealed completed, which
passed its gates), how many candidates that took, and where the time went (the attempts' hours by operation: build,
check, eval, measure, ...). A run without cost.json counts for candidates and attempt hours only, and is named. Facts,
never a target: a run onto an engine of another architecture and a scratch run of a small model are not alike, so the
runs are listed beside the medians.
"""
from statistics import median

from .survey import RunView, run_folders

STARTS = ("scratch", "from-engine", "onto", "port")
QUALIFYING = "completed"   # the lifecycle of a candidate sealed after its gates passed


def start_of(spec):
    """What a run started from, by its request: {kind, engine?, base?}."""
    onto, origin = spec.get("onto_engine"), spec.get("origin_engine")
    if isinstance(onto, dict):
        return {"kind": "port" if onto.get("port") else "onto", "engine": onto.get("engine"),
                "base": (onto.get("base") or {}).get("route")}
    if isinstance(origin, dict):
        return {"kind": "from-engine", "engine": origin.get("engine")}
    return {"kind": "scratch"}


def _hours(seconds):
    return round(seconds / 3600, 3)


def facts(view):
    """One run's start and costs (module docstring)."""
    lifecycles = {c: (view.outcome(c) or {}).get("lifecycle") for c in view.candidates()}
    qualifying = next((c for c, life in lifecycles.items() if life == QUALIFYING), None)
    spent = {}
    for attempt in view.attempts():
        if attempt["reserved_at"] and attempt["ended_at"]:
            seconds = (attempt["ended_at"] - attempt["reserved_at"]).total_seconds()
            spent[attempt["operation"] or "unknown"] = spent.get(attempt["operation"] or "unknown", 0) + seconds
    row = {"run_id": view.run_id, "folder": str(view.folder), "start": start_of(view.spec),
           "candidates": len(lifecycles), "first_qualifying": qualifying,
           "candidates_to_qualifying": (list(lifecycles).index(qualifying) + 1) if qualifying else None,
           "attempt_hours": {op: _hours(s) for op, s in sorted(spent.items(), key=lambda kv: -kv[1])}}
    cost = view.cost()
    if cost is None:
        row["cost"] = None
        return row
    run = cost.get("run") or {}
    hours = run.get("active_hours", run.get("hours"))
    upto = next((c.get("cumulative") or {} for c in cost.get("candidates") or [] if c.get("candidate_id") == qualifying),
                None)
    row["cost"] = {"hours": hours, "tokens": (run.get("tokens") or {}).get("total"), "usd": run.get("usd"),
                   **({"to_qualifying": {"hours": upto.get("active_hours", upto.get("hours")), "tokens": upto.get("tokens"),
                                         "usd": upto.get("usd")}} if upto else {})}
    return row


def _median(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(median(values), 3) if values else None


def compare(paths):
    """The runs under `paths`, grouped by start, with each group's medians, and what could not be read."""
    rows, unreadable = [], []
    for folder in run_folders(paths):
        view = RunView(folder)
        rows.append(facts(view))
        unreadable += [{"run": view.run_id, **item} for item in view.unreadable]
    groups = {}
    for start in STARTS:
        mine = [r for r in rows if r["start"]["kind"] == start]
        if not mine:
            continue
        costed = [r for r in mine if r["cost"]]
        groups[start] = {
            "runs": len(mine), "with_cost": len(costed),
            "median": {"hours": _median(r["cost"]["hours"] for r in costed),
                       "tokens": _median(r["cost"]["tokens"] for r in costed),
                       "usd": _median(r["cost"]["usd"] for r in costed),
                       "hours_to_qualifying": _median((r["cost"].get("to_qualifying") or {}).get("hours") for r in costed),
                       "usd_to_qualifying": _median((r["cost"].get("to_qualifying") or {}).get("usd") for r in costed),
                       "candidates_to_qualifying": _median(r["candidates_to_qualifying"] for r in mine)},
            "attempt_hours": {op: round(sum(r["attempt_hours"].get(op, 0) for r in mine), 3)
                              for op in sorted({op for r in mine for op in r["attempt_hours"]})}}
    verdict = _verdict(groups, rows)
    return {"runs": rows, "starts": groups, "verdict": verdict, "unreadable": unreadable}


def _verdict(groups, rows):
    if not rows:
        return "No runs found under the given paths."
    started = [s for s in ("onto", "port", "from-engine") if s in groups]
    if not started:
        return (f"No run here started from an engine ({len(rows)} from scratch): nothing to compare yet; runs made with "
                "crit run create --onto or --from-engine, accounted with crit run cost, answer it.")
    if "scratch" not in groups:
        return "No run here was built from scratch: nothing to compare the engine starts with."
    base = groups["scratch"]["median"]
    lines = []
    for start in started:
        mine = groups[start]["median"]
        for metric in ("hours_to_qualifying", "usd_to_qualifying", "candidates_to_qualifying", "hours", "usd"):
            if mine[metric] is not None and base[metric] not in (None, 0):
                lines.append(f"{start}: median {metric} {mine[metric]} against {base[metric]} from scratch "
                             f"({mine[metric] / base[metric]:.0%})")
    return "; ".join(lines) or "The starts have no costed runs in common to compare (crit run cost accounts a run)."


def text(report):
    """The report as lines."""
    lines = [report["verdict"], ""]
    for start, group in report["starts"].items():
        m = group["median"]
        lines.append(f"{start}: {group['runs']} runs ({group['with_cost']} with cost.json); median hours {m['hours']}, "
                     f"tokens {m['tokens']}, USD {m['usd']}; to the first qualifying candidate: {m['hours_to_qualifying']} "
                     f"h, {m['usd_to_qualifying']} USD, {m['candidates_to_qualifying']} candidates")
        lines.append("  attempt hours: " + (", ".join(f"{op} {h}" for op, h in group["attempt_hours"].items()) or "none"))
    lines.append("")
    for row in report["runs"]:
        cost = row["cost"]
        lines.append(f"{row['run_id']} [{row['start']['kind']}{' ' + str(row['start'].get('engine')) if row['start'].get('engine') else ''}]"
                     f" {row['candidates']} candidates, first qualifying {row['first_qualifying'] or 'none'}; "
                     + (f"{cost['hours']} h, {cost['tokens']} tokens, {cost['usd']} USD" if cost else "no cost.json")
                     + f"  {row['folder']}")
    if report["unreadable"]:
        lines.append(f"\nCould not read {len(report['unreadable'])} records:")
        lines += [f"  {item['run']}: {item['record']} ({item['why']})" for item in report["unreadable"][:50]]
    return lines
