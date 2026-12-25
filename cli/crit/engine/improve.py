"""Improvements one route can take from another: the step that feeds what an engine learned building one model back
to its other routes (docs/PLUGINS.md#feeding-an-improvement-back).

Routes of one engine share plugins, each route pinning its own versions, so adding a route never changes what another
serves. When a newer route carries a plugin in other bytes, offers() says, per route, which plugins another route
holds otherwise and what that route has measured of them:

- its kept measurements (crit.measurements in the engine's measurements/): the Evals and A/B comparisons of the
  source route as a whole, and the plugin tests of that plugin's version;
- the ablations of the source route's candidate in its run (logs/ablation-*.json): the plugin's own effect in that
  engine, on and off.

An offer with an Eval, A/B or ablation behind it is `measured`; one with nothing but newer bytes (or plugin tests alone)
is `unmeasured`, listed as such and never offered as an improvement. With a probe, `fits` checks the swap without the
GPU: the route's package with the source's version, Core's check against the route's checkpoint and device. An offer
whose upgrade was tried and did not qualify is `declined` until the source has new evidence.

crit engine upgrade --run turns an offer into a candidate of the route's run (upgrade_plan: the plan, with the source's
evidence copied into the run and cited as measured:; upgrade_proposal), and crit engine upgrade --finish moves the route
once that candidate is selected, or records that it did not qualify. An upgrade has an id, which its lines in the
engine's upgrades/ log and its plan in the run carry: its candidates are those built from that plan (candidates), and
where it stands follows from the newest of them (standing).
"""
import json
from pathlib import Path
import shutil
import tempfile

from crit.records import digest, now, read_json

from .routes import CONFIGURATION, plugin_versions, route_folder_name

LOG = "upgrades"
# Ablation KPIs (crit_plugins.ablation.KPIS) by the plan's KPI names; their changes are relative, better positive.
ABLATION_KPIS = {"decode_tps": "decode", "prefill_tps": "prefill", "ttft_ms": "ttft"}
PERFORMANCE = ("eval", "ab", "ablation")   # what makes an offer measured; plugin tests alone do not


def version(files, part):
    """The digest of a plugin's bytes in a route (its plugin_versions entry), the version an offer names."""
    return digest(plugin_versions(files).get(part) or {})


def _measurements(engine):
    from crit.measurements import FOLDER, MeasurementStore
    return MeasurementStore(engine.folder / FOLDER)


def route_workspace(engine, route):
    """The workspace of the run a route came from, as its kept measurements record it, or None."""
    from crit.measurements import route_measurements
    value = engine.route(route)
    found = route_measurements(_measurements(engine), (value.get("origin") or {}).get("package_sha256"), value["files"])
    for entries in found.values():
        for entry in entries:
            if (entry.get("source") or {}).get("workspace"):
                return entry["source"]["workspace"]
    return None


def ablation_reports(folder, candidate_id):
    """The ablation reports crit run ... ablate kept for a candidate of the run in `folder`."""
    return sorted((Path(folder) / "candidates" / candidate_id / "logs").glob("ablation-*.json"))


def ablations(engine, route, plugin_id, workspace=None):
    """The ablation rows of `plugin_id` in the run of `route`'s candidate: [{path, attempt, verdict, in_engine,
    alone}], each in_engine/alone change keyed by the plan's KPI names. The run is looked up in the workspace the
    route's kept measurements record, then in `workspace` (an upgrade's --run names the target route's, where the
    source's run need not be). [] for a route without a run, or a run in neither."""
    origin = engine.route(route).get("origin") or {}
    if origin.get("kind") != "candidate":
        return []
    from crit.run.store import RunStore
    folder = None
    for place in dict.fromkeys(w for w in (route_workspace(engine, route), workspace) if w):
        try:
            folder = Path(RunStore(place).get(origin["run_id"])["folder"])
            break
        except (OSError, ValueError, KeyError):
            continue
    if folder is None:
        return []
    rows = []
    for path in ablation_reports(folder, origin["candidate_id"]):
        report = read_json(path, max_bytes=64 << 20)
        for row in report.get("blame") or []:
            if row.get("plugin") != plugin_id:
                continue
            rows.append({"path": str(path), "attempt": report.get("attempt_id"), "verdict": row.get("verdict"),
                         **{side: {ABLATION_KPIS[k]: v for k, v in (row.get(side) or {}).items()
                                   if k in ABLATION_KPIS and v is not None} for side in ("in_engine", "alone")}})
    return rows


def evidence(engine, source, part, workspace=None):
    """What `source` has measured of its version of `part` (module docstring): [{kind, ...}], newest last."""
    from crit.measurements import plugin_closures, route_measurements
    value = engine.route(source)
    found = route_measurements(_measurements(engine), (value.get("origin") or {}).get("package_sha256"), value["files"])
    closure = plugin_closures(value["files"]).get(part)
    rows = []
    for kind in ("eval", "ab"):
        for entry in found.get(kind, []):
            rows.append({"kind": kind, "of": "the route as a whole", "key_sha256": entry["key_sha256"],
                         "result": entry.get("result"), "summary": entry.get("summary"),
                         "measured_at": entry["recorded_at"]})
    for entry in found.get("plugin-test", []):
        subject = entry["key"]["subject"]
        if subject.get("plugin") == part and subject.get("closure") == closure:
            rows.append({"kind": "plugin-test", "of": part, "key_sha256": entry["key_sha256"],
                         "summary": entry.get("summary"), "measured_at": entry["recorded_at"]})
    if part.startswith("plugins/") and part.count("/") == 1:
        rows += [{"kind": "ablation", "of": part, **row}
                 for row in ablations(engine, source, part.split("/", 1)[1], workspace)]
    return rows


def evidence_digest(rows):
    """What an offer's evidence is, as one digest: a declined offer comes back only when this changes."""
    return digest(sorted(row.get("key_sha256") or f"{row.get('path')}#{row.get('attempt')}" for row in rows))


def history(engine, route):
    """The lines of the engine's upgrades/ log for `route`, oldest first."""
    path = engine.folder / LOG / f"{route_folder_name(route)}.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def log(engine, route, entry):
    """Append a line to `route`'s upgrades/ log; returns it."""
    entry = {"schema_version": 1, "route": route, "recorded_at": now(), **entry}
    path = engine.folder / LOG / f"{route_folder_name(route)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def upgrades(engine, route):
    """The upgrades of `route`, oldest first, as the engine's log tells them: the line that started each, with
    `finished`, the line that closed it, or None."""
    def closes(row, upgrade):
        if "upgrade_id" in row or "upgrade_id" in upgrade:
            return row.get("upgrade_id") == upgrade.get("upgrade_id")
        # Lines of an earlier crit name no upgrade: its run and candidate, None where it had none yet, tell it.
        return row["run_id"] == upgrade["run_id"] and upgrade["candidate_id"] in (None, row["candidate_id"])
    found = []
    for row in history(engine, route):
        if row["record"] == "upgrade_started":
            found.append({**row, "finished": None})
        else:
            closed = next((upgrade for upgrade in reversed(found) if closes(row, upgrade)), {})
            closed["finished"] = row
    return found


def candidates(at, upgrade):
    """The candidates made for an upgrade in its run (`at`, crit.run.state.RunState), oldest first: those built from
    the plan that names it, which a draft's fix shares. The plan of an upgrade that an earlier crit started is the one
    its line names, or, recorded by hand after crit run had refused the upgrade's own, any that names the route."""
    def names_it(plan):
        if "upgrade_id" in upgrade:
            return plan.get("upgrade_id") == upgrade["upgrade_id"]
        if upgrade["plan_id"]:
            return plan["plan_id"] == upgrade["plan_id"]
        return plan.get("upgrade") == upgrade["route"] and "upgrade_id" not in plan
    return sorted(cid for plan in at.plans if names_it(plan) for cid in plan["candidate_ids"])


def standing(at, upgrade):
    """(state, candidate): where an upgrade stands in its run, by the newest candidate made for it. `planned`: none
    yet; `open`: not sealed; `eligible`: qualified, not selected; `selected`; `draft`: sealed before it stood on the
    candidate ladder, and its plan still takes the fix; `not_qualified`."""
    candidate = (candidates(at, upgrade) or [None])[-1]
    if candidate is None:
        return "planned", None
    row = at.candidate(candidate)
    if row["state"] != "sealed":
        return "open", candidate
    found = next((c for c in at.candidates if c["candidate_id"] == candidate), None)
    if found is None:
        raise ValueError(f"{upgrade['run_id']}'s {candidate} does not verify: {at.errors}")
    if found["eligible"]:
        return "selected" if at.standing["selected_candidate_id"] == candidate else "eligible", candidate
    if not row["on_ladder"] and row["plan_id"] in {plan["plan_id"] for plan in at.ready}:
        return "draft", candidate
    return "not_qualified", candidate


def declined(engine, route):
    """{(part, version): evidence digest} of the upgrades of `route` that were tried and did not qualify."""
    return {(plugin["plugin"], plugin["version"]): plugin["evidence_sha256"] for upgrade in upgrades(engine, route)
            if (upgrade["finished"] or {}).get("outcome") == "not_qualified" for plugin in upgrade["plugins"]}


def fits(engine, route, source, parts, probe):
    """Whether `route`'s package with `source`'s versions of `parts` is an engine Core loads for the route's checkpoint
    on the device `probe` describes, checked without the GPU: {"fits": bool, "detail"}."""
    from crit_core.engine import check_package
    from crit_plugins import PluginError
    # The trial package is written beside the engine's records (its upgrades/ folder), never in the system's temp.
    (engine.folder / LOG).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=engine.folder / LOG, prefix=".fit-") as directory:
        package = Path(directory) / "package"
        engine.upgrade(route, package, parts, source=source)
        serving = engine.serving(route)
        try:
            check_package(package, serving["model_path"], read_json(package / CONFIGURATION), probe=probe)
        except (PluginError, ValueError) as exc:
            return {"fits": False, "detail": str(exc)}
    return {"fits": True, "detail": "Core's check passed for the route's checkpoint" + (" and device" if probe else "")}


def offers(engine, route=None, probe=None, check_fit=False, workspace=None):
    """Per route (or `route` alone), the plugins other routes hold in other bytes, each with the source's evidence and
    its state: measured, unmeasured or declined (module docstring), and with `check_fit` whether the swap fits."""
    routes = engine.routes()
    versions = {key: plugin_versions(value["files"]) for key, value in routes.items()}
    out = {}
    for key in ([route] if route else engine.route_keys()):
        refused = declined(engine, key)
        rows = []
        for part, mine in sorted(versions[key].items()):
            for source in engine.route_keys():
                theirs = versions[source].get(part)
                if source == key or theirs is None or theirs == mine:
                    continue
                found = evidence(engine, source, part, workspace)
                measured = any(row["kind"] in PERFORMANCE for row in found)
                ours = digest(theirs)
                state = ("declined" if refused.get((part, ours)) == evidence_digest(found)
                         else "measured" if measured else "unmeasured")
                row = {"plugin": part, "from": source, "version": ours, "state": state, "evidence": found,
                       "evidence_sha256": evidence_digest(found),
                       "newer": routes[source]["added_at"] > routes[key]["added_at"]}
                if check_fit and state != "declined":
                    row["fit"] = fits(engine, key, source, [part], probe)
                rows.append(row)
        out[key] = rows
    return out


def copy_evidence(rows, folder):
    """Copy the evidence files of `rows` (ablation reports, kept results) into `folder` (inside the route's run), so
    a plan can cite them as measured:PATH; returns {original path: copy}."""
    copies = {}
    for row in rows:
        path = row.get("path") or ((row.get("result") or {}).get("path"))
        if not path or path in copies or not Path(path).is_file():
            continue
        target = Path(folder) / f"{len(copies) + 1:02d}-{Path(path).name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        copies[path] = target
    return copies


def upgrade_plan(root, run, parent, route, upgrade_id, replaced, offers_by_part, copies, library):
    """The plan of a route upgrade candidate in the route's run (docs/RUN_RECORDS.md#plan): its parent is the route's
    candidate, each swapped plugin a lever whose change cites the source's ablation of it as measured: (its effect in
    the source's engine) and is otherwise an estimate of no change, and the forecast the parent's newest Eval moved by
    the measured changes. Returns (plan, unknown): `unknown` names what crit could not fill, which plan --check then
    says it needs."""
    from crit.run import plans
    found = plans.completed_evals(root, parent) if parent else []   # no parent: the route a package made
    facts = plans.extract((read_json(found[-1], max_bytes=plans.EVAL_JSON_BYTES).get("status") or {})) if found else None
    scores = {kpi: row["score"] for kpi, row in (facts or {}).get("kpis", {}).items() if row.get("score")}
    levers, moved, unknown = [], {}, []
    for row in replaced:
        part, source = row["plugin"], row["from"]
        offer = offers_by_part.get(part) or {}
        ablated = [e for e in offer.get("evidence", []) if e["kind"] == "ablation" and e.get("in_engine")]
        changes = {}
        if ablated:
            last = ablated[-1]
            cited = Path(copies[last["path"]]).relative_to(root).as_posix()
            for kpi, change in last["in_engine"].items():
                changes[kpi] = {"change": round(change, 4), "source": f"measured:{cited}"}
                moved[kpi] = (1 + moved.get(kpi, 0.0)) * (1 + change) - 1
        else:
            unknown.append(f"{part}: no ablation of it in {source}'s run, so no measured change (an estimate of none)")
            changes = {"decode": {"change": 0.0, "source": "estimate"}}
        plugin_id = part.split("/", 1)[1] if part.count("/") == 1 else part
        provider = (f"inference:{plugin_id}" if plugin_id in library else
                    "own: the engine's own plugin, as the source route carries it")
        lever = {"id": f"upgrade-{plugin_id.replace('/', '-')}", "technique": f"{part} as route {source} carries it",
                 "description": f"Swap {part} for its version in route {source} (crit engine upgrade)",
                 "changes": changes, "group": None, "confidence": "medium" if ablated else "low", "provider": provider}
        if provider.startswith("own"):
            measured = [e for e in offer.get("evidence", []) if e["kind"] in PERFORMANCE]
            evidence_path = next((Path(copies[e["path"]]).relative_to(root).as_posix() for e in measured
                                  if e.get("path") in copies), None)
            lever["yardstick"] = {"evidence": evidence_path or "none",
                                  "detail": f"route {source} measured this version in its own engine"}
            if evidence_path is None:
                unknown.append(f"{part}: the engine's own plugin with no measurement of it to cite as its yardstick")
        levers.append(lever)
    forecast = None
    if scores:
        forecast = {}
        for kpi, score in scores.items():
            change = moved.get(kpi, 0.0)
            value = score / (1 + change) if kpi in ("ttft", "context_ttft") else score * (1 + change)
            forecast[kpi] = {"low": round(min(score, value), 3), "expected": round(value, 3),
                             "high": round(max(score, value), 3)}
    else:
        unknown.append(f"{parent} has no completed Eval to forecast from" if parent else
                       f"route {route} came from a package, so its run has no Eval of it to forecast from")
    sources = sorted({row["from"] for row in replaced})
    plan = {"parent_candidate_id": parent, "decision": "build", "upgrade": route, "upgrade_id": upgrade_id,
            "needed": {name: {"needed": True, "evidence": f"route upgrade: {', '.join(sources)} measured "
                                                          "these plugins in its own engine"}
                       for name in ("decode", "prefill")},
            "gaps": [], "rejected": [], "levers": levers,
            "strategy": {"current": {"name": f"route {route} as it is",
                                     "ceiling": "the route's certified Eval (the parent's)",
                                     "evidence": found[-1].relative_to(root).as_posix() if found else "none"},
                         "alternative": {"name": f"route {route} with plugins from {', '.join(sources)}",
                                         "ceiling": "the source routes' measurements of these plugins",
                                         "evidence": ", ".join(Path(c).relative_to(root).as_posix()
                                                               for c in copies.values()) or "none"},
                         "choice": "alternative",
                         "reason": "the route takes what the engine learned building another route; its own Eval "
                                   "decides whether it qualifies"},
            "forecast": forecast,
            "gates": "The swapped plugins' tests, crit run serve --check and the certified Eval at the run's quality "
                     "budget and required context decide; the route keeps serving its pins until it qualifies"}
    if plans.quality_mode(run["spec"]["correctness"]) == "speed":
        parent_plan = [s for s in plans.summaries(root, run) if s["candidate_id"] == parent]
        activations = (plans.load(root, run, parent_plan[0]["plan_id"]).get("prompt_activations")
                       if parent_plan else None)
        plan["prompt_activations"] = activations or "stored"
    return plan, unknown


def upgrade_proposal(root, parent, route, replaced, plan, configuration):
    """The proposal of a route upgrade's candidate (docs/RUN_RECORDS.md#inputs-proposal-and-package), built from `plan`
    once that is recorded (its plan_id): the swap builds every lever, and the weights are treated as the route's own
    candidate, the run's `parent`, treats them."""
    weights = read_json(root / "candidates" / parent / "candidate.json").get("weights") if parent else None
    return {"label": f"{route} route upgrade: " + ", ".join(f"{row['plugin']} from {row['from']}" for row in replaced),
            "rationale": "The route takes plugin versions that another route of the engine carries (crit engine "
                         "upgrade): " + "; ".join(f"{row['plugin']} from route {row['from']} ({row['state']})"
                                                  for row in replaced),
            "strategy": "route upgrade", "configuration": configuration,
            "store_decisions": {row["plugin"].split("/", 1)[-1]:
                                {"status": "inherited", "reason": f"as route {row['from']} carries it ({row['state']})"}
                                for row in replaced},
            "lever_fates": {lever["id"]: {"fate": "built"} for lever in plan["levers"]},
            **({"weights": weights} if weights else {}), "parent_candidate_id": parent}
