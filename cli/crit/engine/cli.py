"""crit engine: one engine that grows per model. An engine is a pool of plugin files and a table of routes, a route
per model and, where a model has several (fast, exact, long), per named route MODEL:NAME, each pinning the exact bytes
its run sealed and measured (crit.engine.routes, docs/PLUGINS.md "An engine of routes").

  crit engine add ENGINE --run RUN [--candidate ID]    a sealed candidate becomes a route (the run's model)
  crit engine add ENGINE --package DIR --model PATH    a plugin package becomes a route for the checkpoint
                     [--route NAME]                    ... as the model's named route MODEL:NAME
  crit engine remove ENGINE ROUTE                      drop a route and the files no other route pins
  crit engine show ENGINE                              the engine, its routes and its pool
  crit engine export ENGINE ROUTE OUT                  a route as a standalone plugin package
  crit engine status ENGINE [--library]                which routes lag the pool's newest version of a plugin
  crit engine upgrade ENGINE ROUTE OUT [--plugin P]    a route's package with its lagging plugins brought up to date,
                     [--run WORKSPACE]                 ... into the route's own run; what it invalidates and keeps
  crit engine port ENGINE ROUTE OUT [--device PROBE]   a route's portable part, to port it to a sibling GPU
  crit engine migrate ENGINE [--device PROBE]          an engine an older crit installed, as a one-route engine
  crit engine list                                     the engines in the store

ENGINE is a folder, or OWNER/NAME in the engine store (--store, default PROJECT/engines), where crit serve --engine
OWNER/NAME serves it. Adding a model never changes the bytes another route pins; a model that has a route is replaced
only with --replace, a deliberate route upgrade: crit engine upgrade writes the route's package with the newer plugin
versions, which becomes a new candidate in the route's run (its parent the certified one); after its plugin tests,
crit serve --check, crit eval ab against the route and, when the card's numbers should change, a certified Eval,
crit engine add ENGINE --run RUN --candidate ID --replace moves the route. Until then it keeps serving its pins.
"""
import argparse
import json
from pathlib import Path
import sys

from crit.cli import default_project
from .store import ENGINE as ENGINE_NAME, EngineStore
from crit.records import read_json
from crit.settings import device_probe, probe_file

from .routes import CONFIGURATION, ENGINE_FILE, Engine, gpu_of, model_id, route_folder_name
from . import sources


def add(args, store):
    folder = store.locate(args.engine)
    if args.run:
        source = sources.from_candidate(args.workspace, args.run, args.candidate)
    else:
        from crit.settings import load as load_settings, ram_headroom_bytes, vram_headroom_bytes
        settings = load_settings(args.project)
        if args.context is None:
            raise ValueError("A package's route serves at the context it was measured at: give it with --context")
        probe = device_probe(args.project, args.device)
        source = sources.from_package(args.package, args.model, args.context, probe,
                                      {"vram_headroom_bytes": vram_headroom_bytes(settings),
                                       "ram_headroom_bytes": ram_headroom_bytes(settings)})
        from crit_core.engine import check_package
        from crit_plugins import PluginError
        try:
            check_package(source["package"], source["model_path"], probe=probe)
        except PluginError as exc:
            raise ValueError(f"{source['package']} is no engine Core can load for {source['model_path']}: {exc}") from None
    model = model_id(args.as_model) if args.as_model else source["checkpoint"]["model"]
    gpu = gpu_of(source["probe"])
    if not (folder / ENGINE_FILE).is_file():
        if (folder / CONFIGURATION).is_file():
            raise ValueError(f"{folder} is a plugin package, not an engine: name a new folder, and --package {folder} "
                             "adds the package to it as a route")
        name = args.name or (args.engine if ENGINE_NAME.fullmatch(args.engine) and not Path(args.engine).is_dir()
                             else folder.name)
        engine = Engine.create(folder, name, gpu)
    else:
        engine = Engine(folder)
        if not args.as_model:
            # A checkpoint the engine routes already keeps its route's model id, which its folder's name seldom is,
            # so a route upgrade (--replace) finds the route, and the growth rule refuses a second one without it.
            from crit.run.onto import model_routes
            held = model_routes(engine, source["model_path"])
            model = held[0]["model"] if held else model
    with sources.with_compiled(source, engine.folder) as package:
        route = engine.add(package, model, name=args.route, checkpoint=source["checkpoint"], limits=source["limits"],
                           origin=source["origin"], gpu=gpu, label=args.label or source["label"], replace=args.replace,
                           default=args.default)
    kept = keep_run_measurements(engine, route, args.workspace) if args.run else {}
    return {"measurements": kept, "engine": engine.name, "folder": str(engine.folder), "route": route["route"], "model": model,
            "digest": route["digest"], "replaces": route.get("replaces"), "routes": engine.route_keys(), "default": engine.record["default"]}


def keep_run_measurements(engine, route, workspace):
    """The run's measurements that hold for a route it gave (its package's Eval, serve --check and A/B, the plugin
    tests of the plugins it pins: crit.measurements) kept in the engine's measurements/, so crit engine status and
    upgrade can say which still hold. Returns {kind: count}."""
    from crit.measurements import FOLDER, MeasurementStore, counts, route_measurements
    found = route_measurements(MeasurementStore(Path(workspace) / FOLDER), route["origin"].get("package_sha256"),
                               route["files"])
    target = MeasurementStore(engine.folder / FOLDER)
    for entries in found.values():
        for entry in entries:
            target.keep(entry, workspace=str(Path(workspace).absolute()))
    return counts(found)


def measured(engine, model):
    """{kind: count} of the engine's kept measurements that hold for `model`'s route as it is."""
    from crit.measurements import FOLDER, MeasurementStore, counts, route_measurements
    route = engine.route(model)
    return counts(route_measurements(MeasurementStore(engine.folder / FOLDER),
                                     (route.get("origin") or {}).get("package_sha256"), route["files"]))


def status(engine, library=False, probe=None, check_fit=False, workspace=None):
    """crit engine status: Engine.status with the measurements kept for each route (crit.measurements), the
    improvements each route could take from another (crit.engine.improve.offers: each plugin another route holds in
    other bytes, that route's evidence for it and its state, with `check_fit` whether the swap passes Core's check on
    `probe`), and with `library` how each route's plugins stand to crit's library (crit plugins status of the
    route's plugins folder)."""
    from .improve import offers
    report = engine.status()
    found = offers(engine, probe=probe, check_fit=check_fit, workspace=workspace)
    for row in report["routes"]:
        row["measurements"] = measured(engine, row["route"])
        row["offers"] = found[row["route"]]
        row["improvements"] = sorted({f"{o['plugin']} from {o['from']}" for o in found[row["route"]]
                                      if o["state"] == "measured" and (o.get("fit") or {}).get("fits", True)})
    if library:
        from crit.plugins import status as library_status
        for row in report["routes"]:
            row["library"] = library_status(engine.materialise(row["route"]) / "plugins")
    return report


def _route_run(engine, model, workspace):
    """The route's run in `workspace`: (run_id, candidate_id, run folder, RunStore). A route a package made (a pull)
    has no run of its own: its run is then the newest one in `workspace` created with crit run create --onto ENGINE
    that starts from this route as it is (onto_engine's base: this route at its digest), with no parent candidate
    (its first candidate starts from the route); a route with neither is refused."""
    from crit.run.store import RunStore
    route = engine.route(model)
    origin = route.get("origin") or {}
    store = RunStore(workspace)
    if origin.get("kind") == "candidate":
        return origin["run_id"], origin["candidate_id"], Path(store.get(origin["run_id"])["folder"]), store
    for row in store.list()["runs"]:   # newest first
        view = store.get(row["run_id"])
        onto = view["run"]["spec"].get("onto_engine") or {}
        base = onto.get("base") or {}
        if (Path(onto.get("folder") or "").resolve() == Path(engine.folder).resolve() and base.get("route") == model
                and base.get("digest") == route["digest"]):
            return row["run_id"], None, Path(view["folder"]), store
    raise ValueError(f"{model}'s route has no run (it was {origin.get('kind') or 'added'} from a package) and "
                     f"{workspace} holds no run created with crit run create --onto ENGINE that starts from it: "
                     "create one, then --run makes the upgrade candidate in it")


def upgrade(engine, model, out, plugins, workspace=None, source=None, approved_by=None):
    """crit engine upgrade: Engine.upgrade (the pool's newest versions, or `source`'s), what it invalidates of the
    route's kept measurements and what it keeps (crit.measurements.invalidated), and the steps that move the route
    (docs/PLUGINS.md#feeding-an-improvement-back). With `workspace` it is a candidate of the route's own run: the
    package in work/upgrades/, the source's evidence copied beside it, the plan (crit.engine.improve.upgrade_plan)
    recorded through crit run's own checks and the candidate made from it; a plan crit cannot complete is left as a
    draft beside the package with what it needs. A run whose budget is used gets one more candidate only through a
    resume the user approved (`approved_by`)."""
    from crit.engine.routes import package_files
    from crit.measurements import invalidated
    from . import improve
    route = engine.route(model)
    origin = route.get("origin") or {}
    run = origin.get("run_id") if origin.get("kind") == "candidate" else None
    if workspace is not None:
        run, parent, folder, store = _route_run(engine, model, workspace)
        out = folder / "work" / "upgrades" / f"{route_folder_name(model)}-{route['digest'][:12]}"
        # An earlier upgrade of the same route left in the work tree (a plan refused, a budget used) is written again:
        # a candidate made from it keeps its own copy of the source.
        from .routes import remove_tree
        for left in (out, out.parent / f"{out.name}.evidence"):
            if left.exists():
                remove_tree(left)
    result = engine.upgrade(model, out, plugins, source=source)
    changes = invalidated(route["files"], package_files(result["package"]), route["digest"], result["digest"])
    result["measurements"] = {"held": measured(engine, model), **changes, "reuse": reuse_note(changes)}
    offered = {o["plugin"]: o for o in improve.offers(engine, model, workspace=workspace)[model]
               if o["from"] in {r["from"] for r in result["replaced"]}}
    for row in result["replaced"]:
        offer = offered.get(row["plugin"]) or {}
        row.update(version=offer.get("version") or improve.version(engine.route(row["from"])["files"], row["plugin"]),
                   state=offer.get("state", "unmeasured"), evidence_sha256=offer.get("evidence_sha256"))
    if workspace is None:
        result["next"] = [
            (f"make the package a new candidate in {run}, whose parent is {origin.get('candidate_id')}: crit engine "
             "upgrade --run WORKSPACE writes it into the run with its plan") if run else
            "make the package a candidate in a run of the model (crit run create --onto ENGINE starts it from this "
            "route), as the route has no run",
            "its plugin tests and crit serve --check --data, then a certified Eval",
            "crit engine upgrade ENGINE ROUTE --finish --run WORKSPACE: the route moves once the candidate is selected"]
        return result
    package = Path(result["package"])
    copies = improve.copy_evidence([e for o in offered.values() for e in o["evidence"]], package.parent /
                                   f"{package.name}.evidence")
    from crit.plugins import library
    view = store.get(run)
    plan, unknown = improve.upgrade_plan(folder, view["run"], parent, model, result["replaced"], offered, copies,
                                         set(library().manifests))
    plan_path = improve.write_plan(package, plan)
    result["run"] = {"run_id": run, "workspace": str(Path(workspace).absolute()), "parent": parent,
                     "plan": str(plan_path), "evidence": [str(c) for c in copies.values()]}
    started = {"record": "upgrade_started", "run_id": run, "package_digest": result["digest"],
               "from_digest": route["digest"], "plugins": _logged(result["replaced"]),
               **({"approved_by": approved_by} if approved_by else {})}
    closed = room(store, run)
    if closed and not approved_by:
        result["run"].update(refused=closed, unknown=unknown)
        result["next"] = [f"{closed}: an upgrade candidate takes a budgeted candidate, so with the user's approval run "
                          f"crit engine upgrade ENGINE {model} --run {workspace} --approved-by NAME (it opens a segment "
                          "of one candidate, crit run resume --candidates 1, and records the plan and candidate)"]
        return result
    if closed:
        store.resume(run, None, 64, True, 1)
        result["run"]["resumed"] = {"candidates": 1, "approved_by": approved_by, "why": closed}
    try:
        recorded = store.plan(run, plan)
    except ValueError as exc:
        result["run"].update(plan_refused=str(exc), unknown=unknown)
        result["next"] = [
            f"complete {plan_path} where crit run's plan check refused it ({exc}), then crit run --id {run} plan "
            f"--record {plan_path}",
            f"crit run --id {run} candidate --source {package} --record PROPOSAL (its plan_id, parent {parent})",
            "crit run next names the steps from there: build, serve --check, Eval"]
        improve.log(engine, model, {**started, "plan_id": None, "candidate_id": None})
        return result
    proposal = {"label": f"{model} route upgrade: " + ", ".join(f"{r['plugin']} from {r['from']}"
                                                                 for r in result["replaced"]),
                "rationale": "The route takes plugin versions another route of the engine carries and measured "
                             "(crit engine upgrade): " + "; ".join(f"{r['plugin']} from route {r['from']} ({r['state']})"
                                                                   for r in result["replaced"]),
                "strategy": "route upgrade", "configuration": read_json(package / CONFIGURATION),
                "store_decisions": False, "plan_id": recorded["plan_id"], "parent_candidate_id": parent}
    candidate = store.candidate(run, package, proposal)["candidate_id"]
    result["run"].update(plan_id=recorded["plan_id"], candidate_id=candidate)
    improve.log(engine, model, {**started, "plan_id": recorded["plan_id"], "candidate_id": candidate})
    result["next"] = [f"crit run --id {run} next: the candidate's build, serve --check and Eval "
                      f"(crit run eval --reuse takes what still holds; {result['measurements']['reuse']})",
                      f"crit engine upgrade ENGINE {model} --finish --run {workspace}: once the candidate is selected "
                      "the route moves onto it; if it does not qualify the route stays and the result is recorded"]
    return result


def room(store, run_id):
    """Why the run cannot take another candidate now (its segment closed, or its candidate budget used), or None."""
    from crit.records import timestamp, utc_now
    from crit.run.records import load_run, segment
    root = Path(store.directory(run_id))
    state = read_json(root / "state.json")
    run = load_run(root)
    bounds = segment(root, run, state["current_segment_id"])
    if state["stopping_reason"] or utc_now() >= timestamp(bounds["deadline_at"], "deadline"):
        return f"{run_id} is stopped ({state['stopping_reason'] or 'its segment expired'})"
    budget = bounds["limits"].get("candidate_budget")
    if budget is not None and store._segment_candidates(root, bounds) >= budget:
        return f"{run_id}'s segment has used its {budget} budgeted candidates"
    return None


def _logged(replaced):
    return [{k: row.get(k) for k in ("plugin", "from", "version", "state", "evidence_sha256")} for row in replaced]


def reuse_note(changes):
    """What a route upgrade's measurements reuse and re-run, and why."""
    kept = ", ".join(changes["plugin_tests_kept"]) or "none"
    return (f"the plugin tests of the unchanged plugins hold (kept: {kept}); the swapped plugins' tests, serve --check "
            "and every Eval part are measured again, as each part measures the loaded engine, which the swap changes")


def finish(engine, model, workspace, candidate=None):
    """crit engine upgrade --finish: the route's upgrade candidate (the newest started in the engine's upgrades/ log,
    or `candidate`) moved into the route once selected in its run (engine add --replace's path: the digest it replaced
    and the source routes recorded), or, sealed without qualifying, recorded as not qualified so status does not offer
    the same versions again without new evidence. A candidate still open says what is next."""
    from . import improve
    started = [row for row in improve.history(engine, model) if row.get("record") == "upgrade_started"
               and row.get("run_id") and (candidate is None or row.get("candidate_id") in (candidate, None))]
    from crit.run.store import RunStore
    store = RunStore(workspace)
    for start in reversed(started):
        view = store.get(start["run_id"])
        # A plan crit run refused at the upgrade was recorded later, by hand: its candidate is the run's newest whose
        # plan records this upgrade.
        found = start.get("candidate_id") or _upgrade_candidate(view, model, candidate)
        if found:
            start = {**start, "candidate_id": found}
            break
    else:
        raise ValueError(f"{model} has no upgrade candidate recorded: crit engine upgrade ... --run makes one, and a "
                         "plan it left beside the package becomes one once recorded (its plan names upgrade "
                         f"{model}) and built")
    row = next((c for c in view["candidates"] if c["candidate_id"] == start["candidate_id"]), None)
    if row is None:
        raise ValueError(f"{start['run_id']} has no {start['candidate_id']} (it has "
                         f"{[c['candidate_id'] for c in view['candidates']]}; errors {view.get('errors')})")
    selected = view["state"]["selected_candidate_id"] == start["candidate_id"]
    entry = {"record": "upgrade_finished", "run_id": start["run_id"], "candidate_id": start["candidate_id"],
             "from_digest": start["from_digest"], "plugins": start["plugins"]}
    if row["sealed"] and row.get("eligible") and selected:
        source = sources.from_candidate(workspace, start["run_id"], start["candidate_id"])
        source["origin"]["improved_from"] = [{"plugin": p["plugin"], "route": p["from"], "version": p["version"]}
                                             for p in start["plugins"]]
        gpu = gpu_of(source["probe"]) if source["probe"] else None
        with sources.with_compiled(source, engine.folder) as package:
            added = engine.add(package, engine.route(model)["model"], name=_route_name(model),
                               checkpoint=source["checkpoint"], limits=source["limits"], origin=source["origin"],
                               gpu=gpu, label=source["label"], replace=True)
        keep_run_measurements(engine, added, workspace)
        improve.log(engine, model, {**entry, "outcome": "replaced", "digest": added["digest"],
                                    "replaced_digest": added.get("replaces")})
        return {"route": model, "outcome": "replaced", "digest": added["digest"], "replaced": added.get("replaces"),
                "improved_from": source["origin"]["improved_from"]}
    if row["sealed"] and not row.get("eligible"):
        improve.log(engine, model, {**entry, "outcome": "not_qualified",
                                    "lifecycle": (row.get("outcome") or {}).get("lifecycle")})
        return {"route": model, "outcome": "not_qualified", "candidate_id": start["candidate_id"],
                "detail": "the route stays as it was; status offers these versions again only with new evidence"}
    return {"route": model, "outcome": "open", "candidate_id": start["candidate_id"],
            "next": (f"crit run --id {start['run_id']} select --candidate {start['candidate_id']}" if row["sealed"] else
                     f"crit run --id {start['run_id']} next: the candidate is not sealed yet")}


def _upgrade_candidate(view, model, candidate=None):
    """The newest candidate of the run in `view` (or `candidate`, when it is one) whose plan records upgrade `model`."""
    folder = Path(view["folder"])
    for row in sorted(view["candidates"], key=lambda c: c["candidate_id"], reverse=True):
        if candidate is not None and row["candidate_id"] != candidate:
            continue
        plan_id = (read_json(folder / "candidates" / row["candidate_id"] / "candidate.json") or {}).get("plan_id")
        plan = folder / "plans" / plan_id / "plan.json" if plan_id else None
        if plan is not None and plan.is_file() and read_json(plan).get("upgrade") == model:
            return row["candidate_id"]
    return None


def _route_name(key):
    """A route key's name part (MODEL:NAME), or None for the model's unnamed route."""
    from .routes import split_key
    return split_key(key)[1]


def port(engine, model, out, probe, reference):
    """crit engine port: Engine.port to the GPU of `probe`, with the steps of the port run."""
    gpu = gpu_of(probe)
    result = engine.port(model, out, gpu)
    result["next"] = [
        f"on the {gpu.get('device') or 'target'} machine: crit run create --onto {reference} for the route's checkpoint "
        "(the run sees the other GPU and starts from this portable part), or start a candidate from the package",
        "crit kernels sweep --out into the package's kernel tuning folder, and name it as configuration kernel_tuning",
        "crit plugins decisions PACKAGE --model MODEL records this GPU's decisions",
        "crit serve --check --data, then a certified Eval on this GPU",
        f"crit engine add {reference} --run RUN keeps it as {result['becomes']}, beside the original"]
    return result


def parser():
    """The arguments of crit engine."""
    parser = argparse.ArgumentParser(prog="crit engine", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, help="Engine store OWNER/NAME names an engine in (default: PROJECT/engines)")
    parser.add_argument("--project", type=Path, default=default_project(),
                        help="crit checkout whose settings.toml gives the device and headroom and whose engines/ is the "
                             "default store (default: this checkout, or the current folder for an installed crit)")
    subs = parser.add_subparsers(dest="action", required=True)
    sub = subs.add_parser("add", help="Add a route: a run's sealed candidate, or a plugin package for a checkpoint")
    sub.add_argument("engine", metavar="ENGINE", help="The engine's folder, or OWNER/NAME in the store; made when new")
    source = sub.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", metavar="RUN", help="A run whose sealed candidate becomes the route (with --workspace)")
    source.add_argument("--package", type=Path, metavar="DIR", help="A plugin package that becomes the route (with --model)")
    sub.add_argument("--workspace", type=Path, help="The run's workspace (with --run)")
    sub.add_argument("--candidate", metavar="ID", help="The sealed candidate (default: the run's selected one)")
    sub.add_argument("--model", type=Path, metavar="PATH", help="The checkpoint the package serves (with --package)")
    sub.add_argument("--context", type=int, metavar="TOKENS", help="The context the package serves at (with --package)")
    sub.add_argument("--device", type=Path, help="A crit eval probe result of the GPU the package was measured on "
                                                  "(with --package; default: settings.toml's device)")
    sub.add_argument("--route", metavar="NAME",
                     help="Name the route, for a model with several (fast, exact, long): its key is MODEL:NAME "
                          "(default: the model's unnamed route, keyed MODEL)")
    sub.add_argument("--as", dest="as_model", metavar="MODEL",
                     help="The route's model id, as crit-hub names a checkpoint (default: the checkpoint folder's name)")
    sub.add_argument("--name", help="The engine's name when it is made (default: OWNER/NAME or the folder's name)")
    sub.add_argument("--label", help="The route's label (default: the candidate's)")
    sub.add_argument("--replace", action="store_true",
                     help="Replace the model's route: a route upgrade, after its candidate's checks and Eval")
    sub.add_argument("--default", action="store_true", help="Make this route the engine's default")
    sub = subs.add_parser("remove", help="Drop a model's route and delete the files no other route pins")
    sub.add_argument("engine", metavar="ENGINE")
    sub.add_argument("model", metavar="ROUTE", help="MODEL, or MODEL:NAME for a named route")
    sub = subs.add_parser("show", help="The engine, its routes and its pool")
    sub.add_argument("engine", metavar="ENGINE")
    sub = subs.add_parser("export", help="A route as a standalone plugin package")
    sub.add_argument("engine", metavar="ENGINE")
    sub.add_argument("model", metavar="ROUTE", help="MODEL, or MODEL:NAME for a named route")
    sub.add_argument("out", type=Path, metavar="OUT", help="A new or empty folder")
    sub = subs.add_parser("status", help="Which routes lag the pool's newest version of each plugin, and what an "
                                         "upgrade would touch")
    sub.add_argument("engine", metavar="ENGINE")
    sub.add_argument("--library", action="store_true",
                     help="Also how each route's plugins stand to crit's library (crit plugins status)")
    sub.add_argument("--fit", action="store_true", help="Check each offered swap without the GPU: the route's package "
                     "with the other version, Core's check against the route's checkpoint and the device")
    sub.add_argument("--device", type=Path, help="A crit eval probe result for --fit (default: settings.toml's device)")
    sub.add_argument("--workspace", type=Path, help="A workspace holding the routes' runs, for their ablations "
                     "(default: the workspace each route's kept measurements name)")
    sub = subs.add_parser("upgrade", help="A route's package with its plugins that lag brought to the pool's newest "
                                          "versions, to become a new candidate in the route's run; the route is unchanged")
    sub.add_argument("engine", metavar="ENGINE")
    sub.add_argument("model", metavar="ROUTE", help="MODEL, or MODEL:NAME for a named route")
    sub.add_argument("out", type=Path, metavar="OUT", nargs="?", help="A new or empty folder (or --run)")
    sub.add_argument("--run", type=Path, metavar="WORKSPACE",
                     help="Write the package into the route's own run in this workspace (work/upgrades/), with the "
                          "proposal of its candidate, whose parent is the route's candidate")
    sub.add_argument("--plugin", action="append", metavar="PLUGIN",
                     help="Only this plugin, as status names it (plugins/<id>); repeatable (default: every one that lags)")
    sub.add_argument("--from", dest="source", metavar="ROUTE", help="Take the plugins' versions from this route (its "
                     "offers in crit engine status) instead of the pool's newest")
    sub.add_argument("--approved-by", metavar="NAME", help="With --run: the user approved one more candidate; a "
                     "segment of one candidate is opened (crit run resume --candidates 1) for the upgrade")
    sub.add_argument("--finish", action="store_true", help="With --run: move the route onto its upgrade candidate once "
                     "it is selected, or record that it did not qualify")
    sub.add_argument("--candidate", metavar="ID", help="With --finish: the upgrade candidate (default: the newest)")
    sub = subs.add_parser("port", help="A route's portable part (its plugins and configuration, without the kernel "
                                       "tuning, decisions and compiled kernels of its GPU), to port it to a sibling GPU")
    sub.add_argument("engine", metavar="ENGINE")
    sub.add_argument("model", metavar="ROUTE", help="MODEL, or MODEL:NAME for a named route")
    sub.add_argument("out", type=Path, metavar="OUT", help="A new or empty folder")
    sub.add_argument("--device", type=Path, help="A crit eval probe result of the GPU it ports to (default: "
                                                  "settings.toml's device, this machine's)")
    sub = subs.add_parser("migrate", help="Convert an engine an older crit pull installed (install.json beside one "
                                          "package) into a one-route engine in place, downloading nothing; the old "
                                          "folder is kept under the store's .legacy-installs/")
    sub.add_argument("engine", metavar="OWNER/NAME")
    sub.add_argument("--device", type=Path, help="A crit eval probe result the route is checked against (default: "
                                                  "settings.toml's device, else the store's device.json)")
    subs.add_parser("list", help="The engines in the store")
    return parser


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    if args.action == "add":
        if args.run and not args.workspace:
            command.error("--run goes with --workspace")
        if args.package and not args.model:
            command.error("--package goes with --model, the checkpoint it serves")
        if args.run and (args.model or args.context or args.device):
            command.error("--model, --context and --device go with --package; a run gives its own")
        if args.package and args.candidate:
            command.error("--candidate goes with --run")
    try:
        store = EngineStore(args.store or args.project / "engines")
        if args.action == "add":
            result = add(args, store)
        elif args.action == "remove":
            result = store.open(args.engine).remove(args.model)
        elif args.action == "show":
            result = store.open(args.engine).summary()
        elif args.action == "export":
            out = store.open(args.engine).export(args.model, args.out)
            result = {"exported": args.model, "package": str(out)}
        elif args.action == "status":
            probe = device_probe(args.project, args.device) if args.fit else None
            result = status(store.open(args.engine), args.library, probe, args.fit, args.workspace)
        elif args.action == "migrate":
            from .migrate import migrate
            result = migrate(store, args.engine, probe_file(args.project, args.device, store.root / "device.json"))
        elif args.action == "port":
            probe = device_probe(args.project, args.device)
            if probe is None:
                raise ValueError("A port names the GPU it ports to: --device PROBE, or settings.toml's device")
            result = port(store.open(args.engine), args.model, args.out, probe, args.engine)
        elif args.action == "upgrade":
            if args.finish:
                if args.run is None or args.out is not None:
                    command.error("--finish goes with --run WORKSPACE, the route's run")
                result = finish(store.open(args.engine), args.model, args.run, args.candidate)
            else:
                if (args.out is None) == (args.run is None):
                    command.error("upgrade writes the package into OUT, or with --run WORKSPACE into the route's run")
                if args.approved_by and args.run is None:
                    command.error("--approved-by goes with --run")
                result = upgrade(store.open(args.engine), args.model, args.out, args.plugin, args.run, args.source,
                                 args.approved_by)
        else:
            result = store.list()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        from ..errors import report
        report(exc, "error: ", sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
