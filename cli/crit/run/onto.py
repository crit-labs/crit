"""Build onto an engine: `crit run create --record request.json --onto ENGINE`.

The run is still one model, with its own recon, plans, candidates, Eval and stop record; nothing in its records
changes shape. What it takes from the engine (crit.engine.routes) is a start: the engine's newest route (the plugin
versions it pins, its tuning and decisions, its configuration) exported as a plain package under captured/onto/, which
the first candidate starts from, swapping in the model plugin for the run's architecture. A run of a model the engine
already routes on this GPU starts from that route instead (a pulled route's upgrade candidate needs a run of its own). The run records the engine,
its routes and their digests (`onto_engine`), so the route it ends in is labelled as derived, and its selected
candidate joins the engine as a route with `crit engine add ENGINE --run RUN`, under the engine's growth rule.

A run of a model the engine has a route for, on another GPU than that route's, is a port: it starts from the route's
portable part (Engine.port: its plugins and configuration, without the kernel tuning, decisions and compiled kernels
of the GPU it was measured on), sweeps the kernels, records the decisions again, checks and certifies, and its route
joins the engine as that GPU's version of the route (MODEL[:NAME]#GPU).
"""
from pathlib import Path

from crit.engine.routes import Engine, gpu_of, package_digest, same_gpu, split_key
from crit.engine.sources import model_route_id
from crit.records import file_sha

from .records import ONTO_DIR, digest, read_json, safe_path


def describe_onto(reference, folder, request=None):
    """The onto_engine record of the engine in `folder` that the user named `reference` (OWNER/NAME or a folder),
    before its base route is exported into the run (store_base). The base is the run's model's own route where the
    engine has one: on this GPU (or the engine's, without a device) the route itself, so a pulled route's upgrade
    (crit engine upgrade's next step) starts from it; on another GPU only, its portable part (a port: `port` records
    the two GPUs). A model the engine has no route for starts from the engine's newest route."""
    engine = Engine(folder)
    routes = engine.routes()
    if not routes:
        raise ValueError(f"{engine.name} has no route to build onto")
    request = request or {}
    gpu = gpu_of(read_json(Path(request["device"]), max_bytes=16 << 20)) if request.get("device") else None
    own = model_routes(engine, request["model_path"]) if request.get("model_path") else []
    port = None
    here = [r for r in own if gpu is None or same_gpu(r.get("gpu") or engine.gpu, gpu)]
    if here:
        # The model's own route: its unnamed one where it has one (MODEL, beside MODEL:preserve), else the newest.
        base = max(here, key=lambda route: (split_key(route["route"])[1] is None, route["added_at"], route["route"]))
    elif own:
        base = own[0]
        port = {"from_gpu": base.get("gpu") or engine.gpu, "gpu": gpu}
    else:
        base = max(routes.values(), key=lambda route: (route["added_at"], route["route"]))
    return {"engine": str(reference), "name": engine.name, "folder": str(engine.folder), "gpu": engine.gpu,
            "routes": {key: route["digest"] for key, route in routes.items()},
            "base": {"route": base["route"], "model": base["model"], "digest": base["digest"],
                     "configuration_sha256": base["configuration_sha256"],
                     **({"label": base["label"]} if base.get("label") else {})},
            **({"port": port} if port else {}), **({"own": True} if here else {})}


def model_routes(engine, model_path):
    """The engine's routes of the checkpoint in `model_path`, on any GPU: those whose checkpoint is that folder (its
    name: a route records the folder it was measured with, `folder` or `path`), or whose key is the folder's name, else
    those whose recorded files the folder holds. A route key is the model's id, which the checkpoint's folder name
    (ORG--NAME@<revision>) seldom is, and a pulled route records its store's folder, not the one the run names."""
    name, model = Path(model_path).name, model_route_id(model_path)
    found = []
    for key, route in engine.routes().items():
        checkpoint = route.get("checkpoint") or {}
        held = checkpoint.get("folder") or checkpoint.get("path")
        if split_key(key)[0] == model or (held and Path(held).name == name):
            found.append(route)
    if found:
        return found
    same = {}   # files_sha256 of a route's checkpoint -> whether model_path holds those files (routes share one)
    for route in engine.routes().values():
        rows = (route.get("checkpoint") or {}).get("files")
        if rows:
            key = digest(rows)
            if key not in same:
                same[key] = holds_files(model_path, rows)
            if same[key]:
                found.append(route)
    return found


def holds_files(folder, rows):
    """Whether `folder` holds every one of a checkpoint's recorded files, byte for byte: the sizes first, then the
    hashes, smallest file first, so another checkpoint costs a stat or a config's hash and only the same one's weights
    are read (two finetunes differ in nothing but them)."""
    folder = Path(folder)
    try:
        if any((folder / row["path"]).stat().st_size != row["bytes"] for row in rows):
            return False
        return all(file_sha(folder / row["path"]) == row["sha256"] for row in sorted(rows, key=lambda r: r["bytes"]))
    except OSError:
        return False


def store_base(onto, root):
    """Export the onto engine's base route into the run's captured/onto/package/, a plain plugin package the first
    candidate starts from (for a port, its portable part), and return the stored record."""
    target = safe_path(root, ONTO_DIR + "/package")
    engine = Engine(onto["folder"])
    if onto.get("port"):
        ported = engine.port(onto["base"]["route"], target, onto["port"]["gpu"])
        port = {**onto["port"], "dropped": ported["dropped"], "becomes": ported["becomes"],
                "package_digest": package_digest(target)}
        return {**onto, "port": port, "package": ONTO_DIR + "/package", "routes_sha256": digest(onto["routes"])}
    engine.export(onto["base"]["route"], target)
    if package_digest(target) != onto["base"]["digest"]:
        raise ValueError(f"{onto['name']}'s route {onto['base']['route']} changed while it was exported")
    return {**onto, "package": ONTO_DIR + "/package", "routes_sha256": digest(onto["routes"])}


def onto_terms(run, root, workspace):
    """The agent request's paragraph for a run built onto an engine ("" for any other run)."""
    onto = run["spec"].get("onto_engine")
    if not onto:
        return ""
    base = onto["base"]
    if onto.get("port"):
        port = onto["port"]
        return (
            f"\nPort: this run ports {onto['engine']}'s route {base['route']} ({base['digest'][:12]}), measured on "
            f"{(port['from_gpu'] or {}).get('device')}, to this run's GPU, {(port['gpu'] or {}).get('device')}. Its "
            f"portable part is at {root / onto['package']}: the same plugins and configuration, without the per-GPU "
            f"layer it was measured with ({', '.join(port['dropped']) or 'none'}). Keep the plugins as they are; sweep "
            "this GPU's kernel tuning (crit kernels sweep --out into the package, named by configuration "
            "kernel_tuning), record its decisions again (crit plugins decisions), compile what it compiles, then "
            "crit run serve --check and a certified Eval. Once a candidate is selected, crit engine add "
            f"{onto['engine']} --workspace \"{workspace}\" --run {run['run_id']} keeps it as {port['becomes']}, the "
            "route's version for this GPU, beside the original.\n")
    if onto.get("own"):
        return (
            f"\nOwn route: this run is of a model {onto['engine']} ({onto['name']}) already routes on this GPU, "
            f"{base['route']} ({base['digest'][:12]}), exported as a plain plugin package at {root / onto['package']}. "
            "Its candidates start from it: an upgrade package crit engine upgrade ENGINE MODEL OUT wrote (a plugin "
            "another route improved) is a candidate whose parent is that route, with the evidence the offer names. "
            "Its plugin tests, crit run serve --check and a certified Eval measure it; once a candidate is selected, "
            f"crit engine add {onto['engine']} --workspace \"{workspace}\" --run {run['run_id']} --replace moves the "
            "route onto it (the route records the digest it replaces).\n")
    others = sorted(set(onto["routes"]) - {base["route"]})
    device = ((run["spec"]["hardware_constraints"].get("context") or {}).get("device"))
    gpu = (onto["gpu"] or {}).get("device")
    elsewhere = bool(device and gpu and device != gpu)
    return (
        f"\nOnto engine: this run builds onto the engine {onto['engine']} ({onto['name']}), whose routes serve "
        f"{', '.join(sorted(onto['routes']))}. Its newest route, {base['route']} ({base['digest'][:12]}), is exported "
        f"as a plain plugin package at {root / onto['package']}: start the first candidate from it, keeping the plugin "
        "versions, tuning and decisions it pins where they apply, with the model plugin for this run's architecture "
        "(crit models cache, or a new one on model-template). The run is still one model: its recon, plans, "
        "candidates and Evals are this run's, and its route is recorded as derived from the engine"
        + (f" (the engine's other routes, {', '.join(others)}, are not this run's evidence)" if others else "")
        + ". A change to a plugin the engine's routes pin is a new plugin that extends it, so the engine can take "
        "this run's route without changing the bytes its other routes were measured on"
        + (f". This run's GPU ({device}) is not the engine's ({gpu}): sweep and compile this GPU's own kernel "
           "tuning and record its own decisions; its route joins the engine as this GPU's version of it"
           if elsewhere else "")
        + f". Once a candidate is selected, crit engine add {onto['engine']} --workspace \"{workspace}\" --run "
        f"{run['run_id']} merges it into the engine as a route.\n")
