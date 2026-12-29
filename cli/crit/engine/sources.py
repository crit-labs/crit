"""What becomes a route: a run's sealed candidate, or a plain plugin package with the checkpoint it serves.

Each source gives the package to pin, the checkpoint (its folder and every file's size and SHA-256, so crit serve can
verify it as it does a run's model), the limits the route serves at, the GPU it was measured on and its origin, the
record of where its bytes come from.
"""
import contextlib
import os
from pathlib import Path
import re
import shutil
import tempfile

from crit.records import digest, inventory, number, read_json, safe_path

from .routes import CONFIGURATION, DRAFT_FOLDER, model_id

LIMITS = ("kv_tokens", "vram_headroom_bytes", "ram_headroom_bytes")


def model_route_id(model_path):
    """A route id for a checkpoint folder that names none: its folder's name, with every character a route id does
    not take as a hyphen."""
    name = re.sub(r"[^A-Za-z0-9._@+-]", "-", Path(model_path).name).strip("-.") or "model"
    return model_id(name[:128])


def from_candidate(workspace, run_id, candidate_id=None):
    """A sealed candidate of a run (the run's selected one unless named) as a route's source: its package, the run's
    model and its manifest, the run's context and headrooms, the GPU of the run's device file and the run, candidate,
    package and configuration it comes from (with the engine the run derives from, where it does)."""
    from crit.run.store import RunStore
    store = RunStore(workspace)   # read only: the crit this command runs from names the guides
    view = store.get(run_id)
    if view["errors"]:
        raise ValueError(f"{run_id}'s records do not verify: {view['errors']}")
    candidate_id = candidate_id or view["state"]["selected_candidate_id"]
    if not candidate_id:
        raise ValueError(f"{run_id} has no selected candidate; name one with --candidate")
    candidate = next((c for c in view["candidates"] if c["candidate_id"] == candidate_id), None)
    if candidate is None:
        raise ValueError(f"{run_id} has no {candidate_id}")
    if not candidate["sealed"] or not candidate["artifacts"].get("package"):
        raise ValueError(f"{run_id}/{candidate_id} is no sealed candidate with a package: a route is what a run "
                         "sealed and measured")
    root = Path(view["folder"])
    package = safe_path(root, candidate["artifacts"]["package"])
    manifest = read_json(package / "manifest.json")
    spec = view["run"]["spec"]
    model_path = Path(spec["model_path"])
    rows = read_json(safe_path(root, "inputs.json"))["model_manifest"]
    constraints = spec["hardware_constraints"]
    context = constraints.get("context") or {}
    probe = None
    if context.get("device_file") and Path(context["device_file"]).is_file():
        probe = read_json(Path(context["device_file"]), max_bytes=16 << 20)
    elif context.get("device"):
        probe = {"device": context["device"]}
    derived = {key: spec[key]["engine"] for key in ("origin_engine", "onto_engine") if isinstance(spec.get(key), dict)}
    # The compiled kernels crit plugins compile --out RUN_ROOT/compiled wrote for the sealed package, which stays as
    # it is: the route carries them as its compiled/ (with_compiled).
    from crit_plugins.kernels import COMPILED
    compiled = root / COMPILED
    compiled = compiled if compiled.is_dir() and not (package / COMPILED).exists() else None
    return dict(package=package, model_path=model_path, compiled=compiled,
                checkpoint={"model": model_route_id(model_path), "path": str(model_path), "files": rows,
                            "files_sha256": digest(rows)},
                limits={key: constraints[key] for key in LIMITS},
                probe=probe, label=candidate["label"],
                origin={"kind": "candidate", "run_id": run_id, "candidate_id": candidate_id,
                        "package_sha256": digest(manifest), "configuration_sha256": digest(candidate["configuration"]),
                        "model_manifest_sha256": digest(rows),
                        **({"derived_from": derived} if derived else {})})


def named_drafters(configuration):
    """The companion drafter folders a configuration's plugin options name (draft_folder)."""
    options = (configuration.get("plugins") or {}).get("options") or {}
    return sorted({values[DRAFT_FOLDER] for values in options.values()
                   if isinstance(values, dict) and values.get(DRAFT_FOLDER)})


def drafters(package, folder=None):
    """The drafter records of a route made from `package`: the companion drafter its configuration names (a plugin's
    option draft_folder), read from `folder` where one is given, else where the configuration has it. The package keeps
    the folder it was measured with, so its digest does not change; the route loads the recorded one (given_drafters).
    `folder` is refused when its config and weights are not those of the configuration's folder, while that exists."""
    named = named_drafters(read_json(Path(package) / CONFIGURATION))
    if folder is None:
        return [{"path": path} for path in named[:1]]
    folder = Path(folder).expanduser().resolve()
    if not named:
        raise ValueError(f"{package} drafts with no companion drafter (no plugin option {DRAFT_FOLDER}), so it takes "
                         "none")
    from crit_core.model import open_model
    if not folder.is_dir() or open_model(folder).json("config.json") is None:
        raise ValueError(f"{folder} is no drafter folder: it holds no config.json")

    def held(path):
        return {row["path"]: row["sha256"] for row in inventory(path)
                if row["path"] == "config.json" or row["path"].endswith(".safetensors")}
    if Path(named[0]).is_dir() and held(folder) != held(named[0]):
        raise ValueError(f"{folder} is another drafter than the one the package was measured with, {named[0]}")
    return [{"path": str(folder)}]


@contextlib.contextmanager
def with_compiled(source, beside):
    """The package a source becomes a route as: its own, or, where the run kept compiled kernels beside the sealed
    package (from_candidate's `compiled`), a copy of it with them as compiled/, staged in a folder under `beside`
    (hard links where the filesystem takes them) and removed after. The origin records what was carried."""
    compiled = source.get("compiled")
    if compiled is None:
        yield source["package"]
        return
    from crit_plugins.kernels import COMPILED
    Path(beside).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=beside, prefix=".add-") as directory:
        staged = Path(directory) / "package"
        shutil.copytree(source["package"], staged, copy_function=_link)
        shutil.copytree(compiled, staged / COMPILED, copy_function=_link)
        files = [path for path in (staged / COMPILED).rglob("*") if path.is_file()]
        source["origin"]["compiled"] = {"from": COMPILED, "files": len(files),
                                        "bytes": sum(path.stat().st_size for path in files)}
        yield staged


def _link(source, target):
    """copytree's copy: a hard link where the filesystem takes one (the staged copy is read, never written)."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def from_package(package, model_path, kv_tokens, probe=None, headroom=None):
    """A plain plugin package as a route's source: the checkpoint it serves (every file hashed), the context it serves
    at, the machine's headrooms (`headroom`: {vram_headroom_bytes, ram_headroom_bytes}, settings.toml's) and the GPU of
    `probe` (a crit eval probe result)."""
    package = Path(package).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError(f"{model_path} is no checkpoint folder")
    rows = inventory(model_path)
    if not rows:
        raise ValueError(f"{model_path} holds no files")
    number(kv_tokens, "the route's context", 2, 1 << 24, integer=True)
    manifest = package / "manifest.json"
    return dict(package=package, model_path=model_path,
                checkpoint={"model": model_route_id(model_path), "path": str(model_path), "files": rows,
                            "files_sha256": digest(rows)},
                limits={"kv_tokens": kv_tokens, **(headroom or {})}, probe=probe, label=None,
                origin={"kind": "package",
                        **({"package_sha256": digest(read_json(manifest))} if manifest.is_file() else {})})
