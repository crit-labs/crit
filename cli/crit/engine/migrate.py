"""Convert an engine an older crit installed (one package beside install.json) into a one-route engine, in place.

Before engines had routes, `crit pull OWNER/NAME` wrote STORE/OWNER/NAME/install.json, the package it installed
(package/) and the card it read (card.json, card.lock.json), and the checkpoint and drafters into the store's models/.
Every byte a route needs is already there, so the conversion refetches nothing: the package becomes the engine's one
route, keyed by the checkpoint install.json names, with that checkpoint's file list from card.lock.json (checked against
install.json's files_sha256), the drafters it downloaded, its limits, and install.json's record of the install as the
route's origin. The engine is made beside the old folder and checked without the GPU (its route digest recomputed,
the route materialised, Core's check_package against the checkpoint and the store's or settings' device probe); only
then does the old folder move to STORE/.legacy-installs/<date>/OWNER/NAME, kept whole, and the engine take its place.
Moving it back undoes the conversion.
"""
import datetime
import re
import shutil
import tempfile
from pathlib import Path

from crit.records import digest, now, read_json, safe_path

from .routes import BUILT, CONFIGURATION, ENGINE_FILE, Engine, remove_tree, route_folder_name
from .store import LEGACY_INSTALL, EngineStore, engine_id

LEGACY_FOLDER = ".legacy-installs"   # where a converted install's old folder is kept, by date
NOTICES = ("card.json", "card.lock.json", "THIRD_PARTY.md", "LICENSES.txt")
FOUND_GPU = re.compile(r"(?P<device>.+?) \(compute capability (?P<capability>[0-9.]+)\)")


def legacy_gpu(install):
    """The GPU an old install was checked against: its gpu_arch requirement's finding, as install.json recorded it."""
    for row in (install.get("requirements") or {}).get("checks") or []:
        found = FOUND_GPU.fullmatch(str(row.get("found") or "")) if row.get("requirement") == "gpu_arch" else None
        if found:
            return {"device": found["device"], "compute_capability": found["capability"]}
    return None


def checkpoint_record(install, lock, store):
    """The route's checkpoint: install.json's, with its file list from card.lock.json, which must be the list it
    installed (install.json's files_sha256) and whose folder must be in the store."""
    checkpoint = dict(install.get("checkpoint") or {})
    model = checkpoint.get("model")
    entry = (lock.get("checkpoints") or {}).get(model)
    if not model or not entry:
        raise ValueError(f"install.json names no checkpoint card.lock.json pins ({model!r})")
    if checkpoint.get("files_sha256") and digest(entry["files"]) != checkpoint["files_sha256"]:
        raise ValueError(f"card.lock.json's files for {model} are not the files install.json installed: the card "
                         "changed since; crit pull --force installs the current card")
    if not checkpoint.get("folder") or not safe_path(store, checkpoint["folder"]).is_dir():
        raise ValueError(f"{model}'s checkpoint is not in the store ({checkpoint.get('folder')}); a conversion "
                         "downloads nothing")
    return {**{k: checkpoint[k] for k in ("model", "repository", "revision", "folder", "from") if k in checkpoint},
            "files": entry["files"], "files_sha256": digest(entry["files"])}


def drafters_of(install, store):
    found = []
    for download in install.get("downloads") or []:
        if download.get("kind") != "drafter":
            continue
        if not download.get("folder") or not safe_path(store, download["folder"]).is_dir():
            raise ValueError(f"The drafter {download.get('repository')} is not in the store ({download.get('folder')}); "
                             "a conversion downloads nothing")
        found.append({k: download[k] for k in ("repository", "revision", "folder") if download.get(k)})
    return found


def check_route(engine, key, probe=None):
    """Check a route without the GPU: its files against its digest, the route materialised, and Core's check that
    its package is an engine for its checkpoint on the device `probe` describes (a crit eval probe result)."""
    from crit_core.engine import check_package
    from crit_plugins import PluginError
    serving = engine.serving(key)
    try:
        check_package(serving["package"], serving["model_path"], serving["configuration"],
                      probe=read_json(Path(probe), max_bytes=16 << 20) if probe else None)
    except PluginError as exc:
        raise ValueError(f"{engine.name}'s route {key} is no engine Core can load: {exc}") from None
    return serving


def migrate(store, engine, probe=None, day=None):
    """Convert the old install of `engine` in the store into a one-route engine (module docstring); `probe` (a crit
    eval probe result) checks it against this machine's device without the GPU. Returns what was done and where the
    old folder is kept."""
    store = store if isinstance(store, EngineStore) else EngineStore(store)
    engine = engine_id(engine)
    folder = store.folder(engine)
    if (folder / ENGINE_FILE).is_file():
        raise ValueError(f"{engine} is an engine of routes already")
    if not (folder / LEGACY_INSTALL).is_file():
        raise ValueError(f"{engine} has no {LEGACY_INSTALL} in {folder}: nothing an older crit installed to convert")
    install = read_json(folder / LEGACY_INSTALL)
    if install.get("record_kind") != "engine_install":
        raise ValueError(f"{folder / LEGACY_INSTALL} is not an install record")
    package = folder / "package"
    if not (package / CONFIGURATION).is_file():
        raise ValueError(f"{engine}'s install holds no package/{CONFIGURATION}")
    lock = read_json(folder / "card.lock.json", max_bytes=16 << 20)
    checkpoint = checkpoint_record(install, lock, store.root)
    drafters = drafters_of(install, store.root)
    model = checkpoint["model"]
    origin = {"kind": "pull", **{k: install[k] for k in ("title", "installed_at", "crit_version", "card", "source",
                                                         "requirements", "build") if k in install},
              "converted": {"from": LEGACY_INSTALL, "at": now(), "package_sha256": (install.get("package") or {}).get("sha256")}}
    gpu = legacy_gpu(install)
    staging = Path(tempfile.mkdtemp(dir=store.root, prefix=".migrate-"))
    try:
        copy = staging / ".package"
        shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__"))
        # Made two levels below the store, as an engine sits, so its checkpoint and drafters resolve in the store.
        made = Engine.create(staging / folder.name, engine, gpu)
        route = made.add(copy, model, checkpoint=checkpoint, limits=install.get("limits"), drafters=drafters,
                         origin=origin, gpu=gpu, label=install.get("title") or engine)
        for name in NOTICES:
            if (folder / name).is_file():
                shutil.copy2(folder / name, made.folder / name)
        if (folder / "logs" / "build.log").is_file():
            logs = made.folder / "routes" / route_folder_name(model) / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder / "logs" / "build.log", logs / "build.log")
        serving = check_route(made, model, probe)
        remove_tree(made.folder / BUILT)   # materialised for the check; made again where it serves
        kept = safe_path(store.root, f"{LEGACY_FOLDER}/{day or datetime.date.today().isoformat()}/{engine}")
        if kept.exists():
            raise ValueError(f"{kept} exists already; move it away to convert {engine} again")
        kept.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(kept)
        try:
            made.folder.rename(folder)
        except OSError:
            kept.rename(folder)
            raise
    finally:
        remove_tree(staging)
    converted = Engine(folder)
    check_route(converted, model, probe)
    return {"engine": engine, "route": route["route"], "digest": route["digest"],
            "checkpoint": checkpoint["folder"], "drafters": [d["folder"] for d in drafters],
            "files": len(route["files"]), "gpu": gpu, "kept": str(kept),
            "undo": f"remove {folder} and move {kept} back to it",
            "checked": {"route": serving["route"]["route"], "package": "check_package passed"}}

