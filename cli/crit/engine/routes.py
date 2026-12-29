"""An engine that grows per model: a pool of content-addressed files and a table of routes, one route per model.

A route is what a plugin package is: the files of a sealed package (its plugins, their sources, its kernel tuning,
its decisions record, its configuration.json) and the checkpoint and limits it serves at. Its digest is the hash of
its configuration and of every file it pins, so a route names the exact bytes it was measured on. An engine holds
every route's files once in its pool, however many routes pin them:

    ENGINE/engine.json                  the engine: its name, the GPU it is built for, its routes and their digests,
                                        the default route
    ENGINE/pool/<sha[:2]>/<sha256>      every file any route pins, stored once, read-only
    ENGINE/routes/<model>/route.json    one route: its files (path, bytes, sha256), digest, checkpoint, limits, origin
    ENGINE/.routes/<digest>/            a route materialised as a plain plugin package (hard links into the pool),
                                        built again at will

Core's loader stays single-model: a route is materialised as a plain package and loaded as one
(crit_core.engine.load(package, model, configuration)). A one-route engine is exactly a package, and a package is a
one-route engine (package_files). Adding a model adds a route and may add files to the pool; it never changes a byte
another route pins (the growth rule, checked by comparing every other route's digest before and after). Removing a
route deletes the files no other route pins. A route's per-GPU layer is one GPU: tuning, decisions and compiled
kernels belong to the GPU they were swept on (gpu_layer), so a route measured on another GPU than the engine's is that
GPU's version of the route, MODEL[:NAME]#GPU, and Engine.port starts a port from a route's portable part.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import stat

from crit.records import (digest, file_sha, inventory, keys, now, number, read_json, safe_path, sha, text,
                          verify_inventory, write_json)

ENGINE_FILE = "engine.json"
POOL = "pool"
ROUTES = "routes"
ROUTE_FILE = "route.json"
BUILT = ".routes"   # materialised routes, rebuilt at will
CONFIGURATION = "configuration.json"
PLUGINS = "plugins"
# A sealed or installed package's record of itself (its inventory and build identities): a record about the package,
# not part of the package a route pins.
PACKAGE_MANIFEST = "manifest.json"
SOURCES = "_sources"   # a package's copies of code its plugins import (crit plugins)
ROUTE_DIGEST_VERSION = 1
# A route's model id: crit-hub's checkpoint key (name@encoding), a folder name.
ROUTE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@+-]{0,127}")
# A route's name, for a model with several routes (fast, exact, long): its key is model:name, its folder model~name.
ROUTE_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
ENGINE_FIELDS = {"schema_version", "record_kind", "name", "created_at", "crit_version", "gpu", "default", "routes"}
ROUTE_FIELDS = {"schema_version", "record_kind", "route", "model", "digest", "configuration_sha256", "files", "added_at",
                "crit_version", "origin"}
ROUTE_OPTIONAL = {"name", "checkpoint", "limits", "drafters", "gpu", "replaces", "label"}


def model_id(value):
    """A model id: 1-128 letters, digits, dots, underscores, @, + or hyphens (crit-hub's checkpoint keys)."""
    if not isinstance(value, str) or not ROUTE_ID.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"A route is named by its model as crit-hub names a checkpoint (letters, digits, . _ @ + -), "
                         f"not {value!r}")
    return value


def route_key(model, name=None):
    """A route's key in its engine: its model's id, or model:name when the model has a named route (several routes
    for one checkpoint, each its own run and certification: fast, exact, long)."""
    model_id(model)
    if name is None:
        return model
    if not isinstance(name, str) or not ROUTE_NAME.fullmatch(name):
        raise ValueError(f"A route's name is 1-64 lowercase letters, digits, dots, underscores or hyphens, not {name!r}")
    return f"{model}:{name}"


GPU_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def gpu_slug(gpu):
    """A GPU's short name in a route key: its device name in lowercase words (NVIDIA GeForce RTX 4090: rtx-4090),
    else sm<compute capability>."""
    name = (gpu or {}).get("device") or ""
    words = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    for prefix in ("nvidia-", "geforce-", "amd-", "radeon-"):
        words = words[len(prefix):] if words.startswith(prefix) else words
    if not words:
        words = "sm" + re.sub(r"[^0-9]", "", str((gpu or {}).get("compute_capability") or ""))
    if not GPU_SLUG.fullmatch(words[:64]) or words == "sm":
        raise ValueError(f"{gpu!r} names no GPU a route can be kept for")
    return words[:64]


def split_key(key):
    """(model, name or None, GPU slug or None) of a route key MODEL[:NAME][#GPU], checked. A key without #GPU is the
    route on the engine's own GPU; MODEL[:NAME]#GPU is the same route ported to a sibling GPU, its per-GPU layer
    (kernel tuning, decisions, compiled kernels) that GPU's."""
    if not isinstance(key, str):
        raise ValueError(f"A route is MODEL, MODEL:NAME or either with #GPU, not {key!r}")
    base, hash_, slug = key.partition("#")
    if hash_ and not GPU_SLUG.fullmatch(slug):
        raise ValueError(f"A route's GPU (after #) is lowercase letters, digits and hyphens, not {slug!r}")
    model, colon, name = base.partition(":")
    route_key(model, name if colon else None)
    return model, (name if colon else None), (slug if hash_ else None)


def route_id(key):
    """A route key, checked (split_key)."""
    split_key(key)
    return key


def base_key(key):
    """A route key without its #GPU: the route as a client names it."""
    return route_id(key).partition("#")[0]


# Compiled kernels: built for one GPU's architecture, so part of a route's per-GPU layer.
COMPILED = (".so", ".pyd", ".dll", ".cubin", ".ptx", ".fatbin", ".hsaco")


def gpu_layer(configuration, files):
    """The paths of a route's per-GPU layer: what belongs to the GPU it was swept and measured on, not to the model
    or the plugins. Its kernel tuning tables (the folder configuration "kernel_tuning" names), its decisions record
    (configuration "decisions", else the package's decisions.json) and its compiled kernels (COMPILED). The rest,
    its plugins, their sources and its configuration, is portable to a sibling GPU."""
    tuning = configuration.get("kernel_tuning")
    tuning = tuning.strip("/") if isinstance(tuning, str) else None
    decisions = configuration["decisions"] if "decisions" in configuration else "decisions.json"
    layer = []
    for row in files:
        path = row["path"]
        if ((tuning and (path == tuning or path.startswith(tuning + "/")))
                or (isinstance(decisions, str) and path == decisions) or path.endswith(COMPILED)):
            layer.append(path)
    return layer


def route_folder_name(key):
    """The folder of a route under routes/: its key, with ~ for the colon a Windows file name cannot hold."""
    return route_id(key).replace(":", "~")


def package_files(package):
    """The files a package's route pins: every file of the package but its own manifest (PACKAGE_MANIFEST), as
    {path, bytes, sha256} rows in inventory order. Refuses a folder that is no plugin package."""
    package = Path(package)
    if not (package / CONFIGURATION).is_file() or not (package / PLUGINS).is_dir():
        raise ValueError(f"{package} is no plugin package: a package is its {PLUGINS}/ and the {CONFIGURATION} whose "
                         "plugins selection names them")
    rows = inventory(package, exclude={PACKAGE_MANIFEST})
    caches = [row["path"] for row in rows if "__pycache__" in row["path"].split("/")]
    if caches:
        raise ValueError(f"{package} holds bytecode caches ({caches[0]}, ...): a route pins source, never bytecode")
    return rows


def route_digest(configuration, files):
    """A route's identity: the hash of its configuration and of every file it pins, by path and SHA-256."""
    return digest({"route": ROUTE_DIGEST_VERSION, "configuration": configuration,
                   "files": sorted([row["path"], row["sha256"]] for row in files)})


def package_digest(package):
    """The route digest of a plain package (a one-route engine)."""
    rows = package_files(package)
    return route_digest(read_json(Path(package) / CONFIGURATION), rows)


def plugin_part(path):
    """The plugin a route's file belongs to, the unit routes share and upgrade: plugins/<id>, or
    plugins/_sources/<folder> for code its plugins import; None for a file outside plugins/ (the configuration, kernel
    tuning, decisions), which is the route's own."""
    parts = path.split("/")
    if parts[0] != PLUGINS or len(parts) < 3:
        return None
    if parts[1] == SOURCES:
        return "/".join(parts[:3]) if len(parts) > 3 else None
    return "/".join(parts[:2])


def plugin_versions(files):
    """{part: {path: sha256}} of a route's files, by plugin_part."""
    found = {}
    for row in files:
        part = plugin_part(row["path"])
        if part:
            found.setdefault(part, {})[row["path"]] = row["sha256"]
    return found


def gpu_of(probe):
    """The GPU an engine is built for, from a crit eval probe result: its name and compute capability (a probe of
    several devices names its first), or None for no probe."""
    if not probe:
        return None
    first = next((d for d in probe.get("devices") or [] if isinstance(d, dict)), {})
    name = probe.get("device") or first.get("device")
    capability = probe.get("compute_capability") or first.get("compute_capability")
    if not name and not capability:
        return None
    return {"device": str(name) if name else None, "compute_capability": str(capability) if capability else None}


def same_gpu(one, other):
    """Whether two GPU records name the same GPU, as far as both say."""
    if not one or not other:
        return True
    return all(one.get(key) is None or other.get(key) is None or one[key] == other[key]
               for key in ("device", "compute_capability"))


def _writable(path):
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def remove_tree(folder):
    """Delete a folder of the engine whose files may be read-only (pool files, and their hard links in a materialised
    route, which Windows refuses to delete until the attribute is cleared; Engine._protect sets it again on the pool
    files that stay)."""
    for root, folders, files in os.walk(folder, topdown=False):
        for name in files:
            path = os.path.join(root, name)
            try:
                os.unlink(path)
            except PermissionError:
                _writable(path)
                os.unlink(path)
        for name in folders:
            os.rmdir(os.path.join(root, name))
    os.rmdir(folder)


class Engine:
    """An engine folder (engine.json, its pool and routes). Engine(folder) opens one; Engine.create makes one."""

    def __init__(self, folder):
        self.folder = Path(folder).expanduser().absolute()
        if not (self.folder / ENGINE_FILE).is_file():
            hint = (" (it is a plugin package: crit engine add ENGINE --package it makes it a route of an engine)"
                    if (self.folder / CONFIGURATION).is_file() else "")
            raise ValueError(f"{self.folder} holds no {ENGINE_FILE}: no engine{hint}")
        self.record   # read and checked once on open

    @classmethod
    def create(cls, folder, name, gpu=None):
        """A new, empty engine in `folder` (made, or empty)."""
        from crit import __version__
        folder = Path(folder).expanduser().absolute()
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"{folder} is not empty; an engine is made in a new or empty folder")
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / ENGINE_FILE, {"schema_version": 1, "record_kind": "crit_engine",
                                          "name": text(name, "engine name", 200), "created_at": now(),
                                          "crit_version": __version__, "gpu": gpu, "default": None, "routes": {}})
        return cls(folder)

    @property
    def record(self):
        value = read_json(self.folder / ENGINE_FILE)
        keys(value, ENGINE_FIELDS)
        if value["schema_version"] != 1 or value["record_kind"] != "crit_engine":
            raise ValueError(f"{self.folder / ENGINE_FILE} is not an engine record")
        if not isinstance(value["routes"], dict):
            raise ValueError(f"{self.folder / ENGINE_FILE}: routes is an object of model: route digest")
        for model, value_digest in value["routes"].items():
            route_id(model)
            sha(value_digest, f"route {model}'s digest")
        if value["default"] is not None and value["default"] not in value["routes"]:
            raise ValueError(f"{self.folder / ENGINE_FILE}: the default route {value['default']} is no route")
        return value

    @property
    def name(self):
        return self.record["name"]

    @property
    def gpu(self):
        return self.record["gpu"]

    def route_keys(self):
        """The routes' keys (MODEL or MODEL:NAME), the default first."""
        record = self.record
        return sorted(record["routes"], key=lambda key: (key != record["default"], key))

    def routes_of(self, model):
        """The keys of `model`'s routes: its unnamed route first, then its named ones."""
        return sorted((key for key in self.record["routes"] if split_key(key)[0] == model and "#" not in key),
                      key=lambda k: (":" in k, k))

    def resolve(self, key, gpu=None):
        """The route that serves `key` (MODEL or MODEL:NAME) on `gpu` (a GPU record, or None for any): the route on the
        engine's own GPU, else the route ported to `gpu` (key#GPU). A key that names its GPU is itself. Refused, naming
        crit engine port, where the route has no version for `gpu`."""
        record = self.record
        route_id(key)
        if "#" in key or gpu is None:
            if key in record["routes"]:
                return key
            ported = [k for k in record["routes"] if base_key(k) == key]
            if len(ported) == 1:
                return ported[0]
            raise ValueError(f"{record['name']} has no route for {key} (routes: {', '.join(self.route_keys()) or 'none'})")
        if key in record["routes"] and same_gpu(self.route(key).get("gpu") or record["gpu"], gpu):
            return key
        ported = f"{key}#{gpu_slug(gpu)}"
        if ported in record["routes"]:
            return ported
        if key in record["routes"] or any(base_key(k) == key for k in record["routes"]):
            raise ValueError(f"{record['name']}'s route {key} is kept for {describe_gpu(record['gpu'])}, not for "
                             f"{describe_gpu(gpu)}: crit engine port ENGINE {key} OUT --device PROBE starts its port "
                             "(the same plugins, its kernels swept and its decisions recorded again)")
        raise ValueError(f"{record['name']} has no route for {key} (routes: {', '.join(self.route_keys()) or 'none'})")

    def _protect(self):
        """Every pool file read-only again (clearing the attribute of a hard link clears it on the pool's file)."""
        for path in (self.folder / POOL).glob("*/*") if (self.folder / POOL).is_dir() else []:
            if path.is_file() and os.access(path, os.W_OK):
                os.chmod(path, stat.S_IREAD)

    def _route_file(self, key):
        return self.folder / ROUTES / route_folder_name(key) / ROUTE_FILE

    def blob(self, sha256):
        return self.folder / POOL / sha256[:2] / sha256

    def route(self, model):
        """A route's record, checked against engine.json and its files: its digest recomputed from the files it
        lists and its configuration, which must be in the pool."""
        record = self.record
        route_id(model)
        if model not in record["routes"]:
            raise ValueError(f"{record['name']} has no route for {model} (routes: {', '.join(self.route_keys()) or 'none'})")
        value = read_json(self._route_file(model))
        keys(value, ROUTE_FIELDS, ROUTE_OPTIONAL)
        if (value["schema_version"] != 1 or value["record_kind"] != "engine_route" or value["route"] != model
                or route_key(value["model"], value.get("name")) != base_key(model)):
            raise ValueError(f"{self._route_file(model)} is not {model}'s route")
        if value["digest"] != record["routes"][model]:
            raise ValueError(f"{model}'s route is not the one {ENGINE_FILE} pins ({value['digest'][:12]} against "
                             f"{record['routes'][model][:12]})")
        self._check_route(value)
        return value

    def _check_route(self, value):
        configuration = self.configuration(value)
        if digest(configuration) != value["configuration_sha256"]:
            raise ValueError(f"{value['route']}'s configuration is not the one its route records")
        if route_digest(configuration, value["files"]) != value["digest"]:
            raise ValueError(f"{value['route']}'s route digest does not match its files and configuration")
        missing = [row["path"] for row in value["files"] if not self.blob(row["sha256"]).is_file()]
        if missing:
            raise ValueError(f"{value['route']}'s route pins files the pool lacks: {', '.join(missing[:5])}")

    def configuration(self, value):
        """A route's configuration: its configuration.json from the pool."""
        row = next((row for row in value["files"] if row["path"] == CONFIGURATION), None)
        if row is None:
            raise ValueError(f"{value['route']}'s route pins no {CONFIGURATION}")
        return read_json(self.blob(row["sha256"]))

    def routes(self):
        """Every route, checked, by model, the default first."""
        return {model: self.route(model) for model in self.route_keys()}

    def digests(self):
        """Every route's digest as its files and configuration give it now (route_digest), by model."""
        found = {}
        for model in self.record["routes"]:
            value = read_json(self._route_file(model))
            found[model] = route_digest(self.configuration(value), value["files"])
        return found

    @contextmanager
    def writing(self):
        from crit.lease import lease
        with lease(self.folder):
            yield

    def _store(self, package, rows):
        """Every file of `rows` from `package` into the pool, a file whose bytes the pool holds already kept as it
        is; a damaged one (bytes that are not its name's) is replaced, so adding a route again repairs it. Returns
        the bytes added."""
        added = 0
        for row in rows:
            target = self.blob(row["sha256"])
            if target.is_file():
                if file_sha(target) == row["sha256"]:
                    continue
                os.chmod(target, stat.S_IREAD | stat.S_IWRITE)
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            shutil.copyfile(safe_path(package, row["path"]), part)
            if file_sha(part) != row["sha256"]:
                part.unlink()
                raise ValueError(f"{row['path']} changed while it was added to the pool")
            os.chmod(part, stat.S_IREAD)
            os.replace(part, target)
            added += row["bytes"]
        return added

    def add(self, package, model, *, name=None, checkpoint=None, limits=None, drafters=None, origin=None, gpu=None,
            label=None, replace=False, default=False):
        """Merge `package` into the engine as `model`'s route. The growth rule: every other route keeps its digest,
        so adding a model never changes the bytes another model was measured on. A model that has a route is
        refused unless `replace` (a deliberate route upgrade, which records the digest it replaces). A route measured
        on another GPU than the engine's is kept as that GPU's version of the route, MODEL[:NAME]#GPU (a port: the same
        route, its per-GPU layer swept and measured there). Returns the route record."""
        from crit import __version__
        checkpoint, drafters, origin = self._in_store(checkpoint, drafters, origin)
        checkpoint_model, model = model_id(model), route_key(model, name)
        if not same_gpu(self.record["gpu"], gpu):
            model = f"{model}#{gpu_slug(gpu)}"
        package = Path(package).expanduser().absolute()
        rows = package_files(package)
        configuration = read_json(package / CONFIGURATION)
        with self.writing():
            record = self.record
            if model in record["routes"] and not replace:
                raise ValueError(f"{record['name']} has a route for {model} already ({record['routes'][model][:12]}); "
                                 "a new version of it is a route upgrade: --replace, after its candidate's checks "
                                 "and Eval")
            if model not in record["routes"] and replace:
                raise ValueError(f"{record['name']} has no route for {model} to replace")
            before = {m: d for m, d in self.digests().items() if m != model}
            self._store(package, rows)
            value = {"schema_version": 1, "record_kind": "engine_route", "route": model, "model": checkpoint_model,
                     **({"name": name} if name is not None else {}),
                     "digest": route_digest(configuration, rows), "configuration_sha256": digest(configuration),
                     "files": rows, "added_at": now(), "crit_version": __version__, "origin": origin or {},
                     **({"label": text(label, "route label", 400)} if label else {}),
                     **({"checkpoint": checkpoint} if checkpoint else {}),
                     **({"limits": limits} if limits else {}),
                     **({"drafters": list(drafters)} if drafters else {}),
                     **({"gpu": gpu} if gpu else {}),
                     **({"replaces": record["routes"][model]} if replace else {})}
            path = self._route_file(model)
            kept = path.read_bytes() if path.is_file() else None
            write_json(path, value, max_bytes=16 << 20)
            after = {m: d for m, d in self.digests().items() if m != model}
            changed = sorted(m for m in before if after.get(m) != before[m])
            if changed:
                if kept is None:
                    remove_tree(path.parent)
                else:
                    path.write_bytes(kept)
                raise ValueError(f"Adding {model} would change the bytes of {', '.join(changed)}'s route; an engine "
                                 "only grows: a change to a shared plugin is a new plugin that extends it")
            routes = {**record["routes"], model: value["digest"]}
            write_json(self.folder / ENGINE_FILE, {**record, "routes": dict(sorted(routes.items())),
                                                   "gpu": record["gpu"] or gpu,
                                                   "default": model if default or record["default"] is None
                                                   else record["default"]})
            self._collect()
        return self.route(model)

    def take(self, other, keys=None, *, as_model=None, name=None, replace=False, default=False):
        """Add another engine's routes (`keys`, default all of them) to this one, each as it is there: its files,
        checkpoint, limits, drafters, GPU, label and origin, with the engine it was taken from (origin.taken_from). A
        single route may take a model id (`as_model`) and a name of its own. Nothing is copied but the plugin files: a
        checkpoint a route here serves already, file for file, is read where this engine has it, and any other, like
        a drafter, where the other engine has it. A route this engine has is refused before any is added, unless
        `replace`. Returns the route records."""
        if other.folder == self.folder:
            raise ValueError(f"{self.name} is the engine itself: its routes come from another one")
        keys_ = [route_id(key) for key in keys] if keys else other.route_keys()
        if not keys_:
            raise ValueError(f"{other.name} has no routes to take")
        if (as_model or name) and len(keys_) != 1:
            raise ValueError(f"A new name is one route's, and {other.name} gives {len(keys_)}: name the one to take")
        source, wanted = other.store_root.absolute(), []
        for key in keys_:
            route = other.route(key)
            model, own, _ = split_key(key)
            model, own = as_model or model, name or own
            gpu = route.get("gpu") or other.gpu
            target = route_key(model, own)
            if not same_gpu(self.record["gpu"], gpu):
                target = f"{target}#{gpu_slug(gpu)}"
            if target in self.record["routes"] and not replace:
                raise ValueError(f"{self.name} has a route for {target} already ({self.record['routes'][target][:12]}): "
                                 "take the other under a name of its own (one route, with a new name), or replace it")
            wanted.append((key, route, model, own, gpu, target))

        def located(entry, store):
            return ({**{k: v for k, v in entry.items() if k != "folder"}, "path": str(store / entry["folder"])}
                    if entry.get("folder") else entry)
        held = {digest(entry["files"]): located(entry, self.store_root.absolute())
                for entry in (value.get("checkpoint") for value in self.routes().values()) if entry}
        added = []
        for key, route, model, own, gpu, target in wanted:
            entry = route.get("checkpoint")
            added.append(self.add(
                other.materialise(key), model, name=own, gpu=gpu, label=route.get("label"), limits=route.get("limits"),
                checkpoint=entry and held.get(digest(entry["files"]), located(entry, source)),
                drafters=[located(entry, source) for entry in route.get("drafters") or []],
                origin={**route["origin"], "taken_from": {"engine": other.name, "route": key}},
                replace=target in self.record["routes"], default=default and key == keys_[0]))
        return added

    def remove(self, model):
        """Drop `model`'s route and delete every file of the pool, and every materialised route, that no other route
        pins. Returns what was removed."""
        model = route_id(model)
        with self.writing():
            record = self.record
            if model not in record["routes"]:
                raise ValueError(f"{record['name']} has no route for {model} (routes: {', '.join(self.route_keys()) or 'none'})")
            routes = {m: d for m, d in record["routes"].items() if m != model}
            default = record["default"] if record["default"] != model else (sorted(routes)[0] if routes else None)
            write_json(self.folder / ENGINE_FILE, {**record, "routes": routes, "default": default})
            freed = self._collect()
        return {"engine": record["name"], "removed": model, "digest": record["routes"][model], "default": default,
                **freed}

    def _collect(self):
        """Delete what no route of engine.json pins: route folders, pool files, materialised routes."""
        record = self.record
        pinned, files, freed = set(), 0, 0
        for model in record["routes"]:
            pinned |= {row["sha256"] for row in read_json(self._route_file(model),
                                                          max_bytes=16 << 20)["files"]}
        kept = {route_folder_name(key) for key in record["routes"]}
        for folder in sorted((self.folder / ROUTES).glob("*")) if (self.folder / ROUTES).is_dir() else []:
            if folder.name not in kept:
                remove_tree(folder)
        for path in sorted((self.folder / POOL).glob("*/*")) if (self.folder / POOL).is_dir() else []:
            if path.name not in pinned:
                size = path.stat().st_size
                _writable(path)
                path.unlink()
                files += 1
                freed += size
        for folder in (self.folder / POOL).glob("*") if (self.folder / POOL).is_dir() else []:
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
        digests = set(record["routes"].values())
        for folder in sorted((self.folder / BUILT).glob("*")) if (self.folder / BUILT).is_dir() else []:
            if folder.name not in digests:
                remove_tree(folder)
        self._protect()
        return {"files_deleted": files, "bytes_freed": freed}

    def materialise(self, model):
        """`model`'s route as a plain plugin package, ENGINE/.routes/<digest>/: every file it pins hard-linked from the
        pool (copied where links fail), checked byte for byte. A package already there that checks out is kept.
        Returns the package's folder."""
        value = self.route(model)
        target = self.folder / BUILT / value["digest"]
        if target.is_dir():
            try:
                verify_inventory(target, value["files"])
                return target
            except ValueError:
                remove_tree(target)
                self._protect()
        part = self.folder / BUILT / (value["digest"] + ".part")
        if part.exists():
            remove_tree(part)
            self._protect()
        for row in value["files"]:
            destination = safe_path(part, row["path"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(self.blob(row["sha256"]), destination)
            except OSError:
                shutil.copyfile(self.blob(row["sha256"]), destination)
        try:
            verify_inventory(part, value["files"])
        except ValueError:
            remove_tree(part)
            self._protect()
            raise ValueError(f"The pool's files of {model}'s route differ from the bytes it pins: the engine is "
                             "damaged") from None
        os.replace(part, target)
        return target

    def export(self, model, target):
        """`model`'s route as a standalone single-model package in `target` (a new or empty folder): plain copies of
        its files, so the package is today's plugin package, whose route digest is the route's."""
        value = self.route(model)
        target = Path(target).expanduser().absolute()
        if target.exists() and any(target.iterdir()):
            raise ValueError(f"{target} is not empty; a route is exported into a new or empty folder")
        for row in value["files"]:
            destination = safe_path(target, row["path"]) if target.exists() else target / row["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.blob(row["sha256"]), destination)
        verify_inventory(target, value["files"])
        return target

    def status(self):
        """How each route's plugins stand to the pool's newest version of each: per route, every plugin it pins
        (plugin_part) as `newest` (the bytes of the most recently added route that holds the plugin) or `behind`
        (an older version: the route that holds the newest and the files an upgrade would touch), and the other routes
        that pin the same bytes. A behind route keeps serving its pins; crit engine upgrade starts the deliberate
        step that moves it."""
        routes = self.routes()
        versions = {model: plugin_versions(value["files"]) for model, value in routes.items()}
        newest = {}
        for model in sorted(routes, key=lambda m: (routes[m]["added_at"], m)):
            for part in versions[model]:
                newest[part] = model
        rows = []
        for model in self.route_keys():
            plugins = []
            for part, mine in sorted(versions[model].items()):
                latest = newest[part]
                theirs = versions[latest][part]
                shared = sorted(other for other in versions if other != model and versions[other].get(part) == mine)
                row = {"plugin": part, "state": "newest" if theirs == mine else "behind", "shared_with": shared}
                if theirs != mine:
                    row["newest_in"] = latest
                    row["files"] = sorted(path for path in set(mine) | set(theirs) if mine.get(path) != theirs.get(path))
                plugins.append(row)
            rows.append({"route": model, "model": routes[model]["model"], "digest": routes[model]["digest"],
                         "added_at": routes[model]["added_at"],
                         "behind": [row["plugin"] for row in plugins if row["state"] == "behind"], "plugins": plugins})
        return {"engine": self.name, "routes": rows}

    def upgrade(self, model, target, plugins=None, source=None):
        """The start of `model`'s route upgrade: its route exported into `target` (a new or empty folder) with each
        plugin it pins behind the pool's newest version (status), or only the `plugins` named, replaced by that
        version's files. With `source` (another route) the plugins take that route's versions instead: each one it
        pins in other bytes, or the `plugins` named. The route itself is unchanged: the package becomes a new
        candidate in the route's run, and only crit engine add --replace after its checks moves the route. Returns
        what was replaced, from which route."""
        route_id(model)
        report = next((row for row in self.status()["routes"] if row["route"] == model), None)
        if report is None:
            raise ValueError(f"{self.name} has no route {model} (routes: {', '.join(self.route_keys())})")
        behind = {row["plugin"]: row["newest_in"] for row in report["plugins"] if row["state"] == "behind"}
        if source is not None:
            if source == model:
                raise ValueError(f"{model} cannot take its plugins from itself: name another route")
            mine, theirs = plugin_versions(self.route(model)["files"]), plugin_versions(self.route(source)["files"])
            behind = {part: source for part in mine if part in theirs and theirs[part] != mine[part]}
            if plugins:
                for name in plugins:
                    if name in mine and name not in behind:
                        raise ValueError(f"{model}'s route pins the same {name} as {source}" if name in theirs
                                         else f"{source}'s route pins no plugin {name}")
        if plugins:
            pinned = {row["plugin"] for row in report["plugins"]}
            for name in plugins:
                if name not in pinned:
                    raise ValueError(f"{model}'s route pins no plugin {name} (it pins {', '.join(sorted(pinned))})")
                if name not in behind:
                    raise ValueError(f"{model}'s route holds the newest {name} already")
            behind = {name: behind[name] for name in plugins}
        if not behind:
            raise ValueError(f"{model}'s route pins {source}'s version of every plugin they share; nothing to upgrade"
                             if source is not None else
                             f"{model}'s route holds the newest version of every plugin it pins; nothing to upgrade")
        target = self.export(model, target)
        for part, source in sorted(behind.items()):
            old = safe_path(target, part)
            if old.exists():
                remove_tree(old)
            for row in self.route(source)["files"]:
                if plugin_part(row["path"]) == part:
                    destination = safe_path(target, row["path"])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(self.blob(row["sha256"]), destination)
        return {"model": model, "package": str(target), "digest": package_digest(target),
                "replaced": [{"plugin": part, "from": source} for part, source in sorted(behind.items())]}

    def port(self, model, target, gpu):
        """The start of porting `model`'s route to the sibling GPU `gpu`: its portable part exported into `target` (a
        new or empty folder), every file but its per-GPU layer (gpu_layer), with a configuration that names no kernel
        tuning and no decisions record, so it loads on `gpu` with the kernels' default knobs and decides at load. The
        port run (crit run create --onto ENGINE on that GPU) sweeps the kernels, records the decisions again, checks
        and certifies it; crit engine add then keeps it as MODEL[:NAME]#GPU. Returns what was kept and dropped."""
        value = self.route(model)
        if not gpu:
            raise ValueError("A port names the GPU it ports to: --device with a crit eval probe result of it")
        if same_gpu(value.get("gpu") or self.record["gpu"], gpu):
            raise ValueError(f"{model}'s route is kept for {describe_gpu(value.get('gpu') or self.record['gpu'])} "
                             "already: a port goes to another GPU")
        configuration = self.configuration(value)
        dropped = gpu_layer(configuration, value["files"])
        target = Path(target).expanduser().absolute()
        if target.exists() and any(target.iterdir()):
            raise ValueError(f"{target} is not empty; a port is written into a new or empty folder")
        for row in value["files"]:
            if row["path"] in dropped or row["path"] == CONFIGURATION:
                continue
            destination = target / row["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.blob(row["sha256"]), destination)
        portable = {k: v for k, v in configuration.items() if k not in ("kernel_tuning", "decisions")}
        write_json(target / CONFIGURATION, portable)
        becomes = base_key(model) if same_gpu(self.record["gpu"], gpu) else f"{base_key(model)}#{gpu_slug(gpu)}"
        return {"route": model, "becomes": becomes, "from_gpu": value.get("gpu") or self.record["gpu"], "gpu": gpu,
                "package": str(target), "dropped": dropped,
                "configuration_dropped": sorted(set(configuration) - set(portable)),
                "kept": len(value["files"]) - len(dropped)}

    def label(self, model, route=None):
        """A route's label: its own (its candidate's), else the engine's name and the route's model."""
        route = route or self.route(model)
        return route.get("label") or f"{self.name} · {model}"

    @property
    def store_root(self):
        """The store an engine lives in (STORE/OWNER/NAME): the folder its routes' store folders are relative to."""
        return self.folder.parent.parent

    def _in_store(self, checkpoint, drafters, origin):
        """A route's records as a store keeps them: a checkpoint or drafter in the store's models/ named by its store
        folder instead of its path, and an engine of the store the route derives from by OWNER/NAME, so no record of
        the store names an absolute path and a moved store still serves (docs/SERVING.md). What lies outside the
        store keeps its path: it does not move with the store."""
        store = self.store_root.absolute()

        def folder(entry):
            path = Path(entry["path"]).absolute() if entry.get("path") else None
            if path is None or not path.is_relative_to(store / "models"):
                return entry
            return {**{k: v for k, v in entry.items() if k != "path"}, "folder": path.relative_to(store).as_posix()}

        def engine(value):
            path = Path(value).absolute() if isinstance(value, str) and Path(value).is_absolute() else None
            if path is None or not path.is_relative_to(store) or len(path.relative_to(store).parts) != 2:
                return value
            return path.relative_to(store).as_posix()
        if origin and isinstance(origin.get("derived_from"), dict):
            origin = {**origin, "derived_from": {k: engine(v) for k, v in origin["derived_from"].items()}}
        return (folder(checkpoint) if checkpoint else checkpoint,
                [folder(entry) for entry in drafters] if drafters else drafters, origin)

    def serving(self, model):
        """What a server loads for `model`'s route: the route materialised and checked, its checkpoint and drafter
        folders on this machine (a path, or a folder of the store that holds the engine, as crit pull writes them),
        the configuration it loads with (given_drafters) and its limits. crit serve adds what Core says the package
        serves (crit_api.routed.route_spec)."""
        route = self.route(model)
        package = self.materialise(model)
        store = self.store_root

        def where(entry, what):
            found = Path(entry["path"]) if entry.get("path") else safe_path(store, entry["folder"])
            if not found.exists():
                raise ValueError(f"{self.name}'s {what} for {model} is missing at {found}")
            return str(found)
        checkpoint = route.get("checkpoint")
        if not checkpoint:
            raise ValueError(f"{self.name}'s route for {model} names no checkpoint to serve")
        limits = route.get("limits") or {}
        keys(limits, {"kv_tokens", "vram_headroom_bytes", "ram_headroom_bytes"})
        number(limits["kv_tokens"], "the route's context", 2, 1 << 24, integer=True)
        drafters = [where(entry, "drafter") for entry in route.get("drafters") or []]
        return {"route": route, "package": package, "model_path": where(checkpoint, "checkpoint"),
                "model_manifest": checkpoint["files"], "drafters": drafters, "limits": dict(limits),
                "configuration": given_drafters(self.configuration(route), drafters),
                "label": self.label(model, route)}

    def summary(self):
        """engine.json with each route's label, origin, file count and the bytes it pins, and the pool's size."""
        record = self.record
        routes = []
        for model, value in self.routes().items():
            routes.append({"route": model, "model": value["model"], "name": value.get("name"), "digest": value["digest"], "default": model == record["default"],
                           "label": value.get("label"), "files": len(value["files"]),
                           "bytes": sum(row["bytes"] for row in value["files"]),
                           "checkpoint": (value.get("checkpoint") or {}).get("model"),
                           "origin": value["origin"], "added_at": value["added_at"]})
        pool = [path.stat().st_size for path in (self.folder / POOL).glob("*/*")] if (self.folder / POOL).is_dir() else []
        return {"engine": record["name"], "folder": str(self.folder), "gpu": record["gpu"], "default": record["default"],
                "routes": routes, "pool": {"files": len(pool), "bytes": sum(pool)}}


DRAFT_FOLDER = "draft_folder"


def given_drafters(configuration, drafters):
    """The configuration a route loads with: a plugin option draft_folder (the model plugins' companion drafter
    folder) is the route's first drafter download, when it has one. A sealed run's configuration names the folder
    its drafter was read from on the builder's machine (a session folder that may be gone, or hold another drafter,
    by the time the route serves, even on the builder's own machine); the configuration on disk stays the one the
    run measured (card.lock.json's provenance), and the load reads the drafter the route records and verifies."""
    if not drafters:
        return configuration
    options = (configuration.get("plugins") or {}).get("options") or {}
    moved = {plugin: {**values, DRAFT_FOLDER: drafters[0]} for plugin, values in options.items()
             if isinstance(values, dict) and DRAFT_FOLDER in values and values[DRAFT_FOLDER] != drafters[0]}
    if not moved:
        return configuration
    return {**configuration, "plugins": {**configuration["plugins"], "options": {**options, **moved}}}


def describe_gpu(gpu):
    if not gpu:
        return "an unknown GPU"
    return " ".join(str(part) for part in (gpu.get("device"), gpu.get("compute_capability") and
                                           f"(compute capability {gpu['compute_capability']})") if part)
