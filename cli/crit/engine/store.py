"""The engine store: crit-hub engines that `crit pull` installed and engines `crit engine add` grew, each an engine
of routes (crit.engine.routes), which `crit serve --engine OWNER/NAME` serves. The one place that says where an
engine is: crit engine, crit pull, crit bench, crit hub report, crit run create --onto and crit serve all name an
engine as a folder or OWNER/NAME here and open it through EngineStore. Runs stay the builder's record;
installs are the user's.

A store (default PROJECT/engines) holds one folder per engine and the checkpoints the engines run:

    <owner>/<name>/engine.json       the engine: its routes, one per checkpoint, and their digests
    <owner>/<name>/pool/, routes/    its files, stored once, and its routes: each route's files, digest, checkpoint
                                     folder, limits, drafter folders and how it was installed (the card's identity,
                                     the pinned source, the requirements check, the build), as route.json's origin
    <owner>/<name>/card.json         the card as crit pull last read it (from a crit-hub checkout or index.json)
    <owner>/<name>/card.lock.json    its lock: every checkpoint file and each route's provenance
    <owner>/<name>/routes/<model>/logs/build.log   a route's build output
    models/<org>--<repo>@<revision>/ a checkpoint or a drafter download, shared by the engines that run it
    .artifacts/<sha256>/             a prebuilt artifact as downloaded, before it was unpacked into a package

No record of a pulled route holds an absolute path: its checkpoint and drafters are folders of the store, so a store
moved to another folder or machine still serves.
"""
from pathlib import Path
import re

from crit.records import safe_path

ENGINE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
LEGACY_INSTALL = "install.json"   # what an older crit pull wrote beside the one package it installed


def engine_id(value):
    """An installed engine's name, <owner>/<name> as crit-hub names it."""
    if not isinstance(value, str) or not ENGINE.fullmatch(value) or any(p in (".", "..") for p in value.split("/")):
        raise ValueError(f"Name the engine as <owner>/<name>, as crit-hub does (an account, a slash and the engine's name), not {value!r}")
    return value


def checkpoint_folder(repository, revision):
    """A checkpoint's folder in the store, relative to it."""
    return f"models/{repository.replace('/', '--')}@{revision}"


class EngineStore:
    def __init__(self, root):
        self.root = Path(root).expanduser().absolute()
        if self.root.resolve() != self.root:
            raise ValueError("The engine store must not traverse symlinks or reparse points")
        self.root.mkdir(parents=True, exist_ok=True)

    def folder(self, engine):
        return safe_path(self.root, engine_id(engine))

    def locate(self, value):
        """The folder ENGINE names: a folder path (one that exists, or one written as a path), else OWNER/NAME in
        the store."""
        path = Path(value).expanduser()
        if path.is_dir() or path.is_absolute() or value.startswith((".", "~")) or not ENGINE.fullmatch(value):
            return path.absolute()
        return self.folder(value)

    def open(self, value):
        """The engine of routes (crit.engine.routes.Engine) ENGINE names, refused with what to do when there is
        none: an engine an older crit installed (install.json) is pulled again, a missing one is pulled or grown."""
        from .routes import ENGINE_FILE, Engine
        folder = self.locate(value)
        if not (folder / ENGINE_FILE).is_file() and (folder / LEGACY_INSTALL).is_file():
            raise ValueError(legacy(value))
        if not (folder / ENGINE_FILE).is_file():
            if (folder / "configuration.json").is_file():
                raise ValueError(f"{folder} is a plugin package, not an engine: crit engine add ENGINE --package "
                                 f"{folder} makes it a route of one")
            listed = ", ".join(row["engine"] for row in self.list()) or "none"
            raise ValueError(f"{value} is not installed in {self.root} (installed: {listed}); crit pull {value} "
                             "installs a crit-hub engine, crit engine add grows one")
        return Engine(folder)

    def list(self):
        """Every engine in the store: its name, routes and default route; a folder an older crit installed (one
        package beside install.json) says how to install it again."""
        from .routes import ENGINE_FILE, Engine
        rows = []
        for path in sorted({*self.root.glob("*/*/" + ENGINE_FILE), *self.root.glob("*/*/" + LEGACY_INSTALL)}):
            engine = f"{path.parent.parent.name}/{path.parent.name}"
            if path.name == LEGACY_INSTALL and (path.parent / ENGINE_FILE).is_file():
                continue
            if path.name == LEGACY_INSTALL:
                rows.append({"engine": engine, "error": legacy(engine)})
                continue
            try:
                found = Engine(path.parent)
                rows.append({"engine": engine, "name": found.name, "routes": found.route_keys(),
                             "default": found.record["default"]})
            except ValueError as exc:
                rows.append({"engine": engine, "error": str(exc)})
        return rows


def legacy(engine):
    """Why an engine an older crit installed (one package beside install.json) does not serve."""
    return (f"{engine} was installed by a crit from before engines had routes; crit engine migrate {engine} converts "
            "it in place into a one-route engine, downloading nothing (crit pull of it does the same first)")
