"""Installed engines: crit-hub engines that `crit pull` built and installed, which `crit serve --engine OWNER/NAME`
serves. Runs stay the builder's record; installs are the user's.

A store (default PROJECT/engines) holds one folder per engine and the checkpoints the engines run:

    <owner>/<name>/install.json      what was installed: the card's identity, the pinned source, the checkpoint, the
                                     package's digest, the limits it serves at and the requirements check
    <owner>/<name>/card.json         the card as crit pull read it (from a crit-hub checkout or index.json)
    <owner>/<name>/card.lock.json    its lock: every checkpoint file and the sealed run's provenance
    <owner>/<name>/package/          the engine's source as built, with manifest.json (its files, launch, capabilities)
    <owner>/<name>/logs/build.log    the build's output
    models/<org>--<repo>@<revision>/ a checkpoint or a drafter download, shared by the engines that run it
    .artifacts/<sha256>/             a prebuilt artifact as downloaded, before it was unpacked into a package

No record holds an absolute path: every location is relative to the store, so a store moved to another folder or
machine still serves.
"""
from pathlib import Path
import re

from crit.records import digest, keys, number, read_json, safe_path, text, verify_inventory

DRAFT_FOLDER = "draft_folder"


def given_drafters(configuration, drafters):
    """The configuration an installed engine loads with: a plugin option draft_folder (the model plugins' companion
    drafter folder) that names no folder on this machine is the engine's first drafter download, when the card has
    one. A sealed run's configuration names the folder its drafter was read from on the builder's machine; the
    configuration on disk stays the one the run measured (card.lock.json's provenance), only the engine's load
    reads the folder crit pull fetched."""
    if not drafters:
        return configuration
    options = (configuration.get("plugins") or {}).get("options") or {}
    moved = {plugin: {**values, DRAFT_FOLDER: drafters[0]} for plugin, values in options.items()
             if isinstance(values, dict) and DRAFT_FOLDER in values
             and not (values[DRAFT_FOLDER] and Path(str(values[DRAFT_FOLDER])).expanduser().is_dir())}
    if not moved:
        return configuration
    return {**configuration, "plugins": {**configuration["plugins"], "options": {**options, **moved}}}


ENGINE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
INSTALL = "install.json"
MANIFEST = "manifest.json"
# An engine exported from crit is a plugin package (crit-engines <name>/engine/): its plugins and the configuration
# whose selection names them, which Core's loader assembles (crit_core.engine).
PLUGINS = "plugins"


def engine_id(value):
    """An installed engine's name, <owner>/<name> as crit-hub names it."""
    if not isinstance(value, str) or not ENGINE.fullmatch(value) or any(p in (".", "..") for p in value.split("/")):
        raise ValueError(f"Name the engine as <owner>/<name>, as crit-hub does (an account, a slash and the engine's name), not {value!r}")
    return value


def checkpoint_folder(repository, revision):
    """A checkpoint's folder in the store, relative to it."""
    return f"models/{repository.replace('/', '--')}@{revision}"


class InstallStore:
    def __init__(self, root):
        self.root = Path(root).expanduser().absolute()
        if self.root.resolve() != self.root:
            raise ValueError("The engine store must not traverse symlinks or reparse points")
        self.root.mkdir(parents=True, exist_ok=True)

    def folder(self, engine):
        return safe_path(self.root, engine_id(engine))

    def get(self, engine):
        """The engine's install record."""
        path = self.folder(engine) / INSTALL
        if not path.is_file():
            installed = ", ".join(row["engine"] for row in self.list()) or "none"
            raise ValueError(f"{engine} is not installed in {self.root} (installed: {installed}); crit pull {engine} "
                             "installs it")
        value = read_json(path)
        keys(value, {"schema_version", "record_kind", "engine", "title", "installed_at", "card", "source", "checkpoint",
                     "package", "limits", "requirements", "build"}, {"crit_version", "downloads"})
        if value["schema_version"] != 1 or value["record_kind"] != "engine_install" or value["engine"] != engine:
            raise ValueError(f"{path} is not {engine}'s install record")
        return value

    def list(self):
        """Every installed engine: its name, title, checkpoint and when it was installed."""
        rows = []
        for path in sorted(self.root.glob("*/*/" + INSTALL)):
            engine = f"{path.parent.parent.name}/{path.parent.name}"
            try:
                value = read_json(path)
                rows.append({"engine": engine, "title": value.get("title"), "installed_at": value.get("installed_at"),
                             "checkpoint": (value.get("checkpoint") or {}).get("model")})
            except ValueError as exc:
                rows.append({"engine": engine, "error": str(exc)})
        return rows

    def spec(self, engine):
        """What crit serve loads: the engine's verified package, its checkpoint and the limits it was installed at,
        in the form a run's sealed candidate takes (crit_api.engine.ServedEngine._verify)."""
        install = self.get(engine)
        folder = self.folder(engine)
        package = safe_path(folder, "package")
        manifest = read_json(package / MANIFEST)
        if "launch" in manifest:
            raise ValueError(f"{engine} was installed as an engine with an adapter of its own, which crit no longer "
                             f"runs: an engine is a plugin package now; crit pull {engine} --force installs it again "
                             "once its crit-hub source is one")
        keys(manifest, {"schema_version", "record_kind", "engine", "files", "build", "configuration_sha256"})
        if digest(manifest) != install["package"]["sha256"]:
            raise ValueError(f"{engine}'s package manifest is not the one it was installed with; crit pull it again")
        verify_inventory(package, manifest["files"], exclude={MANIFEST})
        configuration = read_json(package / "configuration.json")
        if digest(configuration) != manifest["configuration_sha256"]:
            raise ValueError(f"{engine}'s configuration.json changed since it was installed")
        checkpoint = install["checkpoint"]
        model = safe_path(self.root, checkpoint["folder"])
        if not model.is_dir():
            raise ValueError(f"{engine}'s checkpoint {checkpoint['repository']}@{checkpoint['revision']} is missing "
                             f"from {self.root / 'models'}; crit pull {engine} fetches it again")
        lock = read_json(folder / "card.lock.json")
        rows = lock["checkpoints"][checkpoint["model"]]["files"]
        if digest(rows) != checkpoint["files_sha256"]:
            raise ValueError(f"{engine}'s card.lock.json is not the one it was installed with")
        limits = install["limits"]
        keys(limits, {"kv_tokens", "vram_headroom_bytes", "ram_headroom_bytes"})
        number(limits["kv_tokens"], "installed context", 2, 1 << 24, integer=True)
        drafters = []
        for download in install.get("downloads") or []:
            drafter = safe_path(self.root, download["folder"])
            if not drafter.is_dir():
                raise ValueError(f"{engine}'s drafter {download['repository']} is missing from {self.root / 'models'}; "
                                 f"crit pull {engine} --force fetches it again")
            drafters.append(str(drafter))
        configuration = given_drafters(configuration, drafters)
        return dict(run_id="installed", candidate_id=engine, selector=engine, package_sha256=digest(manifest),
                    package_path=str(package), model_path=str(model), model_manifest=rows, configuration=configuration,
                    limits=dict(limits),
                    drafters=drafters, label=text(install["title"], "engine title", 400))
