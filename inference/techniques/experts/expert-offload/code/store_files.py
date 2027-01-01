"""Where expert-offload keeps a store file between loads, and what names it: the checkpoint, the experts' geometry and
the code that makes the bytes."""
import hashlib
import json
from pathlib import Path

from crit_plugins.prepared import File

from .decide import GIB

# Files of a package's plugins that make a bundle what it is (the model plugin's reading of the checkpoint, the experts
# plugins' packing): a store in the host's cache is keyed by them.
CODE_SUFFIXES = (".py", ".json", ".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hpp")
# Filesystems a store file is not kept on unasked: every miss would read it over a network or a VM's file bridge.
REMOTE_FILESYSTEMS = ("9p", "drvfs", "nfs", "nfs4", "cifs", "smb3", "fuse.sshfs", "virtiofs")
# The slots whose plugins' code makes an expert store's bytes: the model plugin reads the checkpoint's experts and
# hands them to load(), the expert source holds them, the experts plugin packs them.
PACKING_SLOTS = ("model", "expert_source", "experts")


def packing_folders(plugins, configuration):
    """The folders of code under `plugins` (a package's plugins folder) that make an expert store's bytes: the
    PACKING_SLOTS plugins the configuration's selection names and, through their plugin.json sources, every folder
    of code they import (another plugin's folder with its own sources too), resolved, in order. None where the
    selection does not name a plugin of each of those slots, or one of them is not in the package."""
    use = ((configuration or {}).get("plugins") or {}).get("use") or {}
    wanted = [use.get(slot) for slot in PACKING_SLOTS]
    if not all(isinstance(name, str) and name for name in wanted):
        return None
    found = {}
    for manifest in sorted(Path(plugins).rglob("plugin.json")):
        if "__pycache__" in manifest.parts:
            continue
        try:
            name = json.loads(manifest.read_text(encoding="utf-8")).get("id")
        except (OSError, ValueError):
            continue
        found.setdefault(name, manifest.parent.resolve())
    if not all(name in found for name in wanted):
        return None
    folders, todo = [], [found[name] for name in wanted]
    while todo:
        folder = todo.pop(0)
        if folder in folders:
            continue
        folders.append(folder)
        try:
            sources = json.loads((folder / "plugin.json").read_text(encoding="utf-8")).get("sources") or {}
        except (OSError, ValueError):
            sources = {}
        todo += [(folder / relative).resolve() for relative in sources.values() if isinstance(relative, str)]
    return folders


def _filesystem(folder):
    """The type of the filesystem `folder` is on, from /proc/mounts (its longest mount point); None where that
    cannot be read (not Linux)."""
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    folder, best = Path(folder).resolve(), (-1, None)
    for line in mounts:
        fields = line.split()
        if len(fields) >= 3 and (folder == Path(fields[1]) or Path(fields[1]) in folder.parents):
            best = max(best, (len(fields[1]), fields[2]))
    return best[1]


def code_digest(context):
    """A digest of the code that makes the store's bytes (CODE_SUFFIXES): the package's plugins in the slots
    PACKING_SLOTS (the model plugin that reads the experts, the expert source, the experts plugin) and every
    folder of code they take as sources, their tests apart. A store another model plugin read or another
    experts plugin packed is another store; a candidate that changes only other plugins (a sampler, a graphs
    plugin) reopens it. Where the selection does not name those plugins, every plugin's code. Empty outside a
    package."""
    package = getattr(context, "package", None)
    plugins = Path(package).resolve() / "plugins" if package is not None else None
    if plugins is None or not plugins.is_dir():
        return ""
    folders = packing_folders(plugins, (getattr(context, "configuration", None) or {}))
    digest = hashlib.sha256()
    for folder in folders or [plugins]:
        for path in sorted(p for p in folder.rglob("*") if p.suffix in CODE_SUFFIXES and p.is_file()
                           and "__pycache__" not in p.parts
                           and (not folders or "tests" not in p.relative_to(folder).parts)):
            digest.update(path.relative_to(plugins).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def keep_at(path, nbytes):
    """(whether, why): whether the store is kept at `path` in the host's cache. Files a build left unfinished (no
    index) are removed first. A store already there is reopened; a new one is written only where the folder is on a local
    disk and the machine's plugin cache ledger (crit_plugins.prepared.File) makes room for it: under its cap, with
    its floor of free space left, the least recently used stores of any run removed first. That ledger alone
    retires a checkpoint's other stores (built by other plugin code or in another layout): two candidates whose
    model plugins differ each reopen their own, where removing the other at every load rebuilt both from the
    checkpoint by turns. Otherwise the store is built in host memory, as without a cache, and the reason says
    why."""
    folder = path.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for other in sorted(folder.glob("experts-*.bin")):
            index = Path(str(other) + ".json")
            if other != path and not index.is_file():   # a build that did not finish
                File(other).drop()
        store = File(path, [Path(str(path) + ".json")])
        if store.held():
            return True, f"reopened from the host's cache ({path}) where it is complete"
        kind = _filesystem(folder)
        if kind in REMOTE_FILESYSTEMS:
            return False, (f"built in host memory at every load: the host's cache ({folder}) is on a "
                           f"{kind} filesystem; name a folder on a local disk with store_dir")
        admitted, reason = store.room(nbytes)
        if not admitted:
            return False, f"built in host memory at every load: {reason}"
    except OSError as error:
        return False, f"built in host memory at every load: the host's cache is not usable ({error})"
    return True, f"kept in the host's cache ({path}, {nbytes / GIB:.1f} GiB): later loads reopen it"


def check_named(path, want, nbytes, tier=""):
    """A store_path names a complete store file of this checkpoint and layout: it is opened as it is, never
    rebuilt (a store that does not match is refused, not overwritten). want: the index such a store has; nbytes: its
    file's size; tier: why this load keeps its experts where it does (a store laid out for the other of host memory and
    disk is refused with it)."""
    index = Path(str(path) + ".json")
    try:
        found = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"store_path {path} has no readable index ({index.name}): build the store with store_dir")
    if found != want or path.stat().st_size != nbytes:
        differ = sorted(k for k in set(found) | set(want) if found.get(k) != want.get(k))
        if differ == ["pitch"]:
            here, there = ("disk", "ram") if "pitch" in want else ("ram", "disk")
            raise ValueError(f"store_path {path} is laid out for the tier {there}, and this load keeps its experts on "
                             f"the tier {here} ({tier}): set the option tier to {there}, or build a store for {here} "
                             "with store_dir")
        if differ == ["packed"]:
            raise ValueError(f"store_path {path} is laid out as an earlier crit kept it, each expert in the largest "
                             "layer's room: build the store again with store_dir")
        raise ValueError(f"store_path {path} holds another store (index differs in {', '.join(differ) or 'size'}): "
                         "it is opened only as it is, never rebuilt")
