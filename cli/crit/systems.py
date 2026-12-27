"""crit's first-class systems: each the one owner of one job, with one interface and one place where new parts go in.

systems.toml beside this module is the list. docs/SYSTEMS.md is written from it (page), tests/test_systems.py holds
crit's source to it (bypasses), and `crit run serve --check` reports by the same rules what the plugins an engine
carries do themselves (of_engine). Standard library only, and importable by path: CI's lint job has nothing else.
"""
import functools
import json
from pathlib import Path, PurePosixPath
import re
import tomllib
from typing import NamedTuple

LIST = Path(__file__).with_name("systems.toml")
FILE_KINDS = {"python": (".py",), "native": (".cpp", ".cc", ".h", ".hpp", ".cu", ".cuh")}
SKIP = {"case-studies", "__pycache__", ".git", "build", "node_modules"}
# What an entry says, in the order docs/SYSTEMS.md says it.
TOLD = {"owns": "Owns", "interface": "Interface", "new_parts": "New parts go in", "bypass": "Counts as a bypass"}


class Rule(NamedTuple):
    """One way past a system: the pattern a source file shows it by, and where it is looked for."""
    what: str          # what the code does itself
    use: str           # the call of the interface to use instead
    pattern: str
    files: tuple       # globs of repository paths
    aside: tuple       # folder names not read (tests)
    kinds: tuple       # of FILE_KINDS
    home: tuple        # the files that are the system itself: globs
    planted: tuple     # code the rule must find
    fine: tuple        # code it must not

    def covers(self, path):
        """Whether the rule reads the file at repository path `path`."""
        name = PurePosixPath(path)
        return (name.suffix in {s for kind in self.kinds for s in FILE_KINDS[kind]}
                and not (SKIP | set(self.aside)) & set(name.parts[:-1])
                and _matches(self.files, path) and not _matches(self.home, path))

    def hits(self, source):
        """The lines of `source` where the pattern stands."""
        return [source.count("\n", 0, hit.start()) + 1 for hit in re.finditer(self.pattern, source, re.M)]


class Exempt(NamedTuple):
    """A file that goes around a system today."""
    path: str
    reason: str
    hits: int   # the lines that do: one more fails, one fewer has to be lowered here


class System(NamedTuple):
    id: str
    name: str
    owns: str
    interface: str
    new_parts: str
    bypass: str
    rules: tuple
    exceptions: tuple
    held_by: dict   # {a test or module that enforces it too: what it checks}


@functools.cache
def _glob(pattern):
    parts = re.split(r"(\*\*/|\*\*|\*)", pattern)
    return re.compile("".join({"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*"}.get(p, re.escape(p)) for p in parts))


def _matches(globs, path):
    return any(_glob(pattern).fullmatch(path) for pattern in globs)


@functools.cache
def systems():
    """The list, in its order."""
    found = []
    for data in tomllib.loads(LIST.read_text(encoding="utf-8"))["system"]:
        rules = tuple(Rule(r["what"], r["use"], r["pattern"].strip("\n"), tuple(r.get("files", data.get("files", ()))),
                           tuple(r.get("aside", data.get("aside", ("tests", "testing")))),
                           tuple(r.get("kinds", ("python",))), tuple(r.get("home", ())), tuple(r["planted"]),
                           tuple(r.get("fine", ()))) for r in data.get("rule", ()))
        found.append(System(data["id"], data["name"], *(" ".join(data[key].split()) for key in TOLD), rules,
                            tuple(Exempt(e["path"], e["reason"], e["hits"]) for e in data.get("exception", ())),
                            data.get("held_by", {})))
    return tuple(found)


def message(system, rule, path, line):
    """What a finding says: where, what, whose job it is, the call to use and where a missing part goes."""
    return (f"{path}:{line} {rule.what}: {system.name} owns it ({system.interface}). Use {rule.use}. If it cannot do "
            f"what you need, extend it: new parts go in {system.new_parts} (docs/SYSTEMS.md#{system.id})")


def bypasses(path, source, only=None):
    """[(system, rule, line)] where the file at repository path `path` goes around a system of the list (`only`: that
    one), the exceptions' files included."""
    return [(system, rule, line) for system in systems() if only in (None, system.id)
            for rule in system.rules if rule.covers(path) for line in rule.hits(source)]


def source_files(root):
    """(repository path, file) of every source file under a rule's folders."""
    tops = sorted({glob.split("/")[0] for system in systems() for rule in system.rules for glob in rule.files})
    suffixes = {s for kind in FILE_KINDS.values() for s in kind}
    for top in tops:
        for file in sorted((Path(root) / top).rglob("*")):
            if file.suffix in suffixes and file.is_file():
                yield file.relative_to(root).as_posix(), file


def check(root):
    """{"problems": what goes around a system of the list in crit's source at `root`, each a message(); "stale": the
    exceptions that say more than their file does, "read": the files read}."""
    found, read, problems, stale = {}, 0, [], []
    for path, file in source_files(root):
        read += 1
        for system, rule, line in bypasses(path, file.read_text(encoding="utf-8", errors="replace")):
            found.setdefault((system.id, path), []).append(message(system, rule, path, line))
    allowed = {(system.id, e.path): e for system in systems() for e in system.exceptions}
    for key, hits in found.items():
        may = allowed[key].hits if key in allowed else 0
        if len(hits) > may:
            problems += [hit + (f" [its exception allows {may}, the file has {len(hits)}]" if may else "") for hit in hits]
    for (system, path), entry in allowed.items():
        have = len(found.get((system, path), ()))
        if have < entry.hits:
            stale.append(f"{path} goes around {system} {have} times, its exception says {entry.hits}: "
                         + ("lower it" if have else "remove it") + " in cli/crit/systems.toml")
    return {"problems": problems, "stale": stale, "read": read}


# ------------------------------------------------------------------------------------------------- an engine's plugins

def _library_path(folder, plugin, file):
    """The repository path a file of an engine's plugin has in crit's library: the same rules then read it. A model
    plugin's is under models/, every other's under inference/techniques."""
    try:
        provides = json.loads((plugin / "plugin.json").read_text(encoding="utf-8")).get("provides", ())
    except (OSError, ValueError):   # a source folder without its manifest (plugins/_sources): placed by its category
        provides = ()
    model = "model" in provides or "models" in plugin.relative_to(folder).parts[:-1]
    top = "models/core" if model else "inference/techniques/engine"
    return f"{top}/{plugin.name}/{file.relative_to(plugin).as_posix()}"


def _plugin_folders(plugins):
    """The plugin folders under an engine's plugins folder: each with a plugin.json, and each library plugin whose code
    another one takes (plugins/_sources/CATEGORY/ID)."""
    found = [file.parent for file in plugins.rglob("plugin.json")]
    found += [folder for folder in plugins.glob("_sources/*/*") if folder.is_dir() and folder not in found]
    return sorted(folder for folder in found if not any(outer in folder.parents for outer in found))


def _at_home(rule, name, path):
    """Whether `path`, from the folder of the plugin `name` on, is one of the rule's home files (the system itself)."""
    homes = (glob.split("/") for glob in rule.home)
    return any(name in parts and _matches(("/".join(parts[parts.index(name):]),), path) for parts in homes)


def of_engine(package):
    """What the plugins an engine package carries do beside crit's systems: {"plugins": the folders read, "findings":
    [{"system", "file", "line", "what", "use"}]}. The list's own exceptions and a system's own files, library files the
    engine carries copies of, are left out. A report: an engine's plugins are its own, and none is refused for it."""
    package = Path(package)
    folder = package / "plugins"
    plugins, findings = _plugin_folders(folder) if folder.is_dir() else [], []
    for plugin in plugins:
        for file in sorted(plugin.rglob("*")):
            if not file.is_file() or file.suffix not in {s for kind in FILE_KINDS.values() for s in kind}:
                continue
            path = _library_path(folder, plugin, file)
            own = "/" + "/".join((plugin.name, *file.relative_to(plugin).parts))
            for system, rule, line in bypasses(path, file.read_text(encoding="utf-8", errors="replace")):
                if not (any(("/" + e.path).endswith(own) for e in system.exceptions)
                        or _at_home(rule, plugin.name, own[1:])):
                    findings.append({"system": system.name, "file": file.relative_to(package).as_posix(), "line": line,
                                     "what": rule.what, "use": rule.use})
    return {"plugins": [plugin.relative_to(package).as_posix() for plugin in plugins], "findings": findings}


# ------------------------------------------------------------------------------------------------------------- the page

HEAD = """# First-class systems

<!-- Written from cli/crit/systems.toml by `python tests/test_systems.py --write`; edit the list, not this page. -->

Each system here is the one way crit does its job: one owner, one interface, one place where new parts go in, and a
rule that fails when code goes around it ([tests/test_systems.py](../tests/test_systems.py)). Read this page before
changing crit.

1. **Use it.** Where a system covers what you touch, go through its interface.
2. **Extend it for everyone.** If it cannot do what you need, add that to the system itself, with its test and its
   entry in the same commit. Never add a second path beside it.
3. **Exceptions only shrink.** A new one, or a higher count on one that stands, needs the maintainer's yes.
4. **A system joins the list only when it is finished**: the old path deleted, and a planted bypass failing its rule.

Where nothing is listed yet a small fix is fine: name it in your report, it shows where the next system is needed.
The list is [cli/crit/systems.toml](../cli/crit/systems.toml). `crit run serve --check` reads an engine's own plugins by
the same rules and reports what it finds ([serving check](RUN_RECORDS.md#serving-check)).
"""


def page():
    """docs/SYSTEMS.md's text."""
    text = [HEAD, "| System | Interface |\n| --- | --- |\n"
            + "".join(f"| [{s.name}](#{s.id}) | {s.interface} |\n" for s in systems())]
    for system in systems():
        # the anchor is the id, whatever the heading's words are
        lines = [f'<a id="{system.id}"></a>\n\n## {system.name}\n']
        lines += [f"- **{label}:** {getattr(system, key)}" for key, label in TOLD.items()]
        held = ["[tests/test_systems.py](../tests/test_systems.py): code that "
                + "; ".join(dict.fromkeys(rule.what for rule in system.rules))] if system.rules else []
        held += [f"[{path}](../{path}): {what}" for path, what in system.held_by.items()]
        lines += ["- **Held by:**"] + [f"  - {item}" for item in held]
        if system.exceptions:
            lines += ["- **Exceptions:**"] + [f"  - `{e.path}` ({e.hits}): {e.reason}" for e in system.exceptions]
        else:
            lines += ["- **Exceptions:** none"]
        text.append("\n".join(lines) + "\n")
    return "\n".join(text)
