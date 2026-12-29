"""A candidate's package carries what its plugins time at load: crit run records it while it packages.

An engine without a decisions record (crit_plugins.decisions) times its choices when it loads, and its first load,
which builds kernels and stores, times them on a slower engine than every later one: two loads of one package then
choose differently, and crit run serve --check fails decisions_alike. A sealed package takes no record afterwards. So
crit run package and build make the record first (`crit plugins decisions`, at the run's context), where the package
has none that answers for it: none at all, one made before a file or an option changed, one timed on a cold load, or
one without the contexts the run's checks open the engine at.

It loads the engine on the run's device, in a process of its own. An engine that does not load is packaged without a
record, and says so: the serve check finds out why.
"""
from datetime import timedelta
from pathlib import Path
import shutil
import sys

from ..records import utc_now
from .records import read_json, safe_path

SECONDS = 3600   # the most the loads may take; an expert store packed for the first time takes minutes


def answers(folder, configuration, context):
    """Whether the plugin package in `folder` holds a decisions record that every load of it replays, packaged with
    `configuration`, at `context` and at the lower one the run's checks reopen it at."""
    from crit.decisions import contexts_of
    from crit_core.engine import DECISIONS_FILE, measured_configuration
    from crit_plugins import decisions
    path = folder / (configuration.get("decisions") or DECISIONS_FILE)
    # The candidate's configuration, which the package will carry, not one the folder holds as it was written
    if not path.is_file() or decisions.recorded_engine(path) != decisions.engine_identity(
            folder, measured_configuration(configuration)):
        return False
    for rows in decisions.read(path).values():
        if any((row["conditions"] or {}).get("first_load", True) for row in rows):
            return False
        held = {row["key"]["context"] for row in rows if "context" in row["key"]}
        if held and not held >= set(contexts_of(context)):
            return False
    return True


def wanted(root, candidate_id, folder):
    """Whether the candidate's package in `folder` lacks a record it should carry: not an engine crit's Core does not
    load, and not one whose configuration asks for none ("decisions": null)."""
    from .external import spec_of
    configuration = read_json(safe_path(root, f"candidates/{candidate_id}/candidate.json"))["configuration"]
    if (not (folder / "plugins").is_dir() or spec_of(configuration) is not None
            or configuration.get("decisions", "") is None):
        return False
    limits = read_json(root / "run.json")["spec"]["hardware_constraints"]
    return not answers(folder, configuration, limits["kv_tokens"])


def record(store, run_id, candidate_id, folder, log):
    """Record the decisions of the candidate's package laid out in `folder`, in place. Returns whether it holds a
    record that answers for it."""
    from crit_core.engine import PLUGIN_CACHE
    from .build import _run
    from .store import configuration_text
    root = store.directory(run_id)
    run = read_json(root / "run.json")
    configuration = read_json(safe_path(root, f"candidates/{candidate_id}/candidate.json"))["configuration"]
    limits, model = run["spec"]["hardware_constraints"], run["spec"]["model_path"]
    carried = folder / "configuration.json"
    carried.unlink(missing_ok=True)   # a copy may share its bytes with the source
    carried.write_bytes(configuration_text(configuration).encode("utf-8"))
    output = folder.with_name(folder.name + ".decisions.log")
    log("crit run: recording what the engine's plugins time at load (crit plugins decisions), which loads it on the "
        "device")
    _, failure, _, _ = _run(
        [sys.executable, "-m", "crit.cli", "plugins", "decisions", str(folder), "--model", str(model), "--context",
         str(limits["kv_tokens"])], folder, output, (utc_now() + timedelta(seconds=SECONDS)).isoformat(),
        {PLUGIN_CACHE: str(root / ".plugin-cache")})
    carried.write_bytes(configuration_text(configuration).encode("utf-8"))   # as sealed: it names no new file
    for cache in sorted(folder.rglob("__pycache__"), reverse=True):
        shutil.rmtree(cache)
    if failure is None and answers(folder, configuration, limits["kv_tokens"]):
        return True
    tail = output.read_text(encoding="utf-8", errors="replace").splitlines()[-3:] if output.is_file() else []
    log(f"crit run: no decisions recorded ({failure or 'the record does not answer for the package'}; "
        f"{output.relative_to(root).as_posix()}): each load times them, and two may choose differently"
        + "".join("\n  " + line for line in tail))
    return False


def package(store, run_id, candidate_id, source, recipe, log=None, decisions=True):
    """crit run package: RunStore.package of `source`, its decisions recorded first where they are not (`decisions`
    False leaves that out). The record is made in a copy under work/packages, never in `source`."""
    log = log or (lambda message: print(message, file=sys.stderr, flush=True))
    root, source = store.directory(run_id), Path(source).absolute()
    candidate = safe_path(root, f"candidates/{candidate_id}")
    # What store.package refuses, it says itself: a candidate that is not there or is packaged, a source without one
    if (not decisions or (candidate / "package").exists() or not (candidate / "candidate.json").is_file()
            or not source.is_dir() or not wanted(root, candidate_id, source)):
        return store.package(run_id, candidate_id, source, recipe)
    folder = safe_path(root, f"work/packages/{candidate_id}")
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("__pycache__"))
    recorded = record(store, run_id, candidate_id, folder, log)
    return store.package(run_id, candidate_id, folder if recorded else source, recipe)
