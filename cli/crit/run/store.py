"""Single-writer run coordinator; records are data, never executable recipes.

A command that records something goes through RunStore._recording: under the run's lease, only where the one table lets
it start (crit.run.state.COMMANDS), its record written with the event that tells it (crit.run.events). Where a run
stands is computed from those when somebody asks (crit.run.state.RunState), and stored nowhere.
"""
from contextlib import contextmanager
from datetime import timedelta
import functools
import os
import json
from pathlib import Path
import shutil
import tempfile
import uuid

from ..cli import checkout, installed
# The coordinator lease each write takes (crit.lease); named from here as before.
from ..lease import exclusive_lease, lease, lease_owner, read_lease_owner, release_dead_lease  # noqa: F401
from ..records import retry_denied, utc_now, verification_scope
from .records import (
    DEFAULT_EXACTNESS, HEADROOM_REASONS, LINEAGE, SAFETY_WINDOW_MINUTES, STOP_REASONS, WEIGHTS, amendment,
    attempt_path, attempt_process_cap,
    candidate_projection, exactness_setting, quality_mode, quality_terms, user_quality_budget, digest, evidence, file_sha,
    headroom_record, ident,
    inputs, inventory, keys, load_run, now, number, read_json, record,
    request_spec, safe_path, text, timestamp, validate_attempt_reservation, validate_attempt_result,
    validate_spec, verify_inventory, write_json,
)
from . import cost, events, hub, ladder, plans, recon, replay, untested as left_open
from .onto import describe_onto, onto_terms, store_base
from .state import RunState, complete, next_step

ROOT = Path(__file__).resolve().parents[3]
# The folders the repository publishes (its .gitignore allowlist, which a test holds this to) and the ones it keeps
# for retention: no run root lies inside them.
PUBLISHED = ("inference", "kernels", "models", "tests", "docs", "eval", "cli", "api", "mcp", "smoke", ".github")
PROTECTED = PUBLISHED + ("tools", "archive")


def next_id(directory, kind, suffix=""):
    values = []
    for path in directory.glob(kind + "-*" + suffix):
        value = path.name[:-len(suffix)] if suffix else path.name
        ident(value, kind)
        values.append(int(value.split("-")[1]))
    return f"{kind}-{max(values, default=0) + 1:04d}"


def copy_package(source, destination, rows, retained_source, source_rows):
    """Copy a package, hard-linking files whose bytes equal a file of the candidate's retained source (same
    size and sha256), so large shared files such as draft-only weights are stored once. Both trees stay
    inventoried byte for byte; a filesystem without hard links falls back to a copy. Windows keeps directory
    metadata of hard-linked files stale until a file is opened, which verification would read as a change, so
    packages are always copied there."""
    by_digest = {(r["bytes"], r["sha256"]): retained_source / r["path"] for r in source_rows}
    identity = {r["path"]: (r["bytes"], r["sha256"]) for r in rows}

    def copy(src, dst):
        relative = Path(src).relative_to(source).as_posix()
        twin = by_digest.get(identity.get(relative))
        if twin is not None and twin.is_file() and os.name != "nt":
            try:
                os.link(twin, dst)
                return dst
            except OSError:
                pass
        return shutil.copy2(src, dst)
    shutil.copytree(source, destination, copy_function=copy)


@contextmanager
def staging(root, kind):
    """Unpublished bytes live outside candidate inventories, even after abrupt exit."""
    # A source may be the entire work/ directory. Stage beside it, never inside
    # it; callers already reject a source containing the run root itself.
    scratch = Path(tempfile.mkdtemp(dir=root, prefix=f".{kind}-"))
    try:
        yield scratch / kind
    finally:
        # Revalidate the exact scratch path before recursive cleanup.
        path = safe_path(root, scratch.name)
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)


def publish_directory(source, destination):
    """The coordinator lease serializes publication; Windows readers may hold a handle."""
    retry_denied(lambda: source.rename(destination))


def amendments(root, segment_id):
    """The quality-term amendments of the run's segments up to segment_id, in order."""
    return [s["amendment"] for s in (read_json(p) for p in sorted((root / "segments").glob("segment-*.json")))
            if "amendment" in s and s["segment_id"] <= segment_id]


def engine_package(folder, model_path, configuration, what, device_file=None, launchable=True):
    """Refuse `folder` unless it is an engine crit run can serve: an external engine its configuration declares
    (configuration.engine, crit.run.external.check_package; `launchable`: its launch folder must exist, as in a
    package), else a plugin package Core's loader runs (plugin_package)."""
    from .external import check_package, spec_of
    if spec_of(configuration) is not None:
        check_package(folder, configuration, what, launchable)
        return
    plugin_package(folder, model_path, configuration, what, device_file)


def plugin_package(folder, model_path, configuration, what, device_file=None):
    """Refuse `folder` unless it is an engine Core's loader runs: plugins/ and a configuration whose plugins selection
    fills every slot an engine fills, checked without running any of its code (crit_core.engine.check_package),
    against the run's device (its crit eval probe device file, else the machine's)."""
    from crit_core.engine import check_package
    from crit_plugins import PluginError
    probe = read_json(Path(device_file)) if device_file and Path(device_file).is_file() else None
    try:
        check_package(folder, model_path, configuration, probe=probe)
    except PluginError as exc:
        raise ValueError(f"{what} is no engine Core can load: {exc}. An engine is Core plus a plugin selection: "
                         "the package holds plugins/ and configuration.plugins names the plugin of each slot "
                         "(docs/PLUGINS.md)") from None


def _exactness_rank(level):
    """A row exactness level's place on Core's scale (a higher rank keeps more)."""
    from crit_plugins.exactness import rank
    return rank(level)


def _asked_rows(evidence):
    """The exactness an origin engine asked of its rows when a result was measured, for the brief; empty where the
    card's result states none."""
    asked = evidence.get("exactness")
    if not asked:
        return ""
    from crit_plugins.exactness import label
    return f", decode rows {asked['decode']}, prompt rows {asked['prompt']} ({label(asked)})"


def with_exactness(configuration, mode, exactness=DEFAULT_EXACTNESS):
    """A plugin package's configuration with the exactness of its rows stated in full, {"decode": level, "prompt":
    level} (crit_plugins.exactness): the levels the configuration asks (a setting, a level or a level per phase), and
    for a phase it leaves out the level of the run's exactness setting (strict: an exact prompt row, the bits of the
    same token decoded, beside row-exact decode rows; relaxed: repeatable, the floor). So every candidate says the
    level it was built and measured at, and Core holds the engine to it wherever it is served
    (docs/PLUGINS.md#exactness). In a strict run a candidate that asks less than strict is refused, the phase and level
    named; a relaxed run takes any levels. It also states the run's quality mode, whatever it named itself (a run's
    mode is never changed): the plugins' precision options left to choose follow it (docs/PLUGINS.md#precision: in
    speed quantized-projections holds the output head in FP8); the mode asks no level. An external engine's
    configuration, which Core does not load, is left as it is."""
    from .external import spec_of
    if not isinstance(configuration, dict) or spec_of(configuration) is not None:
        return configuration
    from crit_plugins.exactness import SETTING_LEVELS, setting, short_of
    asked = configuration.get("exactness")
    if asked is not None and not isinstance(asked, (str, dict)):
        raise ValueError('configuration.exactness is a setting (strict, relaxed), a level (declared, exact, row-exact, '
                         'repeatable) or {"decode": level, "prompt": level}')
    try:
        levels = setting(asked, exactness)
    except ValueError as exc:
        raise ValueError(f"configuration.exactness: {exc}") from None
    short = short_of(levels, exactness)
    if short:
        floor = SETTING_LEVELS[exactness]
        raise ValueError("configuration.exactness asks " + ", ".join(f"{phase} rows {level}" for phase, level in
                                                                      short.items())
                         + f", below the run's exactness setting {exactness} ("
                         + ", ".join(f"{phase} rows {floor[phase]}" for phase in short) + "): a strict run's "
                         "candidates keep a prompt row the bits of the same token decoded. Ask the strict levels, or "
                         "amend the run to relaxed (crit run ... resume --exactness relaxed --approved-by WHO)")
    return {**configuration, "exactness": levels, "quality_mode": mode}


def with_activations(configuration, plan):
    """A plugin package's configuration asking the prompt activations its build plan declared (the plan's
    prompt_activations, written as the configuration's): Core tells the engine's plugins (an activation option left to
    choose takes them) and refuses an engine that serves others wherever it loads, so a candidate and its plan cannot
    state two. A configuration that states other activations than its plan is refused; a plan that declares none
    leaves the configuration as it is, as does an external engine's."""
    from .external import spec_of
    declared = (plan or {}).get("prompt_activations")
    if declared is None or not isinstance(configuration, dict) or spec_of(configuration) is not None:
        return configuration
    stated = configuration.get("prompt_activations")
    if stated is not None and stated != declared:
        raise ValueError(f"configuration.prompt_activations {json.dumps(stated, sort_keys=True)} differs from what "
                         f"{plan.get('plan_id', 'the plan')} declared ({json.dumps(declared, sort_keys=True)}): leave "
                         "it out (crit writes the plan's) or record a plan that declares what the candidate serves")
    return {**configuration, "prompt_activations": declared}


def with_headroom(configuration, run):
    """A plugin package's configuration naming the run's VRAM headroom (vram_headroom_bytes): the device memory the
    engine's givers leave free at every moment, which Core's loader gives the device (crit_plugins.memory's headroom)
    and the run's device-memory checks read at every step's peak. No plugin option sizes it. A configuration that
    names another headroom is refused; an external engine's is left as it is."""
    from .external import spec_of
    headroom = run["spec"]["hardware_constraints"]["vram_headroom_bytes"]
    if not isinstance(configuration, dict) or spec_of(configuration) is not None:
        return configuration
    stated = configuration.get("vram_headroom_bytes")
    if stated is not None and stated != headroom:
        raise ValueError(f"configuration.vram_headroom_bytes {stated} differs from the run's VRAM headroom "
                         f"({headroom}): leave it out, crit writes the run's")
    found = {**configuration, "vram_headroom_bytes": headroom}
    # Where the run's headroom came from (its request's sources, crit_core.spec), carried into the engine's spec
    source = (run["spec"]["hardware_constraints"].get("sources") or {}).get("vram_headroom_bytes")
    if source:
        found["provenance"] = {**(configuration.get("provenance") or {}), "vram_headroom_bytes": source}
    return found


# What crit completes in a candidate's configuration: the recon's frozen block, the exactness of its rows in full, the
# run's quality mode and VRAM headroom, and the prompt activations its plan declared.
COMPLETED = ("recon", "exactness", "quality_mode", "prompt_activations", "vram_headroom_bytes", "provenance")


def before_completion(supplied, configuration):
    """Whether `supplied` (a configuration.json a candidate's source carries) is the candidate's `configuration` as
    it was written, before crit completed it: equal in every key but COMPLETED."""
    def written(value):
        return {key: item for key, item in value.items() if key not in COMPLETED}
    return isinstance(supplied, dict) and isinstance(configuration, dict) and written(supplied) == written(configuration)


def configuration_text(configuration):
    """A candidate's configuration.json as crit writes it: into a build folder before the recipe's command runs, and
    into a package that supplies none."""
    return json.dumps(configuration, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def run_device_file(run):
    """The crit eval probe device file the run's context was derived from, if any."""
    return ((run["spec"].get("hardware_constraints") or {}).get("context") or {}).get("device_file")


def store_operation(method):
    """A RunStore operation as one verification scope (crit.records.verification_scope): however many of its
    projections read a candidate, it walks and hashes the candidate's retained inventories once, and the next
    operation verifies them again. An operation run inside another (select ends with get) is part of it."""
    @functools.wraps(method)
    def scoped(*args, **kwargs):
        with verification_scope():
            return method(*args, **kwargs)
    return scoped


class RunStore:
    def __init__(self, root, project=ROOT):
        self.project = Path(project).resolve()
        # The crit the run's agent follows, which its agent_request.md names (repository): the project when it is a
        # crit checkout, else the installed crit, when crit runs without a checkout. Its project is then any folder,
        # the one of settings.toml and the default runs/, and its guides are crit's repository at its release.
        crit = None
        if not checkout(self.project) and (crit := installed()) is None:
            raise ValueError("Select a crit repository with --project")
        self.repository = (str(self.project) if crit is None else
                           f"{crit.guides}, the release of the installed crit {crit.version} ({crit.package})")
        requested = Path(root).expanduser().absolute()
        if requested.resolve() != requested or requested.is_symlink():
            raise ValueError("Run root must not traverse symlinks/reparse points")
        self.root = requested.resolve()
        if crit is None and (self.root == self.project or
                             any(self.root.is_relative_to(self.project / name) for name in PROTECTED)):
            raise ValueError("Runs belong outside publication and protected retention")
        if crit is not None and self.root.is_relative_to(crit.package.parent):
            raise ValueError(f"Runs belong outside the folder crit is installed in ({crit.package.parent})")
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, run_id):
        path = safe_path(self.root, ident(run_id, "run"))
        if not path.is_dir():
            raise ValueError("Unknown run")
        return path

    @contextmanager
    def _recording(self, run_id, command=None, **asked):
        """The run as a command that records something finds it (crit.run.state.RunState), under its lease, the events
        added that a writer which ended early left out: never a replay (replay.py), and only where the table lets
        `command` start (RunState.require)."""
        root = self.directory(run_id)
        replay.refuse(root)
        with lease(root):
            complete(root)
            at = RunState(root)
            if command is not None:
                at.require(command, **asked)
            yield at

    @store_operation
    def get(self, run_id):
        """The run as its records say it stands now (crit run ... show): its request, where it is, its candidates with
        what the table lets start on each, and the records that are damaged."""
        at = RunState(self.directory(run_id))
        state, errors = at.view(), list(at.errors)
        if state["stopping_reason"] == "satisfied" and not state["target_satisfied"]:
            errors.append({"file": f"candidates/{state['selected_candidate_id']}",
                           "error": "Selected artifact no longer satisfies this run"})
        brief = safe_path(at.root, f"segments/{at.bounds['segment_id']}/agent_request.md")
        # The run's rung-unreachable state, and what it means for certification (crit.run.ladder).
        ladder_state = {"rung_unreachable": at.standing["rung_unreachable"], "certified": ladder.uncertified(at.root)}
        names = [c["candidate_id"] for c in at.candidates]
        return {"run": at.run, "state": state, "segment": at.bounds, "candidates": at.candidates, "errors": errors,
                "folder": str(at.root), "prompt": brief.read_text(encoding="utf-8"), "ladder": ladder_state,
                "candidate_states": {cid: {"state": at.candidate(cid)["state"], "allowed": at.allowed(cid)}
                                     for cid in names}}

    @store_operation
    def list(self):
        """The store's runs, newest first, each with where it is; one whose records are damaged is in `errors`."""
        items, errors = [], []
        for path in sorted(self.root.glob("run-*/run.json"), reverse=True):
            try:
                at = RunState(self.directory(path.parent.name))
                items.append({"run_id": at.run["run_id"], "created_at": at.run["created_at"],
                              "model_path": at.run["spec"]["model_path"], "phase": at.phase})
            except (ValueError, OSError, KeyError, TypeError, RecursionError) as exc:
                errors.append({"file": path.parent.name, "error": str(exc)})
        return {"runs": items, "errors": errors}

    @staticmethod
    def _bounds(root, run, action, minutes, attempt_limit, candidates=None, amend=None):
        """The record of the segment that opens now."""
        limits = {key: value for key, value in run["spec"]["resource_limits"].items() if key != "candidate_budget"}
        if candidates is None and action == "start":
            candidates = run["spec"]["resource_limits"].get("candidate_budget")
        if candidates is None:
            raise ValueError("Resume requires --candidates: a segment's budget is candidates on the candidate ladder")
        minutes = SAFETY_WINDOW_MINUTES if minutes is None else minutes
        limits |= {"candidate_budget": number(candidates, "Candidate budget", 1, 64, integer=True),
                   "budget_minutes": number(minutes, "Safety window", 1, SAFETY_WINDOW_MINUTES, integer=True)}
        limits["attempt_limit"] = number(attempt_limit, "Attempt limit", 1, 1000, integer=True)
        started = utc_now()
        return record("segment", run["run_id"], segment_id=next_id(root / "segments", "segment", ".json"),
            action=action, started_at=started.isoformat(),
            deadline_at=(started + timedelta(minutes=minutes)).isoformat(), request_sha256=run["request_sha256"],
            limits=limits, dependency_scope="Local construction dependencies; preserve source, notices and exact identities outside publication",
            **({"amendment": amendment(amend)} if amend else {}))

    def _open(self, root, run, bounds):
        """Open the segment `bounds` describes: its brief first, then the record that opens it."""
        folder = root / "segments" / bounds["segment_id"]
        folder.mkdir(exist_ok=True)
        prompt = self.prompt(root, run, bounds)
        for path in (folder, root) if bounds["action"] == "start" else (folder,):
            (path / "agent_request.md").write_text(prompt, encoding="utf-8", newline="\n")
        events.publish(root, f"segments/{bounds['segment_id']}.json", bounds)

    @store_operation
    def create(self, data, origin=None, onto=None):
        """A new run; with `origin`, a crit-hub engine folder the run starts from (hub.describe_engine), whose
        published evidence is kept under captured/origin/; with `onto`, (reference, folder) of an engine of routes
        the run builds onto (crit.run.onto), whose newest route is kept under captured/onto/."""
        if origin is not None or onto is not None:
            if not isinstance(data, dict):
                raise ValueError("A request object is required")
        if origin is not None:
            if "origin_engine" in data:
                raise ValueError("Name the origin engine once: --from-engine or the request's origin_engine")
            data = {**data, "origin_engine": hub.describe_engine(origin)}
        if onto is not None:
            if "onto_engine" in data:
                raise ValueError("Name the engine once: --onto or the request's onto_engine")
            data = {**data, "onto_engine": describe_onto(*onto, data)}
        spec = request_spec(data)
        while True:
            run_id = "run-" + utc_now().strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
            root = self.root / run_id
            try:
                root.mkdir()
                break
            except FileExistsError:
                continue
        with lease(root):
            for name in ("segments", "events", "candidates", "work", "captured"):
                (root / name).mkdir()
            if "origin_engine" in spec:
                spec["origin_engine"] = hub.store_evidence(spec["origin_engine"], root)
                validate_spec(spec)
            if "onto_engine" in spec:
                spec["onto_engine"] = store_base(spec["onto_engine"], root)
                validate_spec(spec)
            run = record("run", run_id, created_at=now(), spec=spec, request_sha256=digest(spec))
            self._open(root, run, self._bounds(root, run, "start", spec["resource_limits"]["budget_minutes"],
                                               spec["resource_limits"]["attempt_limit"]))
            events.publish(root, "run.json", run)   # last: a run is there once its first segment is
        return self.get(run_id)

    @store_operation
    def resume(self, run_id, minutes=None, attempt_limit=64, external_cleanup_confirmed=False, candidates=None, amend=None):
        """amend: {quality_budget?, exactness?, speculative_match?, approved_by} changes the run's quality terms from
        this segment on."""
        if type(external_cleanup_confirmed) is not bool:
            raise ValueError("External cleanup confirmation requires a boolean")
        with self._recording(run_id, "resume", agent_stopped=external_cleanup_confirmed) as at:
            bounds = self._bounds(at.root, at.run, "resume", minutes, attempt_limit, candidates, amend)
            events.append(at.root, "segment_closed", detail={
                "cleanup": "settled", "external_user_confirmation": external_cleanup_confirmed,
                "previous_segment_id": at.bounds["segment_id"]})
            self._open(at.root, at.run, bounds)
        return self.get(run_id)

    @store_operation
    def freeze_inputs(self, run_id, data):
        with self._recording(run_id, "resolve") as at:
            root, run = at.root, at.run
            keys(data, {"hardware_manifest", "environment_manifest", "case_manifests"})
            if set(data["case_manifests"]) != {c["case_id"] for c in run["spec"]["cases"]}:
                raise ValueError("Case identities differ from request")
            for case_rows in data["case_manifests"].values():
                if not isinstance(case_rows, list) or not case_rows:
                    raise ValueError("Case requires captured input file identities")
                for row in case_rows:
                    keys(row, {"path", "bytes", "sha256"})
                    path = evidence(root, {"path": row["path"], "sha256": row["sha256"]})
                    if not row["path"].startswith("captured/") or path.stat().st_size != row["bytes"]:
                        raise ValueError("Inputs must reference exact retained captured bytes")
            for key in ("hardware_manifest", "environment_manifest"):
                if not isinstance(data[key], dict) or not data[key]:
                    raise ValueError(key + " must be a nonempty object")
            # A captured chat request must render to its workload's prompt tokens as candidates will serve it.
            frozen, _ = recon.load(root, run)
            if frozen is not None:
                from .measure import check_case_prompts
                check_case_prompts(root, run, data["case_manifests"], frozen["template_variables"])
            model = Path(run["spec"]["model_path"])
            model_rows = inventory(model) if model.is_dir() else [{"path": model.name, "bytes": model.stat().st_size, "sha256": file_sha(model)}]
            if not model_rows:
                raise ValueError("Model locator contains no files")
            if "origin_engine" in run["spec"]:
                # Is this the exact checkpoint the origin engine was measured on? Recorded, never required.
                data = {**data, "origin_checkpoint": hub.checkpoint_match(run["spec"]["origin_engine"], model_rows)}
            value = record("run_inputs", run_id, created_at=now(), request_sha256=run["request_sha256"], model_manifest=model_rows, **data)
            value["manifest_sha256"] = digest(value)
            return events.publish(root, "inputs.json", value)

    @staticmethod
    def _publish(at, relative, value):
        """Write a candidate's record with its event, once the candidate's records add up with it."""
        candidate_projection(at.root, at.run, value["candidate_id"], {relative: value})
        return events.publish(at.root, relative, value)

    @store_operation
    def candidate(self, run_id, source, proposal):
        with self._recording(run_id, "candidate") as at:
            root, run, bounds = at.root, at.run, at.bounds
            resolved = inputs(root, run)
            keys(proposal, {"label", "rationale", "strategy", "configuration", "store_decisions"},
                 {"parent_candidate_id", "origin_candidate_id", "weights", "lineage", "plan_id", "lever_fates"})
            if "weights" in proposal and proposal["weights"] not in WEIGHTS:
                raise ValueError("weights requires as_stored or transformed")
            if "lineage" in proposal:
                if proposal["lineage"] != LINEAGE:
                    raise ValueError(f"lineage is {LINEAGE}: the candidate is the origin engine's source as imported")
                if "origin_engine" not in run["spec"]:
                    raise ValueError(f"lineage {LINEAGE} needs a run created with --from-engine")
            if run["spec"]["correctness"].get("weights_policy") == "as_stored" and "weights" not in proposal:
                raise ValueError("This run requires weights used as stored: declare weights as_stored or transformed")
            if "plan_id" not in proposal:
                raise ValueError("Every candidate has a plan: record it with crit run ... plan --record plan.json after "
                                 "the parent's Eval (or seal) and before any code, and name its plan_id in the proposal")
            if "parent_candidate_id" not in proposal:   # the plan names the parent: a proposal need not repeat it
                proposal = {**proposal,
                            "parent_candidate_id": plans.load(root, run, proposal["plan_id"])["parent_candidate_id"]}
            plan = plans.check_link(root, run, proposal["plan_id"], proposal["parent_candidate_id"])
            plans.check_fates(plan, proposal.get("lever_fates", {}))
            source = Path(source).absolute()
            if root.is_relative_to(source):
                raise ValueError("Source folder must not contain its run")
            rows = inventory(source)
            if not rows:
                raise ValueError("Candidate needs complete retained source")
            # The model recon's sampling, chat template and stop tokens are frozen into every candidate.
            frozen, recon_ref = recon.load(root, run)
            configuration, extensions = proposal["configuration"], proposal.get("extensions", {})
            if frozen is not None:
                if not isinstance(configuration, dict) or configuration.get("recon", frozen) != frozen:
                    raise ValueError(f"configuration.recon differs from {recon.RECON_JSON}; change its frozen block, with "
                                     f"the reason in {recon.RECON_MD}, before the candidate")
                configuration, extensions = {**configuration, "recon": frozen}, {**extensions, "recon": recon_ref}
            # The exactness of the engine's rows, stated in full: what the configuration asks, and the run's
            # exactness setting's level for a phase it leaves out; below a strict run's setting it is refused.
            configuration = with_exactness(configuration, quality_mode(run["spec"]["correctness"]),
                                           exactness_setting(run["spec"]["correctness"],
                                                             amendments(root, bounds["segment_id"])))
            # The prompt activations the plan declared, which Core holds the engine to wherever it loads.
            configuration = with_activations(configuration, plan)
            # The run's VRAM headroom, which the device keeps free at every moment of the engine's steps.
            configuration = with_headroom(configuration, run)
            engine_package(source, run["spec"]["model_path"], configuration, "The candidate's source",
                           run_device_file(run), launchable=False)
            plans.check_engine(plan, configuration)
            # The engine as its plugins answer for it before any load (their resolve()), at the context its serve
            # checks load it at: a selection they refuse, and a plan budgeting another KV than the engine's, are
            # refused here, not after a build and a load.
            plans.check_kv(plan, source, run["spec"]["model_path"], configuration,
                           run["spec"]["hardware_constraints"]["kv_tokens"], run_device_file(run))
            # Its prompt step projected from the parent's records (crit.run.projection): a step no budget shortens
            # past this host's GPU watchdog is refused here, not by a lost GPU in the serve check.
            from crit_core.machine import step_time_limit
            from . import projection
            projection.check(root, proposal.get("parent_candidate_id"), configuration,
                             run["spec"]["hardware_constraints"]["kv_tokens"],
                             run["spec"]["hardware_constraints"]["vram_headroom_bytes"], step_time_limit())
            candidate_id = next_id(root / "candidates", "candidate")
            folder = root / "candidates" / candidate_id
            # Validate complete staged records and source before publishing the candidate ID.
            source_manifest = record("source_manifest", run_id, candidate_id=candidate_id, files=rows)
            value = record("candidate", run_id, candidate_id=candidate_id, segment_id=bounds["segment_id"], ordinal=int(candidate_id.split("-")[1]),
                parent_candidate_id=proposal.get("parent_candidate_id"), origin_candidate_id=proposal.get("origin_candidate_id"), created_at=now(),
                **{k: proposal[k] for k in ("label", "rationale", "strategy", "store_decisions")}, configuration=configuration,
                **({"weights": proposal["weights"]} if "weights" in proposal else {}),
                **({"lineage": proposal["lineage"]} if "lineage" in proposal else {}),
                **({"plan_id": proposal["plan_id"]} if "plan_id" in proposal else {}),
                **({"lever_fates": proposal["lever_fates"]} if "lever_fates" in proposal else {}),
                extensions=extensions, source_manifest_sha256=digest(source_manifest), inputs_manifest_sha256=resolved["manifest_sha256"], request_sha256=run["request_sha256"])
            with staging(root, "candidate") as staged:
                staged.mkdir()
                shutil.copytree(source, staged / "source")
                write_json(staged / "source.manifest.json", source_manifest, immutable=True)
                write_json(staged / "candidate.json", value, immutable=True)
                candidate_projection(root, run, candidate_id, candidate_root=staged)
                publish_directory(staged, folder)
            # The agent may have prepared the candidate's work folder before creating it.
            (root / "work" / candidate_id).mkdir(exist_ok=True)
            events.note(root, f"candidates/{candidate_id}/candidate.json", value)
        return value

    @store_operation
    def plan(self, run_id, data, check=False):
        """Record a candidate plan (plans.py): checked against the parent's newest Eval, which it freezes, with the
        priorities crit computes. Never changed afterwards; a revision is a new plan that supersedes it. check: run
        the same checks and return the record crit would store, writing nothing (the only plan command a replay
        takes; there the parent's Eval status is the one the replay rendered again)."""
        if check:
            at = RunState(self.directory(run_id))
            if isinstance(data, dict) and data.get("retroactive") is True and replay.is_replay(at.root):
                raise ValueError("A replay decides the next plan before any code: its plan is never retroactive, so "
                                 "leave retroactive out")
            with lease(at.root):
                value = plans.build(at.root, at.run, at.bounds, data, replay.status_for(at.root))
            return {"checked": True, "recorded": False, **value}
        with self._recording(run_id, "plan") as at:
            root, run, bounds = at.root, at.run, at.bounds
            value = plans.build(root, run, bounds, data)
            # The same request recorded again while the first is still open (plan --record run twice: no candidate
            # built from it yet) is the plan already recorded, not a new one.
            def asked(plan):   # what a plan's payload asked (its own fields, not crit's)
                return digest({key: plan[key] for key in plans.FIELDS | plans.OPTIONAL if key in plan})
            for summary in at.plans:
                if (summary["segment_id"] == bounds["segment_id"] and summary["superseded_by"] is None
                        and summary["candidate_id"] is None
                        and asked(plans.load(root, run, summary["plan_id"])) == asked(value)):
                    raise ValueError(f"This plan is recorded already, as {summary['plan_id']}: build from it, or record "
                                     f"a revision that supersedes it (supersedes {summary['plan_id']})")
            plan_id = next_id(safe_path(root, "plans"), "plan")
            return events.publish(root, f"plans/{plan_id}/plan.json", record("plan", run_id, plan_id=plan_id, **value))

    @store_operation
    def plan_draft(self, run_id, path):
        """crit run ... plan --draft: write the next plan's skeleton to `path` (refusing to overwrite a file) and
        return it with the facts crit computes for it (plans.draft)."""
        at = RunState(self.directory(run_id))
        with lease(at.root):
            value = plans.draft(at.root, at.run, at.bounds)
        return self._drafted(path, "plan", value)

    @store_operation
    def next(self, run_id):
        """crit run ... next: the run's one next step (crit.run.state)."""
        return next_step(self, run_id)

    @store_operation
    def rung_unreachable(self, run_id, candidate_id, scope, reason):
        """Record that Eval refused to measure the run's model when crit run ... eval asked it to measure the
        candidate (`scope`: its rung's Eval): the run's rung-unreachable state (crit.run.ladder.unreachable). The
        first refusal stands; a later one returns it."""
        with self._recording(run_id) as at:
            if at.standing["rung_unreachable"] is None:
                events.append(at.root, "rung_unreachable", ident(candidate_id, "candidate"),
                              {"reason": text(str(reason)[:4000], "Eval's refusal", 4000), "scope": scope})
            return ladder.unreachable(at.root)

    @store_operation
    def rung_reachable(self, run_id, candidate_id):
        """Withdraw Eval's recorded refusal when crit run ... eval finds Eval can measure the run's model again and it
        stands no candidate on the ladder (crit.run.ladder.unused_unreachable): it was the environment's, fixed since.
        Returns the refusal, or None where it stays (or there is none)."""
        with self._recording(run_id) as at:
            if not ladder.unused_unreachable(at.root):
                return None
            found = at.standing["rung_unreachable"]
            events.append(at.root, "rung_reachable", candidate_id,
                          {"reason": found["reason"], "recorded_at": found["recorded_at"]})
            return found

    @store_operation
    def plan_outcome(self, run_id, candidate_id, attempt_id):
        """After a retained Eval attempt of a candidate created from a plan: the plan's forecast next to what Eval
        measured, at plans/PLAN_ID/outcomes/ATTEMPT.json. None when the candidate has no plan."""
        with self._recording(run_id) as at:
            root, run = at.root, at.run
            candidate = read_json(safe_path(root, f"candidates/{ident(candidate_id, 'candidate')}/candidate.json"))
            if candidate.get("plan_id") is None:
                return None
            plan = plans.load(root, run, candidate["plan_id"])
            result = safe_path(root, f"candidates/{candidate_id}/eval/{ident(attempt_id, 'attempt')}.json")
            reference = {"path": result.relative_to(root).as_posix(), "sha256": file_sha(result)}
            value = plans.outcome(run, plan, candidate_id, attempt_id, reference, plans.read_status(result),
                                  candidate.get("lever_fates"))
            return events.publish(root, f"plans/{plan['plan_id']}/outcomes/{attempt_id}.json", value)

    @store_operation
    def recon(self, run_id, force=False, drafters=(), data=None):
        with self._recording(run_id) as at:
            value = recon.write(at.root, at.run, force, drafters, data)
            events.append(at.root, "model_recon", reference=recon.RECON_JSON)
        return value

    @store_operation
    def recon_compare(self, run_id, other):
        """What another checkpoint changes for an engine built for this run's model (recon.compare_with_run)."""
        root = self.directory(run_id)
        return recon.compare_with_run(root, load_run(root), Path(other).expanduser().resolve())

    @store_operation
    def recon_copy_acceptance(self, run_id, records, column_cost):
        """mtp-decode's copy drafts replayed on recorded replies (copy_acceptance.run_copy_acceptance)."""
        from .copy_acceptance import run_copy_acceptance
        root = self.directory(run_id)
        return run_copy_acceptance(root, load_run(root), Path(records).expanduser().resolve(), column_cost)

    @store_operation
    def package(self, run_id, candidate_id, source, recipe):
        with self._recording(run_id, "package", candidate=ident(candidate_id, "candidate")) as at:
            root, run = at.root, at.run
            folder = safe_path(root, f"candidates/{candidate_id}")
            candidate = read_json(folder / "candidate.json")
            keys(recipe, {"build"})
            source = Path(source).absolute()
            if root.is_relative_to(source):
                raise ValueError("Package folder must not contain its run")
            rows = inventory(source)
            if any(r["path"] == "manifest.json" for r in rows):
                raise ValueError("Package input must not contain coordinator manifest.json")
            engine_package(source, run["spec"]["model_path"], candidate["configuration"], "The package",
                           run_device_file(run))
            # The package carries the candidate's configuration so exports and launches
            # can read it; a supplied copy must be exactly that configuration.
            supplied = source / "configuration.json"
            # A source that carries the configuration as it was written, before crit completed it (the candidate's
            # retained source, which crit run next packages where nothing is built): the package carries the
            # completed one in its place, as crit run build's folder does.
            own = supplied.is_file() and before_completion(read_json(supplied), candidate["configuration"])
            if supplied.is_file() and not own and read_json(supplied) != candidate["configuration"]:
                held = read_json(supplied)
                differs = sorted(key for key in set(held) | set(candidate["configuration"])
                                 if held.get(key) != candidate["configuration"].get(key)) if isinstance(held, dict) else []
                raise ValueError("Package configuration.json differs from the candidate configuration"
                                 + (f" in {', '.join(differs)}" if differs else "") + ": the package carries "
                                 "candidate.json's configuration, which crit completed with the recon's frozen block "
                                 "and the exactness of its rows, or no configuration.json (crit then writes it). "
                                 "Leave the file out of the package (crit run ... build --drop configuration.json "
                                 "for a file the build made or changed), or write the candidate's into it")
            destination = safe_path(folder, "package")
            manifest_path = safe_path(folder, "package/manifest.json")
            with staging(root, "package") as staged:
                copy_package(source, staged, rows, folder / "source", read_json(folder / "source.manifest.json")["files"])
                verify_inventory(staged, rows)
                if not supplied.is_file() or own:
                    (staged / "configuration.json").unlink(missing_ok=True)   # a copy may share the source's bytes
                    (staged / "configuration.json").write_bytes(
                        configuration_text(candidate["configuration"]).encode("utf-8"))
                    rows = inventory(staged)
                value = record("package_manifest", run_id, candidate_id=candidate_id, source_manifest_sha256=candidate["source_manifest_sha256"],
                    configuration_sha256=digest(candidate["configuration"]), files=rows, **recipe)
                candidate_projection(root, run, candidate_id,
                    {manifest_path.relative_to(root).as_posix(): value}, package_root=staged)
                if destination.exists():
                    if not manifest_path.exists() or read_json(manifest_path) != value:
                        raise ValueError("Package already exists with different or incomplete contents; retain it and use a new candidate")
                    # An identical retry replaces no published bytes.
                    candidate_projection(root, run, candidate_id)
                else:
                    write_json(staged / "manifest.json", value, immutable=True)
                    publish_directory(staged, destination)
            events.note(root, manifest_path.relative_to(root).as_posix(), value)
        return value

    @store_operation
    def append(self, run_id, candidate_id, kind, data):
        if kind not in {"check", "benchmark"}:
            raise ValueError("Append requires check or benchmark")
        with self._recording(run_id, "record", candidate=ident(candidate_id, "candidate")) as at:
            root = at.root
            candidate = read_json(safe_path(root, f"candidates/{candidate_id}/candidate.json"))
            directory = root / "candidates" / candidate_id / ("checks" if kind == "check" else "benchmarks")
            if kind == "benchmark" and isinstance(data, dict) and not data.get("checks"):
                data = {**data, "checks": self._case_checks(root, candidate_id, data.get("case_id"), data.get("package_sha256"))}
            record_id = next_id(directory, kind, ".json")
            value = record(kind, run_id, candidate_id=candidate_id, segment_id=candidate["segment_id"], **{kind + "_id": record_id}, **data)
            return self._publish(at, f"candidates/{candidate_id}/{directory.name}/{record_id}.json", value)

    @staticmethod
    def _case_checks(root, candidate_id, case_id, package_sha256):
        """A benchmark that cites no checks binds the case's latest check per gate for its package: the checks
        recorded before it, so publication order no longer decides whether it can qualify."""
        latest = {}
        for path in sorted((root / "candidates" / candidate_id / "checks").glob("check-*.json")):
            check = read_json(path)
            if check.get("case_id") == case_id and check.get("package_sha256") == package_sha256:
                latest[check.get("gate")] = path
        return [{"path": path.relative_to(root).as_posix(), "sha256": file_sha(path)} for path in sorted(latest.values())]

    @store_operation
    def reserve(self, run_id, candidate_id, operation, seconds=None):
        with self._recording(run_id) as at:
            root, run, bounds = at.root, at.run, at.bounds
            cap = attempt_process_cap(bounds, candidate_id, operation)
            at.require(operation, candidate=candidate_id)
            limit = at.remaining if cap is None else cap
            seconds = limit if seconds is None else number(seconds, "Process deadline", .001, max(.001, limit))
            owner = f"candidates/{candidate_id}" if candidate_id else f"segments/{bounds['segment_id']}"
            attempt_id = next_id(safe_path(root, owner + "/attempts"), "attempt")
            reserved = utc_now()
            package_path = safe_path(root, owner + "/package/manifest.json")
            value = record("attempt_reservation", run_id, segment_id=bounds["segment_id"], candidate_id=candidate_id, attempt_id=attempt_id,
                operation=operation, reserved_at=reserved.isoformat(), deadline_at=min(reserved + timedelta(seconds=seconds), timestamp(bounds["deadline_at"], "deadline")).isoformat(),
                inputs_manifest_sha256=inputs(root, run)["manifest_sha256"] if candidate_id else None,
                package_sha256=digest(read_json(package_path)) if package_path.exists() else None, cost={"unit": "attempt", "amount": 1})
            relative = attempt_path(value) + "/reservation.json"
            try:
                if candidate_id:
                    return self._publish(at, relative, value)
                validate_attempt_reservation(root, run, value, bounds=bounds)
                return events.publish(root, relative, value)
            except BaseException:
                self._retract(root, relative)
                raise

    @store_operation
    def eval_started(self, run_id, reservation, journal, resumes=None):
        """The run's event for an Eval attempt that starts measuring: its reservation, the journal it writes and the
        earlier attempt's journal it resumes (crit run ... eval --resume)."""
        with self._recording(run_id) as at:
            resumed = None if resumes is None else {"path": Path(resumes).relative_to(at.root).as_posix(),
                                                    "sha256": file_sha(Path(resumes))}
            events.append(at.root, "eval_resumed" if resumed else "eval_started", reservation["candidate_id"],
                          {"attempt_id": reservation["attempt_id"],
                           "journal": Path(journal).relative_to(at.root).as_posix(), "resumes": resumed},
                          attempt_path(reservation) + "/reservation.json")

    @staticmethod
    def _retract(root, relative):
        """Remove a reservation whose event could not be written: no process was started for it. With its event it was
        observable, so it stays, as one does that cannot be removed: for the operator to settle."""
        path = safe_path(root, relative)
        try:
            if path.exists() and all(events.subject(event) != relative for event in events.read(root)):
                path.chmod(0o600)
                path.unlink()
                path.parent.rmdir()
        except (OSError, ValueError):
            pass

    @store_operation
    def settle(self, run_id, reservation, data):
        """Record how an attempt ended. One that ended without proof that its processes were gone (cleanup_settled
        false) is settled again once they are, with the same outcome: its result stays as it is and cleanup.json adds
        the proof."""
        with self._recording(run_id, "record", candidate=reservation["candidate_id"]) as at:
            folder = attempt_path(reservation)
            if read_json(safe_path(at.root, f"{folder}/reservation.json")) != reservation:
                raise ValueError("Reservation changed")
            keys(data, {"outcome", "ended_at", "exit_code", "cleanup_settled", "logs", "failure"})
            owner = {key: reservation[key] for key in ("segment_id", "candidate_id", "attempt_id")}
            relative, value = f"{folder}/result.json", record("attempt_result", run_id, **owner, **data)
            settled = safe_path(at.root, relative)
            if settled.is_file() and not read_json(settled)["cleanup_settled"]:
                if data["cleanup_settled"] is not True or data["outcome"] != read_json(settled)["outcome"]:
                    raise ValueError(f"{folder} is settled as {read_json(settled)['outcome']}: settling it again only "
                                     "says that its processes are gone (the same outcome, cleanup_settled true)")
                relative = f"{folder}/cleanup.json"
                if safe_path(at.root, relative).is_file():
                    return read_json(safe_path(at.root, relative))
                value = record("attempt_cleanup", run_id, **owner, settled_at=now())
            if reservation["candidate_id"]:
                return self._publish(at, relative, value)
            validate_attempt_reservation(at.root, at.run, reservation)
            if value["record_kind"] == "attempt_result":
                validate_attempt_result(at.root, run_id, reservation, value)
            return events.publish(at.root, relative, value)

    @store_operation
    def seal(self, run_id, candidate_id, lifecycle, failure=None):
        """Close a candidate: its outcome, then the seal, which lists every file it holds. A seal that ended between
        the two, or before the seal's event, is finished by the same command (`failure` may then be left out);
        nothing sealed is written again."""
        with self._recording(run_id) as at:
            folder = f"candidates/{ident(candidate_id, 'candidate')}"
            outcome = safe_path(at.root, f"{folder}/outcome.json")
            if outcome.exists():
                closed = read_json(outcome)
                if lifecycle != closed["lifecycle"] or digest(failure) not in {digest(None), digest(closed["failure"])}:
                    raise ValueError("Candidate outcome already exists with different lifecycle/failure")
            else:
                at.require("seal", candidate=candidate_id, lifecycle=lifecycle)
                self._publish(at, f"{folder}/outcome.json", record(
                    "candidate_outcome", run_id, candidate_id=candidate_id, lifecycle=lifecycle, failure=failure,
                    closed_at=now()))
            seal = safe_path(at.root, f"{folder}/seal.json")
            if seal.exists():
                damage = next((e["error"] for e in at.errors if e["file"] == folder), None)
                if damage:
                    raise ValueError("Cannot retry an invalid seal: " + damage)
                return read_json(seal)
            value = record("candidate_seal", run_id, candidate_id=candidate_id, sealed_at=now(),
                           files=inventory(seal.parent))
            # A killed writer can leave its temporary hard link behind. Keep it
            # outside the inventory that this very record seals.
            return events.publish(at.root, f"{folder}/seal.json", value, temporary_directory=safe_path(at.root, "work"))

    @store_operation
    def select(self, run_id, candidate_id):
        with self._recording(run_id, "select", candidate=candidate_id) as at:
            events.append(at.root, "candidate_selected", candidate_id)
        return self.get(run_id)

    def stop_draft(self, run_id, path):
        """crit run ... stop --draft: write the stop record's skeleton to `path` (refusing to overwrite a file) and
        return it with the defaults nothing tested and what limits the speed (untested.draft)."""
        at = RunState(self.directory(run_id))
        with lease(at.root):
            value = left_open.draft(at.root, at.standing["selected_candidate_id"])
        return self._drafted(path, "stop", value)

    @staticmethod
    def _drafted(path, kind, value):
        path = Path(path)
        if path.exists():
            raise ValueError(f"{path} exists: {kind} --draft writes a new skeleton, so name another file")
        path.write_text(json.dumps(value[kind], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"written": str(path), **value}

    @store_operation
    def stop(self, run_id, reason, critique=None, opportunities=None, cleanup="external", message="", headroom=None,
             untested=None):
        if reason not in STOP_REASONS or cleanup not in {"external", "settled", "unresolved"}:
            raise ValueError("Invalid stopping reason or cleanup state")
        headroom = headroom_record(headroom, reason)
        if reason in {"satisfied", "search_exhausted", "blocked", "budget_exhausted"}:
            text(critique, "Whole-engine critique", 16000)
        if opportunities is not None and not isinstance(opportunities, list):
            raise ValueError("Opportunities require ranked structured entries")
        with self._recording(run_id, "stop", reason=reason) as at:
            root = at.root
            newest = plans.newest_eval(root) if reason in HEADROOM_REASONS else None
            if newest is not None and "context_decode" in plans.extract(plans.read_status(newest))["kpis"]:
                missing = [kpi for kpi in plans.CONTEXT if kpi not in {row["kpi"] for row in headroom["kpis"]}]
                if missing:
                    raise ValueError(f"{reason} requires an account of {', '.join(missing)}: the newest Eval "
                                     f"({newest.relative_to(root).as_posix()}) measured the long-context curve")
            # What the build leaves open, as crit finds it: a finished build answers for its untested defaults.
            left = left_open.defaults(root, at.standing["selected_candidate_id"]) if critique else None
            if reason in left_open.FINISHED:
                untested = left_open.check(left, untested)
            events.append(root, "run_stopped", detail={"reason": reason, "cleanup": cleanup, "critique": critique,
                                                       "opportunities": opportunities or [], "headroom": headroom,
                                                       "message": message, "left_open": {
                                                           **left, "untested": untested or {},
                                                           "limits": left_open.limits(root)} if left else None})
            # What the run's engines kept to load sooner (served.Served's cache: an expert store of tens of gigabytes)
            # goes with the run's last segment; a resumed run's first load builds it again.
            shutil.rmtree(root / ".plugin-cache", ignore_errors=True)
            # What the run learned about crit, from its records as they stand at its end (crit.runs.backlog).
            from crit.runs.backlog import settle
            settle(root, run_id)
        return self.get(run_id)

    @store_operation
    def feedback(self, run_id, summary, slot=None, plugin=None, kernel=None, check=None):
        """crit run ... feedback: the agent's item about crit (kind toolkit), appended to feedback.jsonl."""
        with self._recording(run_id) as at:
            from crit.runs.backlog import toolkit
            return toolkit(at.root, run_id, summary, slot=slot, plugin=plugin, kernel=kernel, check=check)

    @store_operation
    def cost(self, run_id, transcripts, agent=None, prices=None, until=None, idle=None):
        """Write cost.json: the run's wall and active time, agent tokens and API price per candidate (cost.py)."""
        with self._recording(run_id) as at:
            return cost.write(at.root, at.run, at.candidates, transcripts, agent, prices, until, idle)

    @store_operation
    def recover(self, run_id):
        """Release the lease of a writer that has exited (crit.lease) and add the events it left out, if any."""
        root = self.directory(run_id)
        with lease(root, recover=True):
            if not replay.is_replay(root):
                complete(root)
        return self.get(run_id)

    def prompt(self, root, run, bounds):
        """The run's brief (agent_request.md): this run's facts and the user's terms only. How to build an engine is
        AGENTS.md's, and the order of the steps is crit run ... next's, so the brief repeats neither."""
        correctness = run["spec"]["correctness"]
        # The segment opens with its record, so its own amendment is still in `bounds` alone.
        amended = [*amendments(root, bounds["segment_id"]), *([bounds["amendment"]] if "amendment" in bounds else [])]
        quality_budget, exactness, match = quality_terms(correctness, amended)
        user_budget = user_quality_budget(correctness, amended)
        mode = quality_mode(correctness)
        from crit_plugins.exactness import PHASES, setting
        levels = setting(None, exactness)
        policy = correctness.get("weights_policy")
        capacity = run["spec"]["hardware_constraints"]["kv_tokens"]
        basis = run["spec"]["hardware_constraints"].get("context")
        context = (f"Eval's max context for this model on {basis.get('device') or 'the probed device'} "
                   f"({basis.get('bound')} bound)" if basis else "set by the request")
        sampling = run["spec"].get("eval_sampling")
        targets = run["spec"]["objectives"]["targets"]
        base = f'crit run --project "{self.project}" --root "{self.root}" --id {run["run_id"]}'
        terms = [
            f"- Model: {run['spec']['model_path']}",
            f"- Quality mode {mode} (the run's; never change it): " + (
                "a budget that keeps the output close to the checkpoint's, so measure every precision change (activation "
                "quantization, a lower-precision KV cache or head) against it" if mode == "preserve" else
                "a budget that only keeps out a broken engine: the stored format's activations, FP8 or 4-bit KV, an FP8 "
                "head and, where the weights policy allows, re-encoded weights are the starting arithmetic") + "; the mode "
            "sets precision and the drift budget, never the exactness (docs/RUN_RECORDS.md#quality-modes).",
            f"- Quality budget: PPL ratio ≤ {quality_budget['ppl_ratio_max']}, mean KLD ≤ "
            f"{quality_budget['kld_mean_max']}, p99 KLD ≤ {quality_budget['kld_p99_max']} against Eval's reference; "
            f"exactness {exactness}; speculative match {match}" + (
                f"; these terms amend the request (approved by {amended[-1]['approved_by']})" if amended else "") +
            f". Spend it on speed. crit run ... eval applies it; pass --quality-mode {mode}"
            + (f" --quality-budget '{json.dumps(user_budget)}'" if user_budget else "") +
            f" --exactness {exactness} --speculative-match {match} to the crit eval commands you run yourself" + (
                "" if user_budget else " (no --quality-budget: Eval applies the mode's limits, and the checkpoint's "
                "stored allowance where it has one)") + ".",
            f"- Exactness {exactness} (the run's setting, apart from the quality mode; configuration.exactness): a "
            f"candidate that sets none asks decode rows {levels['decode']} and prompt rows {levels['prompt']}, " + (
                "so each prompt row has the bits of the same token decoded (the same sum order and the same operands) "
                "and every plugin takes its exact path; crit smoke and Eval hold decoding against prefilling, a "
                "prefix against its prompt, the prompt cache, the request history and concurrency without a "
                "tolerance, so a stale state or a race fails hard. A candidate that asks less is refused; a faster "
                "arithmetic order (a chunked recurrence, FP8 prompt operands over a 4-bit decode) needs the run "
                "amended to relaxed, approved" if exactness == "strict" else
                "the floor: every plugin left to choose takes its fastest way (the arithmetic order other engines "
                "use), and the checks a level no longer promises are judged by the drift budget; real faults (KV, "
                "positions, masking) fail as in strict. Ask a higher level for a phase (\"prompt\": \"exact\") where "
                "you want those checks exact") +
            ". crit writes the levels into the candidate's configuration, the engine's facts state what each plugin "
            "keeps and the setting it keeps, and Core refuses an engine that keeps less than it asks "
            "(docs/PLUGINS.md#exactness).",
            "- Precision (configuration.quality_mode, which crit writes into every candidate): load the output head "
            "with role head and write no precision option of your own. quantized-projections' head and trunk options "
            "(the head; every other target matrix stored in 16 bits), left on auto, " + (
                "keep them as stored in this mode, as the KV pages, the MTP layer and the experts' arithmetic stay; "
                "set one lower only with the drift measured inside the budget"
                if mode == "preserve" else
                ("hold the head in NVFP4 and the trunk in FP8 in this mode with exactness relaxed (the head's "
                 "4-bit weights half the bytes FP8 reads every decode step, W8A8 prompt rows for the trunk)"
                 if exactness == "relaxed" else
                 "hold them in FP8 in this mode (half the bytes every decode step reads of them, W8A8 prompt rows)") +
                ", and the KV pages (fp8:row without static scales), the MTP layer (NVFP4, fp8:row pages) and the "
                "experts (stored activations on their own tensor cores) follow the mode too" + (
                    "; set head and trunk to stored here, because re-encoding them transforms target weights and "
                    "this run's weights policy is as_stored" if policy == "as_stored" else
                    "; a 4-bit trunk or KV are levers to measure" if exactness == "relaxed" else
                    "; 4-bit dense weights or KV are levers to measure")) +
            ". Count each matrix in the memory plan at the bytes it is held in (docs/PLUGINS.md#precision).",
            f"- Context: every candidate serves {capacity:,} tokens of prompt plus output, {context}. Pass --context "
            f"{capacity} to the crit eval commands you run yourself.",
            "- Weights policy: " + ({"as_stored": "the target weights are used as stored; declare weights in every "
                                                  "proposal",
                                     "transformable": "the engine may re-encode the stored 16-bit target weights as "
                                                      "it loads them (declare weights transformed and "
                                                      "configuration.re_encoding)"}.get(policy, "none stated")) + ".",
            "- Eval sampling: " + (f"the user's override {sampling['settings']} (approved by {sampling['approved_by']}); "
                                   "prepare Eval data with crit eval prepare --sampling and exactly these settings"
                                   if sampling else "the model's own (recon.md's Eval sampling section)") + ".",
        ]
        if targets:
            terms.append("- Targets: " + ", ".join(f"{key} {value}" for key, value in targets.items()
                                                   if key != "extensions") + ".")
        origin = run["spec"].get("origin_engine")
        origin_line = ""
        if origin:
            source = origin["source"]
            where = f"{source['repository']} at commit {source['revision']}" + (
                f", folder {source['path']}" if source["path"] else "")
            other = sorted({e["quality_mode"] for e in origin["evidence"]} - {mode})
            evidence = ", ".join(f"{e['path']} ({e['measured_with']}, {e['gpu']}, {e['model']}, quality mode "
                                 f"{e['quality_mode']}{_asked_rows(e)})" for e in origin["evidence"]) or "none published"
            lower = sorted({f"{phase} rows {e['exactness'][phase]}" for e in origin["evidence"] if e.get("exactness")
                            for phase in PHASES
                            if _exactness_rank(e["exactness"][phase]) < _exactness_rank(levels[phase])})
            origin_line = (
                f"\nOrigin engine: this run starts from the crit-hub engine {origin['engine']} ({origin['title']}), source "
                f"{where}. Make it the first candidate as imported (\"lineage\": \"{LINEAGE}\" in the proposal): its "
                f"small Eval is the run's baseline. Its published results: {evidence}"
                + (f". Results judged in quality mode {' and '.join(other)} are not judged in this run's, {mode}: their "
                   "numbers do not compare with this run's Evals" if other else "")
                + (f". It was measured asking {' and '.join(lower)}, below the {levels['decode']} decode rows and "
                   f"{levels['prompt']} prompt rows of this run's exactness setting {exactness}: a candidate asking "
                   "its level is refused, so import it at the setting's levels, or have the run amended to relaxed "
                   "(approved) to keep its own" if lower else "")
                + ". resolve records whether this run's model is the exact checkpoint it was measured on; when not, "
                "recon --compare says what candidate 1 must absorb.\n")
        onto_line = onto_terms(run, root, self.root)
        budget = bounds["limits"].get("candidate_budget")
        budget_line = (f"candidate budget: {budget} candidates on the candidate ladder (docs/RUN_RECORDS.md#the-candidate-ladder); "
                       f"safety window until {bounds['deadline_at']} UTC" if budget is not None else
                       f"hard deadline UTC: {bounds['deadline_at']} (a time budget, from an earlier crit release)")
        return f"""# crit run {run['run_id']}

Build the best engine you can for this run's model and machine. Follow AGENTS.md in the repository below.
After every step run

    {base} next

which reads the run's records and names the one next step and its command. crit refuses a step out of order with
what to do instead.

Repository: {self.repository}
Run folder: {root}
Immutable request: run.json ({run['request_sha256']})
Segment: {bounds['segment_id']}; {budget_line}; attempt cap {bounds['limits']['attempt_limit']}.

The user's terms (never change them; only the user amends them):
{chr(10).join(terms)}
{origin_line}{onto_line}
Hand-off serve command, with the recommended candidate:

    crit serve --workspace "{self.root}" --run {run['run_id']} --candidate CANDIDATE_ID --project "{self.project}"
"""
