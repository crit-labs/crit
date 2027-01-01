"""Where a run stands, what each of its commands may do there, and the one next step (crit run ... next).

RunState reads a run's records, each once: the segment its events leave it in (crit.run.events), what that segment has
left, and each candidate, which is in exactly one of CANDIDATE_STATES (docs/RUN_RECORDS.md#the-candidate-ladder):

| State | Means |
| --- | --- |
| created | source retained, no build yet |
| build_failed | its newest build attempt failed |
| packaged | built and packaged |
| check_failed | its newest serve --check failed |
| serve_checked | serve --check passed |
| eval_stopped | its newest Eval attempt stopped before the end |
| evaluated | a completed Eval |
| running | an attempt is running |
| closing | its outcome is recorded and its seal is not: a seal that ended early |
| sealed | closed with a lifecycle: the run plans from it |

COMMANDS is the one table of what a command asks of the run before it writes: conditions that each give None or the
reason why not. RunStore takes every command through it (RunState.require), `show` lists what it lets start on each
candidate (RunState.allowed), and next_step() goes through what the run could do in the order it should (_steps) and
names the first step the table lets start. So no step is named that its command then refuses: where a segment has no
attempt or budget left for the step that would come next, the run closes what is open and goes on from there.
"""
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from . import events, ladder, plans, recon, replay
from .records import (MAX_CANDIDATES, attempt_path, attempts, candidate_projection, header, ineligibility, load_run,
                      read_json, safe_path, segment, timestamp, verify_inventory)
from ..records import utc_now

CANDIDATE_STATES = ("created", "build_failed", "packaged", "check_failed", "serve_checked", "eval_stopped",
                    "evaluated", "running", "closing", "sealed")
FROM_EVAL = "crit run check --from-eval"

# The states of a candidate each operation on it starts in: an attempt it reserves (build, check: serve --check,
# ablate, profile, record-routes and switch-check; eval; benchmark: measure) or its seal. Eval starts only after a
# passed serve --check (and its resume, or another Eval of an evaluated candidate), measure only on a completed Eval.
PACKAGED = ("packaged", "check_failed", "serve_checked", "eval_stopped", "evaluated")
OPERATIONS = {
    "build": ("created", "build_failed"),
    "check": PACKAGED,
    "eval": ("serve_checked", "eval_stopped", "evaluated"),
    "benchmark": ("evaluated",),
    "seal": ("created", "build_failed", "closing") + PACKAGED,
}
# Why an operation does not start in a state, and what does.
WHY = {
    "created": "it is not built: crit run ... build --candidate {cid} first",
    "build_failed": "its newest build failed: seal it build_failed and build the fix as a new candidate",
    "packaged": "its serve --check has not passed: crit run ... serve --candidate {cid} --check first",
    "check_failed": "its newest serve --check failed: seal it check_failed and build the fix as a new candidate",
    "serve_checked": "it has no completed Eval: crit run ... eval --candidate {cid} first",
    "eval_stopped": "its Eval stopped before the end: crit run ... eval --candidate {cid} --resume",
    "evaluated": "its Eval is complete: record its checks (check --from-eval), measure it or seal it",
    "running": "an attempt of it is running ({detail}): wait for it, or settle it with its real outcome when its "
               "process is gone (crit run ... settle)",
    "closing": "its seal ended early: crit run ... seal --candidate {cid} --lifecycle {detail} finishes it",
    "sealed": "it is sealed ({detail}): a sealed candidate is immutable; allocate a new candidate",
}
# A sealed candidate takes no attempt, so what the next plan wants measured on this engine is measured before its seal.
SWEEP_FIRST = ("A sealed candidate takes no attempt: sweep the options the next plan needs measured on this engine "
               "(ablate --candidate {cid} --set ...) and record its routes where the next plan places experts by "
               "them (record-routes --candidate {cid} ...) before its seal")


def complete(root):
    """Adds the events a writer that ended early left out, oldest record first, and returns the records' paths. Only a
    record that holds gets its event: RunState reads them all, so one that does not raises, or, a candidate's, leaves
    that candidate as it is (in RunState.errors). Every command that writes does this first, under the run's lease
    (RunStore._recording)."""
    missing = events.missing(root)
    if missing:
        at = RunState(root)
        _ = at.bounds, at.attempts, at.plans
        damaged = tuple(error["file"] + "/" for error in at.errors)
        missing = [relative for relative in missing if not relative.startswith(damaged)]
        for relative in missing:
            events.note(root, relative)
    return missing


class RunState:
    """The run in folder `root` as its records say it stands, each fact read when it is first asked, once. A command
    asks it before it writes; what the command wrote is in the next one made."""

    def __init__(self, root):
        self.root = Path(root)
        self._rows = {}

    @cached_property
    def run(self):
        return load_run(self.root)

    @cached_property
    def events(self):
        return events.read(self.root)

    @cached_property
    def standing(self):
        """The segment, phase, stop and selection the run's events leave it with (crit.run.events.standing)."""
        return events.standing(self.events)

    @cached_property
    def bounds(self):
        """The record of the segment the run is in."""
        return segment(self.root, self.run, self.standing["current_segment_id"])

    @property
    def remaining(self):
        """The seconds left of the segment's window."""
        return max(0.0, (timestamp(self.bounds["deadline_at"], "deadline") - utc_now()).total_seconds())

    @property
    def open(self):
        """Whether the segment takes work: the run is not stopped and the segment's window has not passed."""
        return self.standing["stopping_reason"] is None and self.remaining > 0

    @cached_property
    def attempts(self):
        """Every attempt with its result, None until it is settled (records.attempts)."""
        return attempts(self.root, self.run)

    @property
    def reserved(self):
        """The attempts the segment has reserved."""
        return sum(reservation["segment_id"] == self.bounds["segment_id"] for reservation, _ in self.attempts)

    @cached_property
    def counted(self):
        """The candidates on the candidate ladder, with the segment each counts in (ladder.counted)."""
        return ladder.counted(self.root)

    @property
    def budget(self):
        """The candidates the segment is budgeted; None: a segment of an earlier crit, bounded by its time alone."""
        return self.bounds["limits"].get("candidate_budget")

    @property
    def used(self):
        """The candidates of the budget the segment has spent: those on the candidate ladder in it."""
        return sum(found == self.bounds["segment_id"] for found in self.counted.values())

    @cached_property
    def plans(self):
        return plans.summaries(self.root, self.run)

    @cached_property
    def ready(self):
        """The plans a candidate can still be built from, oldest first: the open segment's build plans that no other
        replaces and none of whose candidates is on the ladder. One recorded before the newest plan that put a
        candidate there, or before a stop plan, is behind the run: it changed course past it (a new plan from the same
        parent after its candidates failed their checks)."""
        if not self.open:
            return []
        mine = [plan for plan in self.plans
                if plan["segment_id"] == self.bounds["segment_id"] and plan["superseded_by"] is None]
        passed = [plan["plan_id"] for plan in mine
                  if plan["decision"] == "stop" or any(cid in self.counted for cid in plan["candidate_ids"])]
        return [plan for plan in mine if plan["decision"] == "build" and plan["plan_id"] > (passed or [""])[-1]]

    @cached_property
    def ids(self):
        """The run's candidates, oldest first."""
        return sorted(path.name for path in safe_path(self.root, "candidates").glob("candidate-*"))

    def candidate(self, candidate_id):
        """Where one candidate stands: {candidate, state, scope, on_ladder, plan_id, detail}."""
        if candidate_id not in self._rows:
            self._rows[candidate_id] = _candidate(self, candidate_id)
        return self._rows[candidate_id]

    def projection(self, candidate_id):
        """The candidate as its records add up (records.candidate_projection), open ones as they would be sealed."""
        return candidate_projection(self.root, self.run, candidate_id)

    @cached_property
    def _read(self):
        return _read_candidates(self)

    @property
    def candidates(self):
        """Every candidate's projection, `sealed` beside it; an open one is not eligible whatever it measured. A
        candidate whose records are damaged is left out and named in `errors`."""
        return self._read[0]

    @property
    def errors(self):
        return self._read[1]

    @property
    def selected(self):
        """The projection of the selected candidate, or None."""
        return next((c for c in self.candidates if c["candidate_id"] == self.standing["selected_candidate_id"]), None)

    def unmeasured(self, candidate_id):
        """The run's cases without a benchmark of the candidate."""
        measured = {series["case_id"] for series in self.projection(candidate_id)["series"]}
        return [case["case_id"] for case in self.run["spec"]["cases"] if case["case_id"] not in measured]

    def refusal(self, command, **asked):
        """Why the table does not let the command start here, or None (`asked`: Asked's fields)."""
        asked = Asked(command, **asked)
        return next((reason for condition in COMMANDS[command] if (reason := condition(self, asked)) is not None), None)

    def require(self, command, **asked):
        """Raises why the table does not let the command start here."""
        reason = self.refusal(command, **asked)
        if reason is not None:
            raise ValueError(reason)

    def allowed(self, candidate_id):
        """The operations on the candidate that the table lets start now."""
        return [operation for operation in OPERATIONS if self.refusal(operation, candidate=candidate_id) is None]

    def room(self):
        """Why the segment takes no further candidate, which a Resume cures, or None."""
        return next((reason for condition in ROOM if (reason := condition(self, Asked("candidate"))) is not None), None)

    @property
    def phase(self):
        """Where the run's segment is; a candidate's own state is candidate()'s, and why a run stopped its stop's."""
        if self.standing["stopping_reason"] is not None or self.open:
            exploring = any(result is None and not reservation["candidate_id"] for reservation, result in self.attempts)
            return "discovering" if exploring else self.standing["phase"]
        return "expired"

    def view(self):
        """The run's state as `show` gives it: where its events leave it, with what follows from its records."""
        sealed = [c["candidate_id"] for c in self.candidates if c["sealed"]]
        return {**{key: value for key, value in self.standing.items() if key != "rung_unreachable"},
                "phase": self.phase,
                "updated_at": self.events[-1]["recorded_at"] if self.events else self.run["created_at"],
                "baseline_candidate_id": sealed[0] if sealed else None,
                "target_satisfied": bool(self.selected and self.selected["target_satisfied"]),
                "plans": self.plans,
                "budget": {"segments": len(list((self.root / "segments").glob("segment-*.json"))),
                           "attempts": len(self.attempts), "segment_attempts": self.reserved,
                           "remaining_seconds": round(self.remaining)}}


def _checks(folder, recorded_by):
    """The candidate's check records that `recorded_by` wrote, oldest first."""
    found = [read_json(path) for path in sorted(folder.glob("checks/check-*.json"))]
    return [value for value in found if (value.get("extensions") or {}).get("recorded_by") == recorded_by]


def _candidate(at, candidate_id):
    folder = safe_path(at.root, f"candidates/{candidate_id}")
    row = {"candidate": candidate_id, "scope": ladder.scope_of(at.root, candidate_id, at.counted),
           "on_ladder": candidate_id in at.counted,
           "plan_id": read_json(folder / "candidate.json").get("plan_id"), "detail": None}
    sealed = ladder.sealed_lifecycle(at.root, candidate_id)
    if sealed is not None:
        return row | {"state": "sealed", "detail": sealed}
    if (folder / "outcome.json").is_file():
        return row | {"state": "closing", "detail": read_json(folder / "outcome.json")["lifecycle"]}
    mine = [(reservation["attempt_id"], reservation["operation"], result and result["outcome"])
            for reservation, result in at.attempts if reservation["candidate_id"] == candidate_id]
    running = [attempt for attempt in mine if attempt[2] is None]
    if running:
        return row | {"state": "running", "detail": f"{running[-1][0]} ({running[-1][1]})"}
    if not (folder / "package" / "manifest.json").is_file():
        builds = [attempt for attempt in mine if attempt[1] == "build"]
        if builds and builds[-1][2] != "completed":
            return row | {"state": "build_failed", "detail": f"{builds[-1][0]} {builds[-1][2]}"}
        return row | {"state": "created"}
    served = _checks(folder, ladder.SERVE_CHECK)
    if not served:
        return row | {"state": "packaged"}
    if served[-1].get("status") != "passed":
        return row | {"state": "check_failed", "detail": served[-1].get("rationale")}
    evals = [attempt for attempt in mine if attempt[1] == "eval"]
    if not evals:
        return row | {"state": "serve_checked"}
    if not plans.completed_evals(at.root, candidate_id) or evals[-1][2] != "completed":
        return row | {"state": "eval_stopped", "detail": f"{evals[-1][0]} {evals[-1][2]}"}
    return row | {"state": "evaluated"}


def _read_candidates(at):
    """(projections, errors) of the run's candidates. A candidate counts only while its records are the ones its
    events name, byte for byte, and a sealed one's folder holds exactly what its seal lists."""
    if len(at.ids) > MAX_CANDIDATES:
        return [], [{"file": "candidates", "error": "Candidate limit exceeded"}]
    found, errors = [], []
    for name in at.ids:
        folder = safe_path(at.root, f"candidates/{name}")
        try:
            value = at.projection(name)
            changed = events.changed(at.root, f"candidates/{name}")
            if changed:
                raise ValueError(", ".join(changed) + " changed after the run recorded it")
            sealed = events.sealed(folder)
            if sealed:
                seal = read_json(folder / "seal.json")
                header(seal, "candidate_seal", at.run["run_id"], {"candidate_id", "sealed_at", "files"},
                       {"telemetry_revision"})   # the projection's revision, in a seal of an earlier crit
                timestamp(seal["sealed_at"], "sealed_at")
                if seal["candidate_id"] != name or not (folder / "outcome.json").is_file():
                    raise ValueError("The seal belongs to another candidate, or closes one without an outcome")
                verify_inventory(folder, seal["files"], {"seal.json"})
            else:
                value["eligible"] = value["target_satisfied"] = False
                for series in value["series"]:
                    series.update(qualification="exploratory", target_met=False)
            found.append(value | {"sealed": sealed})
        except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError) as exc:
            errors.append({"file": f"candidates/{name}", "error": str(exc)})
    return found, errors


# What a command asks of the run: conditions(run state, what the command asked for) -> None, or the reason why not.

@dataclass(frozen=True)
class Asked:
    """A command as the conditions read it."""
    command: str
    candidate: str | None = None
    lifecycle: str | None = None   # seal: what the candidate closes with
    reason: str | None = None      # stop: why the run stops
    agent_stopped: bool = False    # resume: the user says that the external agent has stopped


def _segment_open(at, asked):
    if not at.open:
        ended = (f"the run stopped, {at.standing['stopping_reason']}" if at.standing["stopping_reason"] else
                 f"its window ended at {at.bounds['deadline_at']}")
        return f"{at.bounds['segment_id']} is closed ({ended}); explicit Resume is required"


def _candidate_cap(at, asked):
    if len(at.ids) >= MAX_CANDIDATES:
        return "Candidate limit exceeded"


def _budget_left(at, asked):
    """A candidate takes one of the segment's budget as it steps on the candidate ladder: what is there already (an
    Eval resumed or run again) costs nothing more."""
    if at.budget is not None and asked.candidate not in at.counted and at.used >= at.budget:
        return (f"This segment's candidate budget ({at.budget} candidates on the candidate ladder) is used; stop, or "
                "Resume with more candidates")


def _attempts_left(at, asked):
    if at.reserved >= at.bounds["limits"]["attempt_limit"]:
        return "Segment attempt limit exhausted"


def _inputs_open(at, asked):
    if (at.root / "inputs.json").is_file():
        return "The run's inputs are frozen already (inputs.json): a run measures one checkpoint on one machine"


def _inputs_frozen(at, asked):
    if not (at.root / "inputs.json").is_file():
        return "Freeze the run's inputs before the candidate: crit run ... resolve --record inputs.json"


def _recon_finished(at, asked):
    """The model recon's sampling, chat template and stop tokens go into every candidate, and its drafting, prefill
    arithmetic and placement plans are written before any."""
    if recon.load(at.root, at.run)[0] is None:
        return (f"Run recon before the first candidate: crit run --id {at.run['run_id']} recon writes "
                f"{recon.RECON_JSON}, then finish {recon.RECON_MD}"
                if recon.described(at.run["spec"]["model_path"]) else None)
    missing = recon.unfinished(at.root)
    if missing:
        return (f"Finish {recon.RECON_MD} before the candidate: " + ", ".join(missing) + " (still TODO or missing). "
                "The prefill arithmetic plan names each matrix group's prompt activation format and, in preserve, its "
                "quality measurement (crit eval run --quality-mode preserve --attribute-drift)")


def _state_takes(at, asked):
    row = at.candidate(asked.candidate)
    if row["state"] not in OPERATIONS[asked.command]:
        return (f"{row['candidate']} is {row['state']}, where crit run's {asked.command} does not start: "
                + WHY[row["state"]].format(cid=row["candidate"], detail=row["detail"]))


def _rung_has_an_eval(at, asked):
    if at.candidate(asked.candidate)["scope"] == "none":
        return f"{asked.candidate} is on the candidate ladder's first rung: {ladder.SCOPES['none']}"


def _unsealed(at, asked):
    if asked.candidate and events.sealed(safe_path(at.root, f"candidates/{asked.candidate}")):
        return "Sealed candidate is immutable; allocate a new candidate"


def _cleanup_proven(at, asked):
    """Every attempt of the candidate has ended, its processes known to be gone."""
    for reservation, result in at.attempts:
        if reservation["candidate_id"] == asked.candidate and not (result or {}).get("cleanup_settled"):
            return (f"Unsettled attempt cannot be sealed ({reservation['attempt_id']}); record its actual outcome and "
                    "cleanup with `crit run ... settle` first")


def _measured(at, asked):
    """A completed candidate has every case measured, which select needs, while the segment still takes a measurement:
    a sealed candidate takes none. In a closed segment its Eval alone completes it."""
    if asked.lifecycle == "completed" and at.open and (missing := at.unmeasured(asked.candidate)):
        cid = asked.candidate
        return (f"Measure {', '.join(missing)} before sealing {cid} as completed (crit run ... check --candidate {cid} "
                f"--from-eval, then crit run ... measure --candidate {cid}): select needs every case's benchmark, and "
                "a sealed candidate takes no new measurement. Where measure refuses it (its checks keep its "
                "benchmarks exploratory), seal it built (--lifecycle built): crit run ... next names the seal it takes")


def _eligible(at, asked):
    found = next((c for c in at.candidates if c["candidate_id"] == asked.candidate), None)
    if found is None:
        return "Select requires a sealed eligible candidate"
    if not found["eligible"]:
        reasons = ineligibility(at.run, found)
        return (f"Select requires a sealed eligible candidate; {asked.candidate} is not eligible"
                + (": " + "; ".join(reasons) if reasons else ""))


def _attempts_ended(at, asked):
    """An attempt still reserved may still own an engine's processes, and a stop removes the plugin cache that engine
    has mapped."""
    for reservation, result in at.attempts:
        if result is None:
            path = attempt_path(reservation)
            return (f"{path} is reserved and has no result: wait for it, or stop its process and record its actual "
                    f"outcome and cleanup (crit run ... settle --reservation {path}/reservation.json --record "
                    "result.json) before the stop")


def _reason_holds(at, asked):
    """What a run may say it stopped for: that its targets are met, that its budget is used, or, with budget left,
    that its search is exhausted, which a stop plan argues."""
    if asked.reason == "satisfied" and not (at.selected and at.selected["target_satisfied"]):
        return "Selection has not satisfied every fixed target/gate"
    if at.budget is not None and at.used < at.budget:
        if asked.reason == "budget_exhausted":
            return (f"Only {at.used} of {at.budget} budgeted candidates are on the candidate ladder; build the next "
                    "rung's candidate")
        if asked.reason == "search_exhausted":
            return plans.stop_plan_missing(at.root, at.run, at.bounds)


def _processes_gone(at, asked):
    for reservation, result in at.attempts:
        if not (result or {}).get("cleanup_settled"):
            return (f"Unsettled process ownership blocks Resume: {attempt_path(reservation)} has no settled result; "
                    "record its actual outcome and cleanup with `crit run ... settle` first")
    if at.standing["cleanup"] != "settled" and not asked.agent_stopped:
        return "Confirm that the external agent has stopped before Resume"


def _candidates_closed(at, asked):
    still_open = [c["candidate_id"] for c in at.candidates if not c["sealed"]]
    if at.errors or still_open:
        found = [f"{error['file']}: {error['error']}" for error in at.errors] + [f"{cid} is open" for cid in still_open]
        return f"Retain and seal unfinished candidate outcomes before Resume ({'; '.join(found)})"


# What a segment has to have left to take another candidate, which a Resume gives again.
ROOM = (_segment_open, _budget_left, _attempts_left)
# Every command that changes a run, with what it asks of it, in the order it asks. "record": a check or a benchmark,
# which an attempt that ended in time may still publish after its segment closed.
COMMANDS = {
    "resolve": (_segment_open, _inputs_open),
    "plan": (_segment_open,),
    "candidate": ROOM + (_candidate_cap, _inputs_frozen, _recon_finished),
    "package": (_segment_open, _unsealed),
    "record": (_unsealed,),
    "discovery": (_segment_open, _attempts_left),
    "build": (_segment_open, _state_takes, _attempts_left),
    "check": (_segment_open, _state_takes, _attempts_left),
    "eval": (_segment_open, _state_takes, _attempts_left, _rung_has_an_eval, _budget_left),
    "benchmark": (_segment_open, _state_takes, _attempts_left),
    "seal": (_state_takes, _cleanup_proven, _measured),
    "select": (_eligible,),
    "stop": (_attempts_ended, _reason_holds),
    "resume": (_processes_gone, _candidates_closed),
}


# The steps next_step() names, each with the command of the table it takes; None: records or the agent's own work, which
# no condition holds back.
STEPS = {"wait": None, "resume": "resume", "preflight": None, "recon": None, "finish_recon": None, "capture": None,
         "resolve": "resolve", "plan": "plan", "candidate": "candidate", "build": "build", "serve_check": "check",
         "eval": "eval", "eval_resume": "eval", "record_checks": "record", "measure": "benchmark", "seal": "seal",
         "stop": "stop", "repair": None, "hand_off": None, "done": None}


@dataclass(frozen=True)
class Step:
    """A step the run could take: `line`, its crit command (None: the agent's own work), and why."""
    name: str
    line: str | None
    why: str
    candidate: str | None = None
    asked: dict = field(default_factory=dict)

    def refusal(self, at):
        """Why the table does not let the step's command start, or None."""
        command = STEPS[self.name]
        return None if command is None else at.refusal(command, candidate=self.candidate, **self.asked)


def next_step(store, run_id):
    """The one next step of the run: {step, command, why, candidate, state}. `command` is the crit command to run
    (the run's global options included), or None where the step is the agent's own work (finishing recon.md, writing
    source, a plan)."""
    at = RunState(store.directory(run_id))
    from ..preflight.records import brief
    preflight = brief(at.root, at.run["spec"]["model_path"]) if not replay.is_replay(at.root) else None
    refused = None
    for found in _steps(at, preflight):
        reason = found.refusal(at)
        if reason is None:
            break
        refused = f"{found.name} is refused: {reason}"
    else:
        found = Step("repair", None, "No command of crit run starts here until what stands in its way is put right")
    base = f'crit run --project "{store.project}" --root "{store.root}" --id {run_id}'
    return {"step": found.name, "command": found.line and f"{base} {found.line}", "candidate": found.candidate,
            "why": found.why + (f" ({refused})" if refused else ""),
            "state": {"segment": at.bounds["segment_id"], "preflight": preflight,
                      "candidates": [at.candidate(cid) | {"allowed": at.allowed(cid)} for cid in at.ids]}}


def _steps(at, preflight):
    """The steps the run could take, the one it should first (Step.refusal says which its commands take)."""
    unsealed = [at.candidate(cid) for cid in at.ids if at.candidate(cid)["state"] != "sealed"]
    if not at.open:
        for row in unsealed:
            yield from _closing(at, row)
        yield from _over(at)
        return
    yield from _preparing(at, preflight)
    for row in reversed(unsealed):
        yield from _advancing(at, row)
    yield from _planning(at)
    yield from _waiting(at)


def _over(at):
    """After a segment's end, its candidates closed: the hand-off of a stopped run, or the resume of one whose window
    passed."""
    reason, uncertified = at.standing["stopping_reason"], ladder.uncertified(at.root)
    if reason is None:
        yield Step("resume", "resume --candidates N --external-agent-stopped", "The segment's safety window has "
                   "passed: only the user authorizes a new segment", asked={"agent_stopped": True})
        yield from _waiting(at)
    elif not (at.root / "summary.md").is_file():
        late = [plan["plan_id"] for plan in at.plans if plan["retroactive"]]
        yield Step("hand_off", None, f"The run stopped ({reason}). Write summary.md, record the cost (crit run ... "
                   "cost --transcript ...), run crit serve --write-launchers for the selected candidate and hand off "
                   "(AGENTS.md section 5). It lists the defaults the build never tested and what limits its speed "
                   "(crit run ... show: state.left_open)"
                   + (f". Retroactive plans, recorded after their change was measured: {', '.join(late)}; summary.md "
                      "names them" if late else "")
                   + (f". {uncertified}: summary.md says so" if uncertified else ""))
    else:
        yield Step("done", None, f"The run stopped ({reason}) and summary.md is written. Resume with crit run ... "
                   "resume --candidates N only when the user asks for more"
                   + (f". {uncertified}" if uncertified else ""))


def _waiting(at):
    """What still runs, or may: attempts without a result, or whose result leaves their processes unaccounted for."""
    for reservation, result in at.attempts:
        path = attempt_path(reservation)
        if result is None:
            yield Step("wait", None, f"{path} ({reservation['operation']}) is running: wait for it. If its process is "
                       "gone, settle it (crit run ... settle) with its real outcome", reservation["candidate_id"])
        elif not result["cleanup_settled"]:
            yield Step("wait", None, f"{path} ended without proof that its processes are gone: once they are, settle "
                       f"it again (crit run ... settle --reservation {path}/reservation.json --record result.json, "
                       "its result with cleanup_settled true)", reservation["candidate_id"])


def _preparing(at, preflight):
    """Before the first candidate: the preflight, the recon and the frozen inputs."""
    if preflight is not None and not preflight["current"] and not at.ids:
        # The library at its defaults on the run's own checkpoint, so the toolkit's bugs this checkpoint's geometry
        # exposes show up in minutes, not in the build's candidates.
        yield Step("preflight", "preflight", "Run the preflight first: the library's plugins at their defaults on a "
                   "cut of the run's checkpoint, sized from the run, in minutes (no report for this crit and "
                   "checkpoint yet" + (f"; the newest is {preflight['key']}" if preflight["report"] else "") + "). "
                   "A failed scenario is toolkit feedback, not a gate: the build may go on")
    if not (at.root / recon.RECON_JSON).is_file() and recon.described(at.run["spec"]["model_path"]):
        yield Step("recon", "recon", "Study the model before the first candidate: recon writes work/recon.json and "
                   "scaffolds work/recon.md")
    unfinished = recon.unfinished(at.root)
    if unfinished:
        yield Step("finish_recon", None, f"Finish {recon.RECON_MD}: " + ", ".join(unfinished) + " (still TODO or "
                   "missing), from the model card and the transformers reference")
    if not (at.root / "inputs.json").is_file():
        missing = [case["case_id"] for case in at.run["spec"]["cases"]
                   if not (at.root / "captured" / case["case_id"] / "request.json").is_file()]
        if missing:
            yield Step("capture", f"capture --case {missing[0]} --inputs inputs.json",
                       f"Capture each case's chat request first ({', '.join(missing)})")
        yield Step("resolve", "resolve --record inputs.json", "Freeze the model and input identities")


def _seal(cid, lifecycle, why):
    failed = lifecycle not in ("built", "completed")
    return Step("seal", f"seal --candidate {cid} --lifecycle {lifecycle}"
                + (' --failure "WHAT STOPPED IT"' if failed else ""), why, cid, {"lifecycle": lifecycle})


def _closing(at, row):
    """An open candidate that nothing more is done on: the seal that says most of it, first."""
    cid, state = row["candidate"], row["state"]
    if state == "closing":
        yield Step("seal", f"seal --candidate {cid} --lifecycle {row['detail']}", f"The seal of {cid} ended early: its "
                   "outcome is recorded, and the same command finishes it", cid, {"lifecycle": row["detail"]})
        return
    completed = state in ("eval_stopped", "evaluated") and plans.completed_evals(at.root, cid)
    closes = {"created": ["cancelled"], "build_failed": ["build_failed"], "check_failed": ["check_failed"],
              "packaged": ["built"], "serve_checked": ["built"]}.get(state, ["completed", "built"] if completed else
                                                                     ["eval_failed"])
    if state != "running":
        for lifecycle in closes:
            yield _seal(cid, lifecycle, f"{cid} is {state.replace('_', ' ')} and this segment does no more on it: "
                        f"close it {lifecycle}, as every candidate is closed before the run goes on")
    yield from (step for step in _waiting(at) if step.candidate == cid)


def _advancing(at, row):
    """An open candidate's way up: the step of its state, and where that is refused, its seal as it stands."""
    cid, state = row["candidate"], row["state"]
    if state == "created":
        yield Step("build", f"build --candidate {cid} --record recipe.json",
                   "Build and package the retained source: build runs the recipe's build.command on a copy of it. A "
                   "source with no build step (plugins and configuration only) is packaged as it is instead. Either one "
                   "loads the engine on the device first, to record what its plugins time at load, where the source "
                   "has no record that answers for it: "
                   f'package --candidate {cid} --source "{at.root / "candidates" / cid / "source"}" --record '
                   "recipe.json, the recipe's build naming its toolchain, dependencies and the command that made the "
                   "source", cid)
    elif state in ("build_failed", "check_failed"):
        yield _seal(cid, state, f"{cid} is a draft ({row['detail']}): seal it with what stopped it, then build the fix "
                    f"as a new candidate from the same plan ({row['plan_id']}), at no cost to the budget")
    elif state == "packaged":
        yield Step("serve_check", f"serve --candidate {cid} --check --data EVAL_DATA",
                   "The one check before any Eval or seal: a plugin package's plugin tests, serving checks, crit "
                   "smoke and Eval's pre-check", cid)
    elif state == "eval_stopped":
        yield Step("eval_resume", f"eval --candidate {cid} --data EVAL_DATA --resume",
                   f"Its Eval stopped ({row['detail']}): go on from its journal, never from the start", cid)
    elif state == "serve_checked":
        yield from _measuring(at, row)
    elif state == "evaluated":
        yield from _after_eval(at, cid)
    yield from _closing(at, row)


def _measuring(at, row):
    """A candidate that passed serve --check: the Eval of its rung, or its seal where the rung has none."""
    cid, scope, blocked = row["candidate"], row["scope"], ladder.unreachable(at.root)
    sweep, measure = SWEEP_FIRST.format(cid=cid), f"eval --candidate {cid} --data EVAL_DATA --baseline FIRST_RESULT"
    if scope == "none":
        yield _seal(cid, "built", f"Rung 1 takes no Eval: seal it built, and the next plan starts from it. {sweep}")
    elif blocked is not None:
        yield _seal(cid, "built", f"The run records {ladder.state_text(blocked)}: seal it built, and the next plan "
                    f"starts from it. {sweep}")
    elif scope == "full":
        yield Step("eval", measure, "Its rung takes the full Eval, which certifies it", cid)
    else:
        yield Step("eval", measure, f"Its rung takes at most a {scope} Eval; or seal it built to skip it (seal "
                   f"--candidate {cid} --lifecycle built). {sweep}", cid)


def _after_eval(at, cid):
    """A candidate with a completed Eval: its checks, its benchmarks, its seal. One whose checks keep its benchmarks
    from qualifying is sealed built: measure refuses it, and a completed seal needs every case's benchmark."""
    if not _checks(safe_path(at.root, f"candidates/{cid}"), FROM_EVAL):
        yield Step("record_checks", f"check --candidate {cid} --from-eval",
                   "Read crit eval status (with --kernels) for the next plan, and record the run's checks from the "
                   "Eval result", cid)
    from .measure import unqualified
    found, sweep = unqualified(at.root, at.run, cid), SWEEP_FIRST.format(cid=cid)
    if found["lasting"] or found["missing"]:
        repairs = ("; the next plan repairs it with a requirement lever serving "
                   + ", ".join(f"check:{gate}" for gate in sorted(found["failed"])) if found["failed"] else "")
        yield _seal(cid, "built", "Its benchmarks cannot qualify (" + "; ".join(found["lasting"] + found["missing"])
                    + "): crit run measure refuses it and a completed seal needs every case's benchmark. Seal it built"
                    + repairs + f". {sweep}")
        return
    missing = at.unmeasured(cid)
    if missing:
        yield Step("measure", f"measure --candidate {cid}", f"Benchmark the run's cases ({', '.join(missing)})", cid)
    yield _seal(cid, "completed", f"Its Eval, checks and benchmarks are recorded: seal it completed. {sweep}")


def _planning(at):
    """With every candidate sealed: a candidate from a ready plan, a new plan, or the stop."""
    # With the rung unreachable no candidate qualifies, so the stop selects none.
    uncertified = ladder.uncertified(at.root)
    select = (f"{uncertified}, so select none" if uncertified
              else "select the best eligible candidate (crit run ... select)")

    def stop(reason, why):
        return Step("stop", "stop --record stop.json", f"{why}: {select}, then stop with {reason} (stop --draft writes "
                    "the record's skeleton with the defaults nothing tested and what limits the speed)",
                    asked={"reason": reason})
    newest = next((plan for plan in reversed(at.plans) if plan["superseded_by"] is None), None)
    if newest and newest["decision"] == "stop" and newest["segment_id"] == at.bounds["segment_id"]:
        yield stop("search_exhausted", "The newest plan is a stop plan")
    if at.ready:
        plan_id = at.ready[-1]["plan_id"]
        yield Step("candidate", "candidate --source SOURCE_DIR --record proposal.json",
                   f"{plan_id} is recorded: write its source, name plan_id {plan_id} (parent "
                   f"{at.ready[-1]['parent_candidate_id']}) and every lever's fate in the proposal")
    if at.budget is not None and at.used >= at.budget:
        yield stop("budget_exhausted", f"The segment's {at.budget} budgeted candidates are on the ladder")
    if at.refusal("candidate") is None:
        target = f"from {max(at.counted)}" if at.counted else "for the first candidate"
        yield Step("plan", "plan --draft --record plan.json",
                   f"Plan the next candidate {target} before any code: plan --draft writes the plan's skeleton with "
                   "crit's computed facts; fill it, check it with plan --check, then plan --record")
    yield stop("blocked", f"The segment takes no further candidate ({at.refusal('candidate')})")


def render(found):
    """next_step's result as the few lines crit run ... next prints on stderr."""
    lines = [f"next: {found['step']}" + (f" ({found['candidate']})" if found["candidate"] else ""), found["why"]]
    if found["command"]:
        lines.append(found["command"])
    preflight = (found.get("state") or {}).get("preflight")
    if preflight and preflight.get("report"):
        lines.append(f"preflight {preflight['key']}" + ("" if preflight["current"] else " (another crit or checkpoint)")
                     + f": {preflight['passed']} passed, {preflight['failed']} failed, {preflight['skipped']} skipped"
                     + (" (at the library's defaults: " + ", ".join(preflight["failed_scenarios"][:8]) + ")"
                        if preflight["failed"] else "") + f"; {preflight['report']}")
    return "\n".join(lines)
