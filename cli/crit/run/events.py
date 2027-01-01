"""A run's event log, and where it says the run stands.

A command that records something writes the record, then one event, events/event-NNNN.json, which names the record by
path and SHA-256. A command with nothing else to record (a selection, a stop, a segment closed, Eval's refusal of the
run's model) is its event alone. The events are the one account of where a run stands: standing() reads them in order
for the segment, the phase, what stopped the run and what it selected, whenever somebody asks. Nothing stores the
answer, so nothing can disagree with the records.

A writer that ended between a record and its event leaves a log that does not know the record (missing()). What an event
says of a record comes from the record alone (RECORDS), so the next command that writes adds it
(crit.run.state.complete).
"""
from pathlib import Path

from ..records import scope_cache
from .records import digest, file_sha, header, now, read_json, record, safe_path, write_json

# A run before its first event: its first segment waits for the agent.
START = {"current_segment_id": "segment-0001", "phase": "awaiting_agent", "stopping_reason": None,
         "cleanup": "external", "message": "", "critique": None, "opportunities": [], "left_open": None,
         "selected_candidate_id": None,
         "rung_unreachable": None}
FIRST_SEGMENT = f"segments/{START['current_segment_id']}.json"   # opened by the run's own event


def _resumed(event, detail):
    return {"current_segment_id": event.get("segment_id") or detail["segment_id"], "phase": "awaiting_agent",
            "stopping_reason": None, "cleanup": "external", "message": ""}


def _stopped(event, detail):
    return {"phase": "stopped", "stopping_reason": detail.get("reason"), "critique": detail.get("critique"),
            "opportunities": detail.get("opportunities") or [], "left_open": detail.get("left_open"),
            "cleanup": detail.get("cleanup") or "external",
            "message": detail.get("message") or ""}


def _unreachable(event, detail):
    return {"rung_unreachable": {"candidate_id": event.get("candidate_id"), "scope": detail.get("scope"),
                                 "segment_id": event.get("segment_id"), "reason": detail.get("reason"),
                                 "recorded_at": event.get("recorded_at")}}


# Every event there is and what it changes in where the run stands (a function of the event and its detail); None: the
# record it names says everything.
CHANGES = {
    "run_created": None,
    "segment_closed": None,
    "segment_resumed": _resumed,
    "inputs_frozen": lambda event, detail: {"phase": "building"},
    "model_recon": None,
    "plan_recorded": None,
    "plan_outcome_recorded": None,
    "candidate_created": None,
    "package_manifest": None,
    "attempt_reservation": None,
    "attempt_result": None,
    "attempt_cleanup": None,
    "eval_started": None,
    "eval_resumed": None,
    "check": None,
    "benchmark": None,
    "candidate_outcome": None,
    "candidate_sealed": None,
    "candidate_selected": lambda event, detail: {"selected_candidate_id": event.get("candidate_id")},
    "rung_unreachable": _unreachable,
    "rung_reachable": lambda event, detail: {"rung_unreachable": None},
    "run_stopped": _stopped,
}


def _planned(value):
    return {"plan_id": value["plan_id"], "decision": value["decision"],
            "parent_candidate_id": value["parent_candidate_id"], "supersedes": value["supersedes"],
            "priorities": value["priorities"], **({"retroactive": True} if value.get("retroactive") else {})}


def _created(value):
    return {"parent_candidate_id": value["parent_candidate_id"], "rationale": value["rationale"],
            **({"plan_id": value["plan_id"]} if "plan_id" in value else {})}


# The records that have an event: where they lie, the event, and what of the record the event repeats.
RECORDS = (
    ("run.json", "run_created", lambda value: {"request_sha256": value["request_sha256"]}),
    ("segments/segment-*.json", "segment_resumed", lambda value: {"segment_id": value["segment_id"]}),
    ("inputs.json", "inputs_frozen", None),
    ("plans/plan-*/plan.json", "plan_recorded", _planned),
    ("plans/plan-*/outcomes/attempt-*.json", "plan_outcome_recorded",
     lambda value: {"plan_id": value["plan_id"], "flags": [flag["kpi"] for flag in value["flags"]]}),
    ("candidates/candidate-*/candidate.json", "candidate_created", _created),
    ("candidates/candidate-*/package/manifest.json", "package_manifest", None),
    ("candidates/candidate-*/checks/check-*.json", "check", None),
    ("candidates/candidate-*/benchmarks/benchmark-*.json", "benchmark", None),
    ("candidates/candidate-*/outcome.json", "candidate_outcome", None),
    ("candidates/candidate-*/seal.json", "candidate_sealed", None),
    *((f"{owner}/attempts/attempt-*/{name}.json", event_type, None)
      for owner in ("candidates/candidate-*", "segments/segment-*")
      for name, event_type in (("reservation", "attempt_reservation"), ("result", "attempt_result"),
                               ("cleanup", "attempt_cleanup"))),
)


def standing(events):
    """Where a run with this log stands: START's keys. It asks nothing of an event but what the event changes, so a
    reader of damaged runs (crit.runs.survey) can give it what it could read."""
    state = dict(START)
    for event in events:
        change = CHANGES.get(event.get("event_type"))
        if change is not None:
            state.update(change(event, event.get("detail") or {}))
    return state


def files(root):
    """The files of the log of the run in folder `root`, in order."""
    return sorted(safe_path(root, "events").glob("event-*.json"))


def sealed(folder):
    """Whether the candidate in `folder` is sealed: closed, and immutable from then on."""
    return (Path(folder) / "seal.json").is_file()


def read(root):
    """The events of the run in folder `root` in order, each checked. The log only grows: within one operation
    (crit.records.verification_scope) an event is read once."""
    root = Path(root)
    folder = safe_path(root, "events")
    names = [path.name for path in files(root)]
    log = scope_cache("events", str(folder), list)
    for number, name in enumerate(names[len(log):], len(log) + 1):
        if name != f"event-{number:04d}.json":
            raise ValueError(f"events/event-{number:04d}.json is missing: the run's log has {name} in its place")
        event = read_json(folder / name)
        header(event, "event", root.name, {"event_id", "sequence", "recorded_at", "segment_id", "candidate_id",
                                           "event_type", "reference", "detail"})
        if event["sequence"] != number or event["event_id"] != f"event-{number:04d}":
            raise ValueError(f"events/{name} is not the event its name says")
        log.append(event)
    return list(log)


def append(root, event_type, candidate_id=None, detail=None, reference=None, segment_id=None):
    """The next event. It belongs to the segment the run is in (`segment_id`: the one that this event begins).
    `reference`: the path of the record it is about, which it names with the record's SHA-256."""
    if event_type not in CHANGES:
        raise ValueError(f"unknown event {event_type}")
    log = read(root)
    event_id = f"event-{len(log) + 1:04d}"
    reference = reference and {"path": reference, "sha256": file_sha(safe_path(root, reference))}
    value = record("event", root.name, event_id=event_id, sequence=len(log) + 1, recorded_at=now(),
                   segment_id=segment_id or standing(log)["current_segment_id"], candidate_id=candidate_id,
                   event_type=event_type, reference=reference, detail=detail or {})
    write_json(safe_path(root, f"events/{event_id}.json"), value, immutable=True)
    return value


def subject(event):
    """The path of the record the event is about, or None. Events of an earlier crit name some records by id alone."""
    if event["reference"]:
        return event["reference"]["path"]
    return {"run_created": "run.json", "segment_resumed": f"segments/{event['segment_id']}.json",
            "candidate_created": f"candidates/{event['candidate_id']}/candidate.json",
            "candidate_sealed": f"candidates/{event['candidate_id']}/seal.json"}.get(event["event_type"])


def kind(relative):
    """The row of RECORDS for the record at `relative`, None for a file that is no such record (work/recon.json)."""
    path = Path(relative)
    return next((row for row in RECORDS if len(path.parts) == row[0].count("/") + 1 and path.match(row[0])), None)


def note(root, relative, value=None):
    """The event of the record that lies at `relative` (`value`: its content), unless the log has it."""
    if relative == FIRST_SEGMENT or any(subject(event) == relative for event in read(root)):
        return
    _, event_type, repeats = kind(relative)
    value = read_json(safe_path(root, relative)) if value is None else value
    append(root, event_type, value.get("candidate_id"), repeats(value) if repeats else None, relative,
           value["segment_id"] if event_type == "segment_resumed" else None)


def publish(root, relative, value, temporary_directory=None):
    """Write a record and its event. A record that an earlier try left without its event only gets the event, where it
    is the same one."""
    path = safe_path(root, relative)
    if not path.exists():
        write_json(path, value, immutable=True, temporary_directory=temporary_directory)
    elif digest(read_json(path)) != digest(value):
        raise ValueError(f"{relative} exists with other content")
    note(root, relative, value)
    return value


def missing(root):
    """The paths of the records that have no event, oldest first: what a writer that ended early left out."""
    told = {subject(event) for event in read(root)} | {FIRST_SEGMENT}
    found = {path.relative_to(root).as_posix(): path for pattern, _, _ in RECORDS for path in root.glob(pattern)}
    return sorted(set(found) - told, key=lambda relative: (found[relative].stat().st_mtime, relative))


def cut(root):
    """End a copied run's log before its first event that was left out, or whose record was."""
    whole = True
    for number, path in enumerate(files(root), 1):
        record = subject(read_json(path)) if whole and path.name == f"event-{number:04d}.json" else None
        whole = whole and path.name == f"event-{number:04d}.json" and not (
            record and kind(record) and not (Path(root) / record).is_file())
        if not whole:
            path.unlink()


def changed(root, folder):
    """The records under `folder` that are gone or hold other bytes than their events say."""
    found = []
    for event in read(root):
        reference = event["reference"]
        if reference and reference["path"].startswith(folder + "/"):
            path = safe_path(root, reference["path"])
            if not path.is_file() or file_sha(path) != reference["sha256"]:
                found.append(reference["path"])
    return found
