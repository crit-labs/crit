"""A candidate's prompt step projected from its parent's records before a build: the step time at the full context
against the host's limits, and the step arena against the memory the parent left free.

A plan that changes the model's prefill_chunk (the longest prompt span: Core's prefill_chunk, in the model plugin's
options) changes what the deepest prompt step takes, and until now only a 30-minute serve --check found out: a step
past Windows' GPU watchdog (TDR, native or WSL) loses the GPU until the machine restarts, and a step arena past what
the device leaves free fails step_memory. The parent's run records already hold what a projection needs, measured on
this machine with the parent's engine:

- its package's decisions record: the spans calibration Core settled (crit_plugins.steps.fit: {c, a, b, m}, the form
  seconds = c + a * rows + b * rows * (position + rows) and the device bytes a row took), measured at its chunk;
- its newest serve --check report: the slowest prompt step of the full-context request and the prompt it reached
  (full_context_prompt_step), Core's step arena, the least free device memory at a step's segment and the most a
  prompt step took (step_memory).

The step time at the full context is the form at the candidate's chunk times what the parent's slowest full-context
step took over the form at the parent's chunk (at least 1: the calibration's own word where the steps were faster).
The arena is the larger of the parent's and the candidate's chunk at the calibration's bytes a row (Core's arena:
crit_plugins.memory size_arena, ARENA_SLACK beyond), or the parent's arena scaled by the chunks where the calibration
measured no bytes. A parent whose package records no spans calibration (every load measured its own) is projected
from its slowest full-context step scaled by the rows, its deep steps taken to have run whole chunks. Nothing is measured: where the parent's records
lack a figure the projection says it is unavailable and why, and options other than the chunk (exact_rows, a tile, passes) are named as not projected, since
no record of the parent times its steps under them.
"""
import re
from pathlib import Path

from .records import read_json

OPTION = "prefill_chunk"   # the model plugin's longest prompt span (Core's prefill_chunk and work quantum)
UNTIMED = "span_seconds"   # a model option whose 0 sizes every span at the chunk, untimed (no budget shortens it)


def _model(configuration):
    plugins = (configuration or {}).get("plugins") or {}
    return (plugins.get("use") or {}).get("model"), plugins.get("options") or {}


def _manifest_default(package, plugin):
    """The model plugin's default prefill_chunk from the package's copy of its manifest, None where it has none."""
    if package is None or plugin is None:
        return None
    # The model plugin's own manifest, then the models core it extends (whose options it takes)
    paths = sorted(Path(package).glob(f"plugins/**/{plugin}/plugin.json"))
    for path in paths + sorted(set(Path(package).glob("plugins/**/plugin.json")) - set(paths)):
        option = (read_json(path).get("options") or {}).get(OPTION) or {}
        if isinstance(option, dict) and isinstance(option.get("default"), int):
            return option["default"]
    return None


def chunk_of(configuration, package=None):
    """The prompt chunk a configuration sets for its model plugin, else its package's manifest default, else None (also
    where it is left to Core: the spans decision then holds the choice)."""
    plugin, options = _model(configuration)
    value = (options.get(plugin) or {}).get(OPTION)
    found = int(value) if isinstance(value, int) else _manifest_default(package, plugin)
    return None if found is not None and found < 0 else found


def changed_options(parent, child):
    """The plugin options the child configuration sets otherwise than the parent's: {plugin: [option, ...]}."""
    _, before = _model(parent)
    _, after = _model(child)
    found = {}
    for plugin in sorted(set(before) | set(after)):
        old, new = before.get(plugin) or {}, after.get(plugin) or {}
        names = sorted(name for name in set(old) | set(new) if old.get(name) != new.get(name))
        if names:
            found[plugin] = names
    return found


def _number(pattern, text, scale=1.0):
    match = re.search(pattern, text or "")
    return None if match is None else float(match.group(1).replace(",", "")) * scale


def _item(report, name):
    return next((item for item in report.get("checks") or [] if item.get("name") == name), None)


def observed(report):
    """What a serve --check report keeps of the parent's steps: {slowest_seconds, prompt_tokens, arena_bytes,
    least_free_bytes, prompt_step_bytes}, each None where the report has no figure. The structured fields its items
    carry from crit 0.32 on, else the figures their details state (the records earlier versions wrote)."""
    step = _item(report, "full_context_prompt_step") or {}
    memory = _item(report, "step_memory") or {}
    found = {"slowest_seconds": step.get("slowest_seconds"), "prompt_tokens": step.get("prompt_tokens"),
             "arena_bytes": memory.get("arena_bytes"), "least_free_bytes": memory.get("least_free_bytes"),
             "prompt_step_bytes": (memory.get("most_bytes") or {}).get("prompt")}
    if step.get("state") in ("passed", "failed") and "slowest_seconds" not in step:
        detail = step.get("detail") or ""
        found["slowest_seconds"] = _number(r"took ([\d.]+) s", detail)
        found["prompt_tokens"] = _number(r"up to a ([\d,]+)-token prompt", detail)
    if memory.get("state") in ("passed", "failed") and "arena_bytes" not in memory:
        detail = memory.get("detail") or ""
        found["arena_bytes"] = _number(r"arena ([\d,]+) MiB", detail, 2 ** 20)
        found["least_free_bytes"] = _number(r"least free ([\d,]+) MiB", detail, 2 ** 20)
        found["prompt_step_bytes"] = _number(r"by kind:[^.;]*?\bprompt ([\d,]+) MiB", detail, 2 ** 20)
    return {key: None if value is None else (int(value) if key != "slowest_seconds" else float(value))
            for key, value in found.items()}


def _spans(package, configuration):
    """The spans decision of the parent's package (its configuration's decisions record): {choice, key}, or None."""
    name = (configuration or {}).get("decisions")
    if package is None or not isinstance(name, str):
        return None
    path = Path(package) / name
    if not path.is_file():
        return None
    # The calibration at the deepest context (an engine that also loads at a lower context records both)
    found = [row for row in read_json(path).get("decisions") or [] if row.get("name") == "spans"]
    return max(found, key=lambda row: (row.get("key") or {}).get("context") or 0, default=None)


def parent_record(folder):
    """What the parent candidate's run records hold for a projection: {configuration, chunk, costs, observed,
    sources, missing}. `missing` names each record not found."""
    folder = Path(folder)
    candidate = read_json(folder / "candidate.json")
    configuration = candidate.get("configuration") or {}
    package = folder / "package" if (folder / "package").is_dir() else None
    spans = _spans(package, configuration)
    reports = sorted((folder / "logs").glob("serve-check-*.json"))
    report = next((read_json(path) for path in reversed(reports)
                   if _item(read_json(path), "full_context_prompt_step") is not None), None)
    missing = [] if report is not None else ["a serve --check report with the full-context request"]
    chunk = chunk_of(configuration, package)
    if spans is not None and isinstance((spans.get("key") or {}).get("chunk"), int):
        chunk = (spans.get("choice") or {}).get("chunk", spans["key"]["chunk"])   # Core's choice where it chose one
    return {"candidate_id": candidate.get("candidate_id", folder.name), "configuration": configuration,
            "chunk": chunk, "costs": None if spans is None else spans.get("choice"),
            "observed": observed(report) if report is not None else {}, "missing": missing}


def _form(costs, rows, position):
    return costs["c"] + costs["a"] * rows + costs["b"] * rows * (position + rows)


def project(parent, configuration, kv_tokens, headroom, limit=None, grace=None):
    """The candidate's prompt step at the run's context from its parent's records (parent_record): {state, detail,
    ...figures}. state: "same" (the chunk is the parent's), "unavailable" (a record lacks a figure; detail says
    which), "fits", "warned" (detail names what fails and the chunk that would not) or "refused" (a step no budget
    can shorten would pass the host's GPU watchdog). `limit`: the seconds a step may take before the host's watchdog
    risks a reset (crit_core.machine.step_time_limit, None where none resets the GPU); `grace`: the cancel grace a
    step ends inside (crit_plugins.steps.GRACE)."""
    from crit_plugins.memory import ARENA_SLACK
    from crit_plugins.steps import GRACE, QUANTUM
    grace = GRACE if grace is None else float(grace)
    child = chunk_of(configuration)
    if child is None:
        child = parent["chunk"]
    others = {plugin: [name for name in names if name != OPTION]
              for plugin, names in changed_options(parent["configuration"], configuration).items()}
    others = {plugin: names for plugin, names in others.items() if names}
    unprojected = ("; not projected, as no record of the parent times its steps under them: "
                   + ", ".join(f"{plugin} {', '.join(names)}" for plugin, names in others.items())) if others else ""
    base = {"chunk": child, "parent_chunk": parent["chunk"], "parent": parent["candidate_id"],
            **({"unprojected": others} if others else {})}
    if parent["chunk"] is not None and child == parent["chunk"]:
        return {**base, "state": "same", "detail": f"the prompt chunk is the parent's ({child} rows)" + unprojected}
    costs, seen = parent["costs"], parent["observed"]
    missing = list(parent["missing"])
    if parent["chunk"] is None:
        missing.append("the parent's prompt chunk")
    if child is None:
        missing.append("the candidate's prompt chunk")
    if missing:
        return {**base, "state": "unavailable",
                "detail": f"no projection of a {child}-row prompt step: {parent['candidate_id']}'s records lack "
                          + ", ".join(missing) + unprojected}
    rows, depth = int(child), max(0, int(kv_tokens) - int(child))
    deep = seen.get("prompt_tokens") or kv_tokens
    slowest = seen.get("slowest_seconds")
    if costs is not None:
        # The calibration's form, times what the parent's slowest full-context step took over the form at its own
        # chunk: the steps' word at depth (at least 1: the calibration's own word where the steps were faster)
        ratio, said = 1.0, "the calibration's form (the parent's report keeps no full-context step time)"
        if slowest is not None:
            predicted = _form(costs, parent["chunk"], max(0, deep - parent["chunk"]))
            if predicted > 0:
                ratio = max(1.0, slowest / predicted)
                said = (f"the calibration's form times {ratio:.2f}, what {parent['candidate_id']}'s slowest "
                        f"full-context step took ({slowest:.3f} s at {parent['chunk']} rows) over it")

        def step(span):
            return _form(costs, span, depth) * ratio
    elif slowest is not None:
        # No calibration recorded: the parent's slowest step scaled by the rows, its deep steps taken to have run
        # whole chunks (more than a step takes where a fixed part is paid once whatever its rows)
        ratio, said = None, (f"{parent['candidate_id']}'s slowest full-context step ({slowest:.3f} s, taken at its "
                             f"{parent['chunk']}-row chunk) scaled by the rows (its package records no spans "
                             "calibration)")

        def step(span):
            return slowest * span / parent["chunk"]
    else:
        return {**base, "state": "unavailable",
                "detail": f"no projection of a {child}-row prompt step: {parent['candidate_id']}'s records hold "
                          "neither a spans calibration nor a full-context step time" + unprojected}
    seconds = step(rows)
    # The parent's own chunk at this depth: a step no longer than it is one the parent's budget already served
    longer = seconds > step(int(parent["chunk"]))
    shortest = step(QUANTUM) if costs is not None else None
    bound = limit if limit is not None else grace
    fitting = next((r for r in range(rows // QUANTUM * QUANTUM, QUANTUM - 1, -QUANTUM) if step(r) <= bound), None)
    found = {**base, "seconds": round(seconds, 3), **({} if ratio is None else {"ratio": round(ratio, 3)}),
             "limit_seconds": limit,
             "grace_seconds": grace}
    problems, refused = [], False
    plugin, options = _model(configuration)
    untimed = (options.get(plugin) or {}).get(UNTIMED) in (0, 0.0)   # every span the chunk: no budget shortens it
    if limit is not None and seconds > limit and (longer or untimed):
        text = (f"a {rows}-row prompt step at the full context ({depth:,} tokens deep) is projected at {seconds:.2f} s, "
                f"past this host's GPU watchdog limit of {limit:.2f} s (Windows' TDR resets the GPU, lost until the "
                "machine restarts)")
        if untimed or (shortest is not None and shortest > limit):
            refused = True
            problems.append(text + (f": {UNTIMED} 0 sizes every span at the chunk, so no budget shortens it" if untimed
                                    else f": even a {QUANTUM}-row span is projected at {shortest:.2f} s, so no span "
                                    "the budget picks fits")
                            + (f". Set {OPTION} to {fitting} or less" if fitting else
                               ". Make the step's fixed part cheaper before a longer chunk"))
        else:
            problems.append(text + f": Core's budget shortens the deep spans to about {fitting} rows, so the chunk's "
                            f"gain stops short of the full context. {OPTION} {fitting} or less keeps it whole")
    elif seconds > grace and longer:
        problems.append(f"a {rows}-row prompt step at the full context ({depth:,} tokens deep) is projected at "
                        f"{seconds:.2f} s, past the {grace:g} s cancel grace: serve --check's full_context_prompt_step "
                        "fails unless Core's budget shortens the deep spans (it does where the spans adapt)"
                        + (f". {OPTION} {fitting} or less fits" if fitting else ""))
    arena, least = seen.get("arena_bytes"), seen.get("least_free_bytes")
    memory_said = "no step memory in the parent's report"
    if arena is not None and least is not None:
        per_row = float((costs or {}).get("m") or 0.0)
        if per_row > 0:
            projected = max(int(arena), int(per_row * rows * ARENA_SLACK))
            basis = f"{per_row / 2**10:,.0f} KiB a row (the calibration's)"
        else:
            projected = int(arena * rows / parent["chunk"])
            basis = "the parent's arena scaled by the chunks (no calibration's bytes a row recorded)"
        growth, spare = projected - int(arena), int(least) - int(headroom)
        found.update(arena_bytes=projected, parent_arena_bytes=int(arena), spare_bytes=spare)
        memory_said = (f"step arena {projected / 2**20:,.0f} MiB at {basis}, the parent's {arena / 2**20:,.0f} MiB with "
                       f"{spare / 2**20:,.0f} MiB above the headroom at its least-free step")
        if growth > max(0, spare):
            room = int(arena) + max(0, spare)
            most = (int(room / ARENA_SLACK / per_row) if per_row > 0 else int(room * parent["chunk"] / arena))
            most = most // QUANTUM * QUANTUM
            problems.append(f"the step arena grows by {growth / 2**20:,.0f} MiB to {projected / 2**20:,.0f} MiB, and "
                            f"{parent['candidate_id']} left {spare / 2**20:,.0f} MiB above the run's VRAM headroom at "
                            "its least-free step: step_memory fails unless a giver (an expert cache, a prompt cache) "
                            "gives that memory back"
                            + (f". {OPTION} {most} or less fits the parent's room" if most >= QUANTUM else ""))
    state = "refused" if refused else "warned" if problems else "fits"
    detail = (f"{rows}-row prompt step at {kv_tokens:,} tokens projected from {parent['candidate_id']} "
              f"({parent['chunk']} rows): {seconds:.2f} s by {said}; {memory_said}")
    if problems:
        detail += ". " + ". ".join(p.rstrip(". ") for p in problems if p)
    return {**found, "state": state, "detail": detail + unprojected}


def check(root, parent_id, configuration, kv_tokens, headroom, limit=None):
    """The projection of a candidate's configuration from its parent in the run at `root` (project), None without a
    parent or for an external one; raises ValueError where it refuses."""
    if parent_id is None:
        return None
    folder = Path(root) / "candidates" / parent_id
    if not (folder / "candidate.json").is_file():
        return None
    parent = parent_record(folder)
    if (parent["configuration"] or {}).get("engine") is not None or (configuration or {}).get("engine") is not None:
        return None
    found = project(parent, configuration, kv_tokens, headroom, limit)
    if found["state"] == "refused":
        raise ValueError("The candidate's prompt step is refused before a build: " + found["detail"])
    return found
