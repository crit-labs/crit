"""Record an engine's measured decisions: `crit plugins decisions`.

A plugin that chooses between two ways by timing them at load (crit_plugins.decisions) can choose otherwise in the
next process. This command loads the package's engine twice: the first load pays what only a first load does (stores
built, the checkpoint's pages read cold, kernels compiled) and its measurements are dropped; the second, warm load lets
every such decision measure, and what it decided is written to a record inside the package, each decision with how it
was measured. The configuration's "decisions" names that file (the command names it there when the record is
inside the package and the configuration names none), and every later load replays it instead of timing again, so
the package Eval measures decides as the package served does. A package without a record times its decisions at each
load: a timed draft width policy (`rate`) then picks other widths from one load to the next. Beside it goes the
kernels' record (crit_plugins.kernels.carry, kernel-record.json): the matrices the engine loaded, the order it asked
for its kernels and the CUDA variants they compiled, so a first start of the package on another machine builds its
kernels as a later start does.

Run it on the machine and model the engine serves, with nothing else on the device, before the candidate is sealed.
A decision's key (the device, the shapes, the options that bound it) is recorded with it: on another device or
model the record does not answer and the decision is measured there, which the engine's telemetry says
("decisions": "measured")."""
import json
import sys
from pathlib import Path

DEFAULT = "decisions.json"


def record(package, model, context=None, out=None, log=None):
    """Load the engine twice with no record, so every decision measures on a warm load, and write the second load's
    record. Returns {"path", "rows": the decisions, "named": whether the configuration names the file}."""
    from crit_core.engine import load, read_configuration
    from crit_plugins import decisions
    say = log or (lambda text: None)
    package = Path(package)
    configuration = read_configuration(package)
    name = configuration.get("decisions")
    path = Path(out) if out else package / (name if isinstance(name, str) else DEFAULT)
    fresh = {**configuration, "decisions": None}   # no record at all: every decision measures
    say("loading the engine once to warm it (its measurements are dropped)")
    load(package, model, fresh, context_tokens=context).close()
    say("loading it again, warm: its decisions are the record")
    engine = load(package, model, fresh, context_tokens=context)
    try:
        rows = engine.policy.decisions.report()["decisions"]   # what this engine settled (crit_plugins.policy)
    finally:
        engine.close()
    decisions.write(path, rows)
    named = isinstance(name, str) and (package / name).resolve() == path.resolve()
    if not named and name is None:
        named = name_record(package, path)
    # The kernels' record beside it: the matrices and CUDA variants the loads recorded, so a first start of the
    # package elsewhere builds what a later start does (crit_plugins.kernels.carry)
    from crit_plugins.kernels import CARRIED, carry
    inside = path.resolve().is_relative_to(package.resolve())
    kernels = carry(package if inside else path.with_name(CARRIED))
    return {"path": path, "rows": rows, "named": named, "kernels": kernels}


def name_record(package, path):
    """Name the record at path in the package's configuration.json ("decisions": its path inside the package), so
    every load replays it. Returns whether it did: not for a record outside the package, nor where the configuration
    already names a record (the user's choice)."""
    from crit_core.engine import CONFIGURATION, read_configuration
    package = Path(package)
    try:
        relative = Path(path).resolve().relative_to(package.resolve())
    except ValueError:
        return False
    configuration = read_configuration(package)
    if configuration.get("decisions") is not None:
        return False
    configuration["decisions"] = relative.as_posix()
    (package / CONFIGURATION).write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    return True


def render(found):
    rows = found["rows"]
    lines = [f"{len(rows)} decision{'s' if len(rows) != 1 else ''} recorded in {found['path']}"]
    for row in rows:
        lines.append(f"  {row['plugin']}.{row['name']} = {json.dumps(row['choice'])}   "
                     f"measured {json.dumps(row['measurement'])}")
    if not rows:
        lines.append("  no plugin of this engine decides by a measurement: it needs no record")
    elif not found["named"]:
        relative = found["path"].name
        lines.append(f'add "decisions": "{relative}" to the package\'s configuration.json so every load replays it')
    if found.get("kernels"):
        lines.append(f"the kernels' record (the matrices, kernel order and CUDA variants a first start builds for) in "
                     f"{found['kernels']}")
    return "\n".join(lines)


def main(args):
    found = record(args.package, args.model, args.context, args.out,
                   log=lambda text: print(text, file=sys.stderr, flush=True))
    print(render(found))
    return 0


def add_parser(subs):
    sub = subs.add_parser("decisions", help="Record the choices an engine's plugins take from a measurement at load "
                                            "(who computes a missed expert, ...), so every process of the package "
                                            "decides alike")
    sub.add_argument("package", type=Path, help="The engine's package (its plugins/ and configuration.json)")
    sub.add_argument("--model", type=Path, required=True, help="The checkpoint folder")
    sub.add_argument("--context", type=int, help="The context tokens the engine serves (default: the engine's own)")
    sub.add_argument("--out", type=Path, help=f"The record to write (default: the file the configuration's "
                                              f"\"decisions\" names, else PACKAGE/{DEFAULT})")
    return sub
