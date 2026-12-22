"""crit hub report OWNER/NAME RESULT.json --hub CHECKOUT --by ACCOUNT: add a crit Eval result of an installed engine
(crit bench writes one) to the engine's card in a crit-hub checkout, for a pull request to crit-hub.

It checks that the result measured this engine's route as installed (its label names the route and its route
digest), at the source commit the checkout's card pins (a result describes the commit it was measured on), then runs crit-hub's own tools/add_result.py in the checkout: the
result file goes into the engine's evidence/ as the next crit-eval-N.json, and the card gets it as a reproduction
of the GPU and model it measured or as a new result, its README and charts rendered again and the folder checked.
"""
import argparse
from pathlib import Path
import subprocess
import sys

from crit.card import CARD, read_card
from crit.cli import default_project
from crit.records import read_json

from .cli import log
from crit.engine.store import EngineStore, engine_id


def report(engine, result_path, hub, by, store, gpu=None, model=None, route=None):
    """Add the result of the engine's route `route` (a route key; default: its default route) to the checkout's card;
    returns add_result.py's exit code."""
    engine = engine_id(engine)
    hub = Path(hub).expanduser().resolve()
    folder = hub / "engines" / engine
    tool = hub / "tools" / "add_result.py"
    if not (folder / CARD).is_file() or not tool.is_file():
        raise ValueError(f"{hub} is not a crit-hub checkout with engines/{engine}/ and tools/add_result.py")
    card = read_card(folder / CARD)
    from .bench import result_label
    installed = store.open(engine)
    route = installed.route(route or installed.record["default"])
    result = read_json(Path(result_path), max_bytes=256 << 20)
    revision = (route["origin"].get("source") or {}).get("revision")
    if not revision:
        raise ValueError(f"{engine}'s route {route['route']} was not installed from crit-hub (crit pull): it has no "
                         "card to report to")
    if result.get("server") != f"crit serve --engine {engine}" or result.get("label") != result_label(engine, route):
        raise ValueError(f"{result_path} is not a crit bench result of {engine}'s route {route['route']} as "
                         f"installed (its server is {result.get('server')!r}, its label {result.get('label')!r}, "
                         f"expected {result_label(engine, route)!r})")
    if (card.get("source") or {}).get("revision") != revision:
        raise ValueError(f"The checkout's card pins {engine}'s source at {(card.get('source') or {}).get('revision', '')[:12]}, "
                         f"the installed engine was built from {revision[:12]}: a result describes the commit it was "
                         "measured on (crit pull --force installs the card's commit)")
    command = [sys.executable, "-B", str(tool), str(folder), str(Path(result_path).resolve()), "--by", by]
    command += ["--gpu", gpu] if gpu else []
    command += ["--model", model or route["model"]]
    log(f"crit hub report: {' '.join(command[1:])}")
    return subprocess.run(command, cwd=hub).returncode


def parser():
    """The arguments of crit hub (crit mcp offers its tools from them)."""
    parser = argparse.ArgumentParser(prog="crit hub", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("report", help="Add a crit bench result to the engine's card in a crit-hub checkout")
    add.add_argument("engine", metavar="OWNER/NAME", help="The installed engine the result measured")
    add.add_argument("result", type=Path, help="The crit Eval result file crit bench wrote")
    add.add_argument("--hub", type=Path, required=True, help="Your crit-hub checkout (a fork, for the pull request)")
    add.add_argument("--by", required=True, help="Your GitHub account: who measured it")
    add.add_argument("--gpu", help="The GPU id, when the result's device does not name it (e.g. rtx5090)")
    add.add_argument("--model", help="The card's model id (default: the route's)")
    add.add_argument("--route", metavar="ROUTE", help="The installed route the result measured, MODEL or MODEL:NAME (default: the "
                                                            "engine's default route)")
    add.add_argument("--store", type=Path, help="Engine store (default: PROJECT/engines)")
    add.add_argument("--project", type=Path, default=default_project(),
                     help="crit checkout whose engines/ is the default store (default: this checkout); a crit "
                          "installed without a checkout takes any folder (default: the current one)")
    return parser


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    try:
        code = report(args.engine, args.result, args.hub, args.by, EngineStore(args.store or args.project / "engines"),
                      args.gpu, args.model, args.route)
    except (ValueError, OSError, KeyError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        return 1
    if code == 0:
        log(f"crit hub report: commit engines/{engine_id(args.engine)}/ in {args.hub} and open a pull request to crit-hub")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
