"""crit runs: what runs' records say together, read from any run, old ones too.

  crit runs backlog [PATH ...] [--json] [--top N]   what runs learned about crit, counted by kind, slot, plugin,
                                                    kernel, check, scenario, GPU and architecture, most frequent first
  crit runs starts [PATH ...] [--json]              whether starting from an engine (--onto, --from-engine) pays:
                                                    hours, tokens, USD and candidates to the first qualifying one

PATH is a run, a workspace or any folder above them (default: PROJECT/runs); runs are found up to four levels down.
"""
import argparse
import json
from pathlib import Path
import sys

from crit.cli import default_project


def parser():
    parser = argparse.ArgumentParser(prog="crit runs", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=default_project(),
                        help="crit checkout whose runs/ is the default path")
    subs = parser.add_subparsers(dest="action", required=True)
    sub = subs.add_parser("backlog", help="What runs learned about crit (their feedback records, or what an older "
                                          "run's records hold), most frequent first")
    sub.add_argument("paths", nargs="*", type=Path, metavar="PATH")
    sub.add_argument("--json", action="store_true", help="The whole report as JSON, every item with its run")
    sub.add_argument("--top", type=int, default=10, help="Values listed per group in the text (default: %(default)s)")
    sub = subs.add_parser("starts", help="Whether starting from an engine pays: runs by start, their costs and "
                                         "candidates to the first qualifying one")
    sub.add_argument("paths", nargs="*", type=Path, metavar="PATH")
    sub.add_argument("--json", action="store_true", help="The whole report as JSON")
    return parser


def main(argv=None):
    args = parser().parse_args(argv)
    paths = args.paths or [args.project / "runs"]
    if args.action == "backlog":
        from .backlog import aggregate, text
        report = aggregate(paths)
        lines = text(report, args.top)
    else:
        from .starts import compare, text
        report = compare(paths)
        lines = text(report)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
