"""Compile an engine's kernels into its package: `crit plugins compile`.

An engine compiles its kernels at its first start on a machine: crit's kernels with nvcc and Triton's kernels with
Triton (a 35B MoE engine: 13 and 112 of them, most of its 100 s first start). Each engine is built for one GPU, so the
end of its build can compile them for good: this command loads the package's engine once on the GPU it is for and
writes every build that load used into the package's compiled/ (crit_plugins.kernels.carry_compiled), beside the
kernels' record (kernel-record.json). A first start of the package then copies them into the machine's caches
instead of compiling them. A build's name holds everything it depends on (its sources and tuning, torch, CUDA,
Python, the OS and the GPU), and Triton names its compiles the same way, so a machine with another GPU, crit, torch
or Triton finds none of them under the names it looks for and compiles its own, as before.

Run it at the end of an engine's build, on the machine it serves, before the package is published; again after
crit, torch or Triton change. A sealed candidate's package stays as it is: give it --out (a folder beside the run's
summary), and the package published from it carries that folder as compiled/.
"""
import sys
from pathlib import Path


def compile_package(package, model, context=None, out=None, log=None):
    """Load the package's engine once and write the compiled kernels it used into `out` (default PACKAGE/compiled),
    and the kernels' record into the package (unless `out` is given). Returns {"path", "compiled": compiled.json's
    content, "record": the record's path or None, "bytes"}."""
    from crit_core.engine import load
    from crit_plugins.kernels import COMPILED, carry, carry_compiled
    say = log or (lambda text: None)
    package = Path(package)
    path = Path(out) if out else package / COMPILED
    say("loading the engine (its kernels compile where this machine has not built them yet)")
    engine = load(package, model, context_tokens=context)
    try:
        record = None if out else carry(package)
        made = carry_compiled(path)
    finally:
        engine.close()
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return {"path": path, "compiled": made, "record": record, "bytes": size}


def render(found):
    made = found["compiled"]
    return "\n".join([
        f"{len(made['kernels'])} kernel builds and {made['triton_entries']} Triton compiles in {found['path']} "
        f"({found['bytes'] / 2**20:.0f} MiB)",
        f"made on {made['device']} (compute capability {made['capability']}), {made['platform']}, Python "
        f"{made['python']}, torch {made['torch']} (CUDA {made['cuda']}), Triton {made['triton']}"]
        + ([f"the kernels' record in {found['record']}"] if found.get("record") else []))


def main(args):
    found = compile_package(args.package, args.model, args.context, args.out,
                            log=lambda text: print(text, file=sys.stderr, flush=True))
    print(render(found))
    return 0


def add_parser(subs):
    sub = subs.add_parser("compile", help="Compile an engine's kernels into its package for the GPU it is built for, so "
                                          "its first start there compiles none")
    sub.add_argument("package", type=Path, help="The engine's package (its plugins/ and configuration.json)")
    sub.add_argument("--model", type=Path, required=True, help="The checkpoint folder")
    sub.add_argument("--context", type=int, help="The context tokens the engine serves (default: the engine's own)")
    sub.add_argument("--out", type=Path, help="Write the compiled kernels here instead of PACKAGE/compiled (a sealed "
                                              "package's: the package published from it carries the folder as "
                                              "compiled/)")
    return sub
