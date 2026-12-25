"""crit core: build Core's native runtime, the crit_core_steps library every engine runs on (crit_core.native), where
Core's loader finds it without CRIT_CORE_STEP_LIBRARY (crit_core.native.step_library): in a crit checkout its
build/core-steps/<sys.platform>; for a crit installed from its wheel, which carries no C++, Core's source at the installed release's
tag (crit X.Y.Z is published from vX.Y.Z), fetched once into Core's cache and built there. The build also precompiles
the torch headers kernels' bindings include (crit_kernels.build.precompile_bindings), the part of a kernel build that
is the same on any GPU, and builds Core's other native pieces, the same for every engine on the machine (runtime):
its host libraries and its CUDA extensions for this machine's device. An engine's first start then compiles only what
its GPU and checkpoint need."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def library(folder):
    """The crit_core_steps file of this OS a build folder holds, or None."""
    from crit_core.native import STEP_LIBRARY_FILE
    for sub in (folder, folder / "Release"):
        if (sub / STEP_LIBRARY_FILE).is_file():
            return sub / STEP_LIBRARY_FILE
    return None


def source():
    """(Core's source folder, the build folder): this checkout's, else the installed release's in Core's cache,
    fetched with git at the release's tag when it is not there yet."""
    if (ROOT / "inference" / "core" / "CMakeLists.txt").is_file():
        from crit_core.native import STEP_BUILD
        return ROOT / "inference" / "core", ROOT / STEP_BUILD
    from crit_core.native import step_cache
    from . import __version__
    from .cli import REPOSITORY
    cache = step_cache()
    checkout = cache / "source"
    if not (checkout / "inference" / "core" / "CMakeLists.txt").is_file():
        git = shutil.which("git")
        if git is None:
            raise ValueError("crit core build fetches Core's source with git, which is not on PATH")
        cache.mkdir(parents=True, exist_ok=True)
        print(f"crit core: fetching Core's source, {REPOSITORY} at v{__version__}", file=sys.stderr, flush=True)
        if subprocess.run([git, "clone", "--quiet", "--depth", "1", "--branch", f"v{__version__}", "--",
                           REPOSITORY, str(checkout)]).returncode:
            raise ValueError(f"could not fetch {REPOSITORY} at v{__version__}")
    return checkout / "inference" / "core", cache / "build"


def build(build_type="Release", jobs=None):
    """Configure and build the crit_core_steps target (source()); returns the library's path. ValueError without
    CMake or git, or when the build fails (CMake's output is on the terminal)."""
    cmake = shutil.which("cmake")
    if cmake is None:
        raise ValueError("crit core build needs CMake 3.28 or newer and a C++20 compiler on PATH")
    core, folder = source()
    steps = [[cmake, "-S", str(core), "-B", str(folder), f"-DCMAKE_BUILD_TYPE={build_type}"],
             [cmake, "--build", str(folder), "--config", build_type, "--target", "crit_core_steps",
              "--parallel", *([str(jobs)] if jobs else [])]]
    for step in steps:
        if subprocess.run(step).returncode:
            raise ValueError("Core's build failed: " + " ".join(step))
    built = library(folder)
    if built is None:
        raise ValueError(f"Core's build finished without a crit_core_steps library in {folder}")
    bindings()
    runtime()
    return built


def bindings():
    """Precompile the torch headers kernels' bindings include (crit_kernels.build.precompile_bindings), saying so;
    a machine without them (no torch, no GCC, Windows) builds its kernels as before."""
    if str(ROOT / "kernels") not in sys.path and (ROOT / "kernels" / "crit_kernels").is_dir():
        sys.path.insert(0, str(ROOT / "kernels"))
    try:
        from crit_kernels.build import precompile_bindings
        header = precompile_bindings()
    except Exception:  # noqa: BLE001 - optional: kernels' bindings parse torch's headers themselves
        header = None
    if header is not None:
        print(f"crit core: precompiled the torch headers kernels' bindings include ({header}.gch)", file=sys.stderr,
              flush=True)
    return header


def runtime():
    """Build Core's native pieces beside crit_core_steps, saying so: its host libraries (crit_plugins.native.
    core_libraries: the host's pool, the device allocator) and its CUDA extensions for this machine's device
    (crit_plugins.extensions.core_extensions: the rounds' clock and steps, captured graphs' copies as launches;
    crit_plugins.host.handoff_module). They are
    Core's, the same for every engine here, so a first start finds them built where it compiled them beside its
    kernels (about 40 s of CPU, nearly all of it torch's headers). A machine without a compiler, a CUDA toolkit or a
    device builds what it can, and says what it left and why; a load builds the rest where it needs it. Returns the
    names built."""
    found, left = [], []
    try:
        from crit_plugins.native import core_libraries
        for name, why in core_libraries().items():
            (found if why is None else left).append(name if why is None else f"{name} ({why})")
    except Exception as error:  # noqa: BLE001 - optional: a load builds them where they are missing; said below
        left.append(f"Core's host libraries ({type(error).__name__}: {error})")
    try:
        from crit_plugins.extensions import core_extensions
        found += [name for name, built in core_extensions().items() if built]
        from crit_plugins.host import handoff_module
        handoff_module()
        found.append("crit_host_handoff")
    except Exception as error:  # noqa: BLE001 - no torch, toolkit or device here: a load builds them; said below
        left.append(f"Core's CUDA extensions ({type(error).__name__}: {error})")
    if found:
        print(f"crit core: built Core's native pieces for this machine ({', '.join(found)})", file=sys.stderr,
              flush=True)
    if left:
        print("crit core: not built here, a load builds them where it can: " + "; ".join(left)[:4000],
              file=sys.stderr, flush=True)
    return found


def parser():
    result = argparse.ArgumentParser(prog="crit core", description=__doc__)
    subs = result.add_subparsers(dest="command", required=True)
    sub = subs.add_parser("build", help="Build crit_core_steps where Core's loader finds it (a checkout's build/core-steps/<platform>, else Core's cache)")
    sub.add_argument("--build-type", default="Release", help="CMake build type (default Release)")
    sub.add_argument("--jobs", type=int, help="Parallel build jobs (default: CMake's)")
    subs.add_parser("where", help="Print the crit_core_steps library Core's loader would load, or exit 1")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        import crit_core  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))
    if args.command == "where":
        from crit_core.native import step_library
        found = step_library()
        if not found:
            print("crit_core_steps is not built: run crit core build", file=sys.stderr)
            return 1
        print(found)
        return 0
    try:
        built = build(args.build_type, args.jobs)
    except ValueError as exc:
        print("error: " + str(exc), file=sys.stderr)
        return 1
    print(built)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
