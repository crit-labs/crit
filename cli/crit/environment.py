"""What an engine is measured in beside its package, as a measurement's key holds it (crit.measurements): another crit,
library, driver or switch is another measurement of the same package.

One digest or value a field, so a refused reuse names what changed (`environment.crit`, `environment.variables`):

- `crit`: every file of crit's packages, the kernels' sources and Core's native library, by content. A version says too
  little: a checkout changes between two releases.
- `python`, `libraries`: the interpreter, and every installed distribution with its version (torch's names its CUDA).
- `gpus`, `machine`: each GPU's name, memory and driver; the system, the processor and the memory.
- `compiler`: the nvcc that builds kernels.
- `variables`: the environment variables the device's libraries and crit read (VARIABLES), by name and value.
- `settings`: the project's settings.toml.
- `files`: the model folder's files, and those of any other path the engine's configuration names, by size and
  modification time as Core's start record takes them (crit_core.start_record): a checkpoint is too large to hash for
  each Eval, and Eval's model identity does not read its weights.

Nothing here says that an environment is a good one, only whether it is the same one. What cannot be read is None."""
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import shutil

from crit.records import digest, file_sha

PACKAGES = ("crit", "crit_core", "crit_plugins", "crit_api", "crit_kernels", "crit_models")
VARIABLES = ("CRIT_", "CUDA_", "NVIDIA_", "PYTORCH_", "TORCH_", "TRITON_", "OMP_", "MKL_", "KMP_", "OPENBLAS_", "LD_",
             "HIP_", "ROCR_", "HSA_")
READERS = 16


def environment(model, configuration, project):
    """The environment (module docstring) an engine with `configuration` runs `model` in, from `project`'s settings."""
    from crit_eval.run import host
    gpus, system, settings = host.gpus(), host.operating_system(), Path(project) / "settings.toml"
    memory = host.host_memory()[0]
    return {"crit": code(), "python": platform.python_version(), "libraries": digest(libraries()),
            "gpus": [[gpu["name"], gpu["memory_total_bytes"], gpu["driver"]] for gpu in gpus] if gpus else None,
            "machine": digest([system, host.cpu(), round(memory / (1 << 30)) if memory else None]),
            "compiler": compiler(),
            "variables": digest(sorted([name, value] for name, value in os.environ.items()
                                       if name.startswith(VARIABLES))),
            "settings": file_sha(settings) if settings.is_file() else None,
            "files": digest([_stat(path) for path in (Path(model), *named_paths(configuration))])}


def code():
    """The digest of crit's own code as this process and the engines it starts import it."""
    from crit_core.native import step_library
    from crit_kernels.build import search_roots
    roots = {Path(importlib.util.find_spec(name).origin).resolve().parent for name in PACKAGES}
    roots |= {Path(root).resolve() for root in search_roots()}
    roots = sorted(root for root in roots if not any(root != other and root.is_relative_to(other) for other in roots))
    library = step_library()
    with ThreadPoolExecutor(READERS) as pool:   # a thousand small files, read one by one in seconds
        rows = [[root.name, [path.relative_to(root).as_posix() for path in files], list(pool.map(file_sha, files))]
                for root in roots for files in (_files(root),)]
    return digest([rows, file_sha(Path(library)) if library else None])


def libraries():
    """[[name, version]] of the installed distributions."""
    return sorted({(str(found.metadata["Name"]).lower(), str(found.version)) for found in
                   importlib.metadata.distributions()})


def compiler():
    """The nvcc on this machine (CUDA_HOME's, else PATH's) by its path, size and modification time; None without one."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    found = shutil.which("nvcc", path=str(Path(home) / "bin")) if home else None
    found = found or shutil.which("nvcc")
    return digest(_stat(Path(found).resolve())) if found else None


def named_paths(configuration):
    """The files and folders a configuration names by their absolute path (a drafter's folder): its strings, wherever
    they stand in it."""
    values, found = [configuration], []
    while values:
        value = values.pop()
        if isinstance(value, dict):
            values += value.values()
        elif isinstance(value, (list, tuple)):
            values += value
        elif isinstance(value, str) and len(value) < 4096 and "\0" not in value:
            path = Path(value)
            if path.is_absolute() and path != Path(path.anchor) and path.exists():   # "/" names no file of an engine
                found.append(path)
    return sorted(set(found))


def _files(root):
    found = []
    for folder, below, files in os.walk(root, followlinks=True):   # asks no file for its stat, as rglob would
        below[:] = [name for name in below if name != "__pycache__"]
        found += [Path(folder, name) for name in files]
    return sorted(found)


def _stat(path):
    """[path, [[file, size, modification time]]] of a file, or of the files under a folder."""
    files = _files(path) if path.is_dir() else [path]
    return [path.as_posix(), [[file.relative_to(path).as_posix(), info.st_size, info.st_mtime_ns]
                              for file in files if file.is_file() for info in (file.stat(),)]]
