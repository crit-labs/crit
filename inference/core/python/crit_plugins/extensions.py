"""Core's own CUDA extensions: the small kernels Core launches itself, beside the plugins' (a round's clock and
bookkeeping, a captured graph's copies as launches and the weights it reads ahead). They are the same for every engine on
the machine."""
import os

_BUILT = {}   # name -> the module, or None where it does not build here
_WHY = {}   # name -> why it does not
# name -> its sources beside this module, the kernels (.cu, the CUDA compiler) apart from the torch module (.cpp, the
# host compiler: torch's extension headers through the CUDA compiler took a minute)
CORE_EXTENSIONS = {"crit_round_clock": ("round_clock.cu", "round_clock_module.cpp"),
                   "crit_round_steps": ("round_steps.cu", "round_steps_module.cpp"),
                   "crit_graph_passes": ("graph_copies.cu", "graph_reads.cu", "graph_passes_module.cpp")}


def core_extension(name):
    """The extension `name`, built once a process, or None where it does not build."""
    if name not in _BUILT:
        from pathlib import Path
        from .native import NativeUnavailable, extension
        here = Path(__file__).resolve().parent
        try:
            _BUILT[name] = extension(name, [here / source for source in CORE_EXTENSIONS[name]])
        except NativeUnavailable as error:
            _BUILT[name], _WHY[name] = None, str(error).splitlines()[0][:300]
    return _BUILT[name]


def core_extensions():
    """Every extension for this machine's device, built where it is not yet: {name: None, or why it is unavailable}. crit core build builds them once an install; a load builds the ones it finds missing
    (build_core_extensions)."""
    return {name: None if core_extension(name) is not None else _WHY.get(name, "it does not build here")
            for name in CORE_EXTENSIONS}


def build_core_extensions():
    """Builds the extensions on a thread of their own, beside the kernels a first start builds
    (crit_plugins.kernels.prebuild), so the first round does not wait for them; core_extension then finds them built.
    The thread and its compilers run at the lowest priority (Linux: a thread's own): the round needs them once the
    weights are loaded, and the kernels the weights wait for have the CPU first. Returns its Future."""
    from .host import current

    def build():
        if hasattr(os, "nice"):
            try:
                os.nice(19)
            except OSError:
                pass
        for name in CORE_EXTENSIONS:
            try:
                core_extension(name)
            except Exception:  # noqa: BLE001 - the round that asks for it builds it again and says why
                _BUILT.pop(name, None)
    return current().background("crit", "core-extensions").once(build)
