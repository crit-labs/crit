"""expert-offload's own modules for its tests, imported as an engine's plugin loads them: the code folder as a package
(module("expert_cache")), and the folders the plugin takes as sources (source("arithmetic"))."""
import importlib
import json
from pathlib import Path
import sys
import types

PLUGIN = Path(__file__).resolve().parents[1]
SOURCES = json.loads((PLUGIN / "plugin.json").read_text(encoding="utf-8"))["sources"]


def source(name):
    """The package of one of the plugin's sources."""
    full = f"expert_offload_tested.{name}"
    if full not in sys.modules:
        for key, folder in (("expert_offload_tested", PLUGIN), (full, (PLUGIN / SOURCES[name]).resolve())):
            if key not in sys.modules:
                package = types.ModuleType(key)
                package.__path__ = [str(folder)]
                sys.modules[key] = package
    return sys.modules[full]


def module(name, of="offload"):
    """A module of the plugin's code, or of a source of it."""
    return importlib.import_module(f"{source(of).__name__}.{name}")


def cache(layers, experts, layout, slots, device, store, **options):
    """An ExpertCache as expert-offload makes one."""
    return module("expert_cache").ExpertCache(layers, experts, layout, slots, device, store, **options)
