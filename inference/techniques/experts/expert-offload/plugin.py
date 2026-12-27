"""expert-offload in the experts slot: routed experts of any size against the device, placed and computed by a decision
tree instead of an engine's wiring (code/offload.py). Host form: the reference block over the expert_source's
matrices. Device form: begin(), load() per expert, open() after the model's pools, forward() per routed layer."""
from importlib import import_module
from pathlib import Path

from .offload import offload

HERE = Path(__file__).resolve().parent


def create(context, options, parts):
    from . import arithmetic, grouped, quantized, reference
    code = {"grouped_bundles": import_module(f"{grouped.__name__}.bundles"),
            "prompt_items": import_module(f"{grouped.__name__}.prompt_items"),
            "reference": import_module(f"{reference.__name__}.reference"),
            "arithmetic": arithmetic, "quantized": Path(quantized.__path__[0]), "folder": HERE}
    return offload.ExpertOffload(parts["expert_source"], parts.get("placement"), options, code, context)
