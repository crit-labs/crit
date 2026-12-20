"""The engine fingerprint: one digest of everything that decides an engine's bits, which any state an engine keeps
beyond its process (the prompt cache's host and disk copies, crit_plugins.prompt_tiers.PromptTiers) is keyed by, so a
copy is only ever read back by an engine that computes the same rows.

It covers
- the weights: the checkpoint's config.json and, for every weight file, its name, size and safetensors header (the
  tensors' names, dtypes, shapes and offsets; a file's bytes are not read, so the digest costs milliseconds);
- the state representation and arithmetic the configuration asks for: the plugins' selection and every option;
- the kernel and arithmetic choices that change bits: the crit kernels the engine's plugins loaded with their sources
  and tunings (crit_plugins.kernels.loaded), the measured decisions it settled (crit_plugins.decisions' digest), the
  torch build and the device's compute capability.

engine_fingerprint() reads the kernels and decisions as they stand when it is called, so a reader asks once the
engine has loaded (PromptTiers takes a callable and resolves it at its first use). LoadContext.fingerprint() is the
engine's, the one copy every reader uses.
"""
import hashlib
import json
from pathlib import Path
import struct


def checkpoint_identity(model):
    """A digest of the checkpoint folder's config.json and its weight files' names, sizes and safetensors headers."""
    folder = Path(model)
    h = hashlib.sha256()
    config = folder / "config.json"
    if config.is_file():
        h.update(config.read_bytes())
    for path in sorted(folder.glob("*.safetensors")) + sorted(folder.glob("*.gguf")):
        size = path.stat().st_size
        h.update(f"{path.name}:{size}".encode())
        if path.suffix == ".safetensors":
            with path.open("rb") as source:
                head = source.read(8)
                if len(head) == 8:
                    length = struct.unpack("<Q", head)[0]
                    h.update(source.read(min(length, 1 << 26)))
        else:
            with path.open("rb") as source:
                h.update(source.read(1 << 20))
    return h.hexdigest()


def engine_fingerprint(model, configuration, device=None):
    """The fingerprint of the engine of `configuration` (its plugins' selection and options) over the checkpoint
    `model`, as its kernels and decisions stand now (hex digest)."""
    from . import decisions, kernels
    parts = {"weights": checkpoint_identity(model),
             "plugins": (configuration or {}).get("plugins", configuration or {}),
             "kernels": {name: {k: v for k, v in record.items() if k in ("source", "tuning", "shipped", "reason")}
                         for name, record in sorted(kernels.loaded().items())},
             "decisions": decisions.report().get("digest") if callable(getattr(decisions, "report", None)) else None}
    try:
        import torch
    except ImportError:   # no torch: a host engine
        parts["torch"] = None
    else:   # a CUDA device that cannot say its capability is the load's fault, not a fingerprint without it
        parts["torch"] = torch.__version__
        if device is not None and torch.device(device).type == "cuda":
            parts["capability"] = list(torch.cuda.get_device_capability(torch.device(device)))
    text = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


__all__ = ["checkpoint_identity", "engine_fingerprint"]
