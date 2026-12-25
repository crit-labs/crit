"""The engine fingerprint: one digest of everything that decides an engine's bits, which any state an engine keeps
beyond its process (the prompt cache's host and disk copies, crit_plugins.prompt_tiers.PromptTiers) is keyed by, so a
copy is only ever read back by an engine that computes the same rows.

It covers
- the weights: the checkpoint's identity as Core's description gives it (crit_core.model.open_model: the config and
  every weight file wherever the checkpoint keeps it, with its size, modification time and header);
- the state representation and arithmetic the configuration asks for: the plugins' selection and every option;
- the kernel and arithmetic choices that change bits: the crit kernels the engine's plugins loaded with their sources
  and tunings (crit_plugins.kernels.loaded), the measured decisions it settled (crit_plugins.decisions' digest), the
  torch build and the device's compute capability.

engine_fingerprint() reads the kernels and decisions as they stand when it is called. LoadContext.fingerprint() is the
engine's, the one copy every reader uses: None until the engine has settled them (PromptTiers asks until it is told).
"""
import hashlib
import json

from crit_core.model import open_model


def engine_fingerprint(model, configuration, device=None):
    """The fingerprint of the engine of `configuration` (its plugins' selection and options) over the checkpoint
    `model`, as its kernels and decisions stand now (hex digest)."""
    from . import decisions, kernels
    parts = {"weights": open_model(model).identity,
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


__all__ = ["engine_fingerprint"]
