"""fused-norms in the norms slot: the host form is the slot's FP64 rows (code/rows.py). The device form is crit's
kernel fused-norms for every call (Triton, one launch per call, built on this machine with the engine's tuning or its
default knobs), and where that kernel cannot be built here (no Triton or CUDA, crit's kernels package not installed)
torch-norms' arithmetic (code/torch_norms.py). No library kernel runs a call: FlashInfer's norms and activation
products are the kernel's yardstick (its bench), not a path of the plugin.

The fused forms (norms:fused: rms_norm_rope_pair, rope_pair, stream_add_norm, silu_gates, gated_add) are one launch of
the kernel where the separate calls, or torch's operations, take two or more; each output has the bits those give it.
silu_gates and gated_add on a kernel built before them are those calls and operations, and gated_add's sigmoid on a
kernel built before it had torch's bits is torch's sigmoid before the kernel's sum (facts: kernel_composes).

The choice of kernel or torch is made once, when the plugin is created, so a process never mixes the two."""
from functools import partial
from pathlib import Path

from crit_plugins.kernels import load_kernel

from .norms import rows, torch_norms

KERNEL = "fused-norms"


class FusedNorms(rows.Rows):
    def __init__(self, kernel):
        # A kernel package without every operation the plugin calls (a library older than the plugin) serves
        # none of them: the fused forms keep the separate calls' bits only from one
        # source, so the plugin runs torch-norms' arithmetic throughout and the facts say why.
        self.lacking = [name for name in torch_norms.OPERATIONS if kernel is not None and not hasattr(kernel, name)]
        if self.lacking:
            kernel = None
        self.kernel = kernel
        self.source = kernel if kernel is not None else torch_norms
        for name in torch_norms.OPERATIONS:
            setattr(self, name, getattr(self.source, name))
        # A fused form newer than the kernel built here is its separate calls, through this plugin's own operations
        # (the same bits either way), and the facts name it
        self.composed = [name for name in torch_norms.COMPOSED if kernel is not None and not hasattr(kernel, name)]
        for name in torch_norms.COMPOSED:
            setattr(self, name, getattr(torch_norms if kernel is None or name in self.composed else kernel, name))
        if kernel is not None and "silu_gates" in self.composed:
            self.silu_gates = partial(torch_norms.silu_gates, product=self.sigmoid_mul)
        # gated_add's sigmoid is torch's from a kernel that says so (GATED_ADD_EXACT); over one built before that,
        # torch's sigmoid and then the kernel's sum of the gate itself: the same bits, and the facts name it
        if kernel is not None and "gated_add" not in self.composed \
                and "sigmoid" not in getattr(kernel, "GATED_ADD_EXACT", ()):
            self.gated_add = torch_norms.sigmoid_apart(kernel.gated_add)
            self.composed.append("gated_add's sigmoid")
        # The projections' activation forms the kernel's row functions also write their rows in (quantize=form:
        # crit_plugins.quantized), none on the torch arithmetic or a kernel built before them
        self.quantize = tuple(getattr(kernel, "QUANTIZE", ())) if kernel is not None else ()

    def facts(self):
        """Which code serves the device form (the engine's facts carry it, beside the kernel's record: tuned, built or
        fallback)."""
        found = {"kernel": KERNEL if self.kernel is not None else "torch fallback"}
        if self.lacking:
            found["kernel_lacks"] = self.lacking
        if self.composed:
            found["kernel_composes"] = self.composed
        if self.quantize:
            found["quantize"] = list(self.quantize)
        return {"norms": found}

    def exactness(self):
        """The level its rows keep where crit's kernel runs them (crit_plugins.exactness): every structure of
        fused-norms is row-exact, its order set by the row's width alone, and decode and prompt calls run the same
        structures, so a prompt row has the bits of the same row decoded: exact, beside row-exact decode rows. The
        torch fallback states nothing."""
        return {"decode": "row-exact", "prompt": "exact"} if self.kernel is not None else {}


def create(context, options, parts):
    return FusedNorms(load_kernel(KERNEL, folder=Path(__file__).parent))
