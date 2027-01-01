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

from crit_plugins.fused import Routes, joined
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
        # The calls a projection may fuse into its own launch with their bits (crit_plugins.fused): the kernel's, none
        # on the torch arithmetic, a kernel built before them or a fused form this kernel composes
        self.fusable = tuple(h for h in getattr(kernel, "FUSABLE", ()) if h not in self.composed
                             and not (h == "gated_add" and "gated_add's sigmoid" in self.composed)) \
            if kernel is not None else ()
        # A row handed over as an experts block's routes (crit_plugins.fused's Routes): stream_add_norm combines them
        # in its launch where the kernel lists routes (routed_stream_add_norm, the combine's bits), every call their
        # combined rows otherwise
        self._stream_add_norm, self._stream_add = self.stream_add_norm, self.stream_add
        self.stream_add_norm, self.stream_add = self._routed_add_norm, self._routed_add

    def _routed_add_norm(self, streams, x, weights, weight, eps, offset=0.0, out_dtype=None, out=None, **quantize):
        if isinstance(x, Routes):
            if "routes" in self.fusable:
                quantize.pop("rows", None)   # its launch writes them
                return self.kernel.routed_stream_add_norm(streams, x.parts(), weights, weight, eps, offset, out_dtype,
                                                          out, **quantize)
            x = x.join()
        return self._stream_add_norm(streams, x, weights, weight, eps, offset, out_dtype, out, **quantize)

    def _routed_add(self, streams, x, weights=None, keep=None):
        return self._stream_add(streams, joined(x), weights, keep)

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
        if self.fusable:
            found["fusable"] = list(self.fusable)
        return {"norms": found}

    def exactness(self):
        """The level its rows keep (crit_plugins.exactness). On crit's kernel every structure of fused-norms is
        row-exact, its order set by the row's width alone, and decode and prompt calls run the same structures, so a
        prompt row has the bits of the same row decoded: exact, beside row-exact decode rows. The torch fallback
        keeps the same levels (torch_norms.EXACTNESS: each row's bits its own, decode and prompt rows one call)."""
        return dict(torch_norms.EXACTNESS)


def create(context, options, parts):
    return FusedNorms(load_kernel(KERNEL, folder=Path(__file__).parent))
