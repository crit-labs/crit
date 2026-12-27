"""A learned gate a pass damps what a loop's pass changes: the row after it is the row before it and a share of the difference.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `damp`
and composes the seam damp a layout's loop names (README.md)."""
from ..template.blocks import _tensor, row_sum, sigmoid
from ..template.loop import Seam


class Damp(Seam):
    """The seam of a loop whose every pass, the first included, is damped: with x the row a pass starts from and y the
    row its last layer leaves, the row after the pass is

        x + share * (y - x),   share = sigmoid(w . x / rms(x) + b)

    a number a token, by the pass's own w and b. Layout key (beside `block`): gates, the tensors' prefix under the
    decoder's (loop_damp_gates.), a pass's at <gates><pass>.weight [1][hidden] and .bias [1]."""

    name = "damp"
    tensors = 1   # the row the pass started from
    EPS = 2.0 ** -23   # FP32's: torch's rms_norm without one of its own

    def __init__(self, model, spec):
        super().__init__(model, spec)
        self.prefix = spec.get("gates") or "loop_damp_gates."
        if len(model.config.layer_passes) != 1:
            raise ValueError("model-template: damp has one gate a pass of one looped span, not of "
                             f"{len(model.config.layer_passes)}")
        self.passes = model.config.layer_passes[0][2]

    def names(self, prefix):
        return [f"{prefix}{self.prefix}{p}.{part}" for p in range(self.passes) for part in ("weight", "bias")]

    def load(self, prefix):
        self.gates = []
        for p in range(self.passes):
            weight, bias = (_tensor(self.m, f"{prefix}{self.prefix}{p}.{part}").float() for part in ("weight", "bias"))
            if weight.numel() != self.m.hidden or bias.numel() != 1:
                raise ValueError(f"model-template: {prefix}{self.prefix}{p} is {list(weight.shape)} and "
                                 f"{list(bias.shape)}, a gate over rows of {self.m.hidden} takes [1, "
                                 f"{self.m.hidden}] and [1]")
            self.gates.append((weight.reshape(-1), bias.reshape(-1)))

    def rows(self, x, held, crossing, ctx):
        if crossing.left is not None:
            weight, bias = self.gates[crossing.left]
            before = held[0].float()
            normed = self.m.norms.rms_norm(before, None, self.EPS)
            share = sigmoid(row_sum(normed * weight) + bias)[:, None]
            x = (before + share * (x.float() - before)).to(x.dtype)
        return x, (x.clone() if crossing.entered is not None else None,)


SEAMS = {Damp.name: Damp}
