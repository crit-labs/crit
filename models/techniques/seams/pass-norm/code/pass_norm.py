"""The decoder's final norm between the passes of a loop: a pass reads the row the pass before would have given the head.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `pass_norm`
and composes the seam pass-norm a layout's loop names (README.md)."""
from ..template.loop import Seam


class PassNorm(Seam):
    """The seam of a loop whose every pass ends in the decoder's final norm: between two passes the running row becomes

        x = norm(x)        the residual's final norm, the weight the head's row is normed with

    and the last pass's row takes it where every decoder does, ahead of the head. Layout key (beside `block`): unless,
    the config key that switches the norm off where it is true (the rows then go into the next pass as they are)."""

    name = "pass-norm"

    def __init__(self, model, spec):
        super().__init__(model, spec)
        self.off = bool(model.setting(spec["unless"])) if spec.get("unless") else False

    def rows(self, x, held, crossing, ctx):
        if self.off or not crossing.entered:
            return x, held
        return self.m._norm(x, self.m.residual.final), held


SEAMS = {PassNorm.name: PassNorm}
