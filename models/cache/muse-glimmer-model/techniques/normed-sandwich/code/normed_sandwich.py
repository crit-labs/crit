"""The sandwich residual (each block between two norms) with the embedding rows normed without a weight before
layer 0, the norms after each block at their own epsilon (the config's post_norm_eps), and a final norm of plain
weights (offset 0) where the layer norms are zero-centred (the layout's norm_offset 1).

A model technique of the muse-glimmer-model package (models/cache/README.md, a family's own pieces): its manifest
mounts this code as its source `normed_sandwich`, the residual normed-sandwich."""
from ..core.sandwich.sandwich import Sandwich


class NormedSandwich(Sandwich):
    """The sandwich residual of the family: the embedding rows normed (no weight) before layer 0, the norms after a
    block at `post_eps` (the config key, post_norm_eps), the final norm's weights plain (offset 0). Layout keys
    beside Sandwich's: post_eps."""

    name = "normed-sandwich"

    def __init__(self, model, spec):
        super().__init__(model, spec)
        self.post_eps = float(model.setting(spec.get("post_eps", "post_norm_eps")) or model.eps)
        self.unit = None

    def load(self, prefix):
        super().load(prefix)
        m = self.m
        self.unit = m.torch.ones(m.hidden, dtype=m.torch.float32, device=m.device)

    def begin(self, layers, x, ctx):
        (x,) = super().begin(layers, x, ctx)
        return (self.m.norms.rms_norm(x, self.unit, self.m.eps, offset=0.0),)

    def _added(self, x, y, weight):
        m = self.m
        normed = m.norms.rms_norm(y.to(x.dtype), weight, self.post_eps, offset=m.norm_offset)
        return (x.float() + normed.float()).to(x.dtype)

    def end(self, layers, state, ctx):
        h = self.m.norms.rms_norm(state[0], self.final, self.m.eps, offset=0.0)
        return h, h

    def exactness(self):
        return {}


RESIDUALS = {NormedSandwich.name: NormedSandwich}
