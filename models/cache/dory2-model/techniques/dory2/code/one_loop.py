"""Dory 2 drafting for itself: the model at one loop, over the states of the model at all of its loops.

A Dory 2.0 checkpoint runs at any number of loops, each its own conditioning (progress 1 and budget 1 / the most loops
at one loop), so its one-loop model is a drafter that needs no other weights. It needs no states of its own either:
its layers are the full model's input block, first pass and output block, and it reads the recurrent states, the
convolution windows and the keys and values those layer applications committed. Drafting depth d runs the columns
[pending token, drafts 0 .. d - 1] from the committed frontier, as a verify of d + 1 columns does, and reads the last
one's logits. The verify after it writes the same positions' keys and values and the recurrence's stash again, so a
draft leaves nothing behind but its token, and a prompt computes nothing for the drafter.

The input block's matrices are the target's own (no conditioning reaches them). The others are the one-loop model's,
its conditioning folded in as the target's passes have theirs, in the drafter's encoding (option mtp_encode): the
target verifies every draft, so they change which drafts are kept, never what a request emits."""
import math
from types import SimpleNamespace

from ..core.template import residual as decoder
from ..core.template.blocks import Context
from ..core.template.loop import Crossing


def applications(model):
    """(entry, end, leave): the full model's layer applications the one-loop model runs are 0 .. end - 1 (its input
    block up to entry, then the first pass) and leave .. (its output block)."""
    start, stop, passes = model.loop.spans[0]
    entry = model.loop.first[start]
    return entry, entry + stop - start, entry + passes * (stop - start)


class OneLoopHead:
    """The one-loop model as the model's draft head (draft:head-device) over round slots 0 .. rows - 1, at up to
    `widest` drafts, one pass a draft."""
    trees = next_token = False
    keep = None   # no prompt rows: a prompt chunk computes nothing for the drafter

    def __init__(self, model, rows, widest):
        from crit_plugins.device import RoundBatch

        from ..core.template.model import Layer
        m, torch = model, model.torch
        self.m = m
        entry, end, leave = applications(m)
        encode = m.options["mtp_encode"]
        with m.residual.looping(1, None if encode == "bf16" else encode):
            seam = type(m.loop.seam)(m, m.layout["loop"])
            seam.load(m.prefix)
            own = []
            for i in (*range(entry, end), *range(leave, len(m.decoder))):
                p = m.layer_prefix(i)
                own.append(Layer(m.kinds[i], m._mixer(i, p), m._ffn(i, p), m.residual.layer(p)))
        self.layers = [*m.decoder[:entry], *own]
        # What the decoder's functions (residual.py) read of a model: one loop's seam and crossings, no taps
        crossings = {entry: [Crossing(entry, None, 0)], end: [Crossing(end, 0, None)]}
        self.view = SimpleNamespace(taps=(), residual=m.residual, torch=torch,
                                    loop=SimpleNamespace(seam=seam, crossings=crossings, joins=False))
        self.batch = RoundBatch(rows, max(widest - 1, 0), m.device)
        self.columns = torch.zeros(rows, max(widest, 1), dtype=torch.int64, device=m.device)

    # -- the draft head: it keeps nothing between rounds -----------------------------------------------------------------
    def seed_feature(self, slot, hidden):
        pass

    def seed_session(self, slot, session):
        pass

    def move(self, source, target):
        pass

    def keep_features(self, view, hidden):
        pass

    def prompt(self, prompts, hidden):
        pass

    def catch_up(self, view):
        pass

    def commit_round(self, view):
        pass

    def logits(self, depth, tokens, view, parents=None):
        """The logits after the pending token and the round's first `depth` drafts (tokens: the last of them)."""
        if parents is not None:
            raise ValueError("dory2: the one-loop drafter drafts one chain a row")
        m, rows = self.m, view.rows
        self.columns[:rows, depth].copy_(tokens[:rows])
        batch = self.batch.fill(rows, depth, view.frontier[:rows], self.columns)
        ctx = Context(m, batch, m.rows.of(batch), m._reserve(batch, m.kv_keys), ids=batch.tokens_t)
        h, _ = ctx.run(decoder.forward, self.view, self.layers, m.embedded(batch.tokens_t), ctx)
        return m._logits_rows(h.view(rows, depth + 1, -1)[:, depth], draft=True)


class OneLoopDrafter:
    """The draft block one-loop as the models core asks a drafter technique (DRAFTERS)."""
    name = "the model at one loop"   # the facts' drafter_kind
    of_target = True   # it drafts from the target's own weights: its layout's draft names no prefix and no companion
    spare = 0          # its passes write the verify's own positions

    @staticmethod
    def stored(ck, prefix):
        """Whether the checkpoint's passes are conditioned, which one loop's own matrices are made of."""
        return any(".loop_conditioning." in name for name in ck.names())

    def __init__(self, model, prefix, spec):
        self.m = model

    def taps(self, applications):
        return ()

    def _bytes(self, ck, own):
        """The bytes of the one-loop model's matrices (own: those it holds beside the target's), each in the format it
        is held in: the input block's as the projections slot holds the target's, the others in mtp_encode."""
        m = self.m
        start = m.loop.spans[0][0]
        encode = m.options["mtp_encode"]
        held, base, total = getattr(m.parts["projections"], "held_bytes", None), f"{m.prefix}layers.", 0
        for name in ck.names():
            number, _, part = name[len(base):].partition(".")
            if not name.startswith(base) or ".loop_conditioning." in name or not part.endswith("_proj.weight"):
                continue
            mine = int(number) >= start
            if own and not mine:
                continue
            shape = ck.shape(name)
            if mine and encode in WIDTHS:
                total += int(math.prod(shape) * WIDTHS[encode])
            else:
                total += held("bf16", *shape, ck.nbytes(name), None) if held is not None else ck.nbytes(name)
        return total

    def weight_bytes(self, ck, vocabulary):
        """The bytes one draft step reads: the one-loop model's matrices and the head, as they are held."""
        m = self.m
        head = m.hidden * vocabulary * 2
        held = getattr(m.parts["projections"], "held_bytes", None)
        return self._bytes(ck, False) + (held("bf16", vocabulary, m.hidden, head, "head") if held is not None else head)

    def device_bytes(self, ck, vocabulary, rows, tokens):
        return self._bytes(ck, True)

    def head(self, taps, rows, widest, tokens, head_matrix):
        return OneLoopHead(self.m, rows, widest)


WIDTHS = {"fp8": 1.0, "nvfp4": 0.5625}   # bytes a value of the encodings a drafter's matrices take
