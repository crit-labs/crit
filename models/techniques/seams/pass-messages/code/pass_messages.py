"""Later passes of a loop start again from the rows before it, and their layers take messages of the pass before, each joined to a layer's inputs by a learned gate.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `pass_messages`
and composes the seam pass-messages a layout's loop names (README.md)."""
from crit_plugins.arithmetic import ALONE, kept

from ..template.loop import Seam


class PassMessages(Seam):
    """The seam of a loop whose later passes start again from the row and the summaries before the span, each of
    their layers taking messages from the pass before: one attention over that pass's own summaries and last row (the
    residual's mix) by four learned queries a layer (the query, key, value and FFN messages), each joined to its input
    by a gate,

        gate(x, m) = (1 - tanh(forget(g))) * x + tanh(gain(g)) * m,   g = down([rms(x), rms(m)])

    It runs over a residual that keeps summaries of blocks of layers and gives their mix (block-attention), whose
    blocks the span starts and ends with. The messages' queries are one tensor (message_input.query: [layers of the
    span][4][hidden]) or two (message_input.query_mlp and message_input.key_value).

    On CUDA the gates run crit's kernel row-ops (the model's kernel("row-ops"): pair_norm, gated_join,
    low_rank_gates; its knobs tuned by crit kernels sweep), else the torch forms here, which are its references'
    arithmetic."""

    name = "pass-messages"
    tensors = 4   # the row and summaries before the loop, the last pass's summaries and row
    joins = True

    def __init__(self, model, spec):
        super().__init__(model, spec)
        spans, size = model.config.layer_passes, getattr(model.residual, "size", None)
        if len(spans) != 1:
            raise ValueError(f"model-template: messages between passes loop one span of layers, not {len(spans)}")
        if not size or not callable(getattr(model.residual, "mix", None)):
            raise ValueError(f"model-template: messages between passes read summaries of blocks of layers, and the "
                             f"{model.residual.name} residual keeps none")
        self.span = spans[0]
        if self.span[0] % size or self.span[1] % size or not self.span[0]:
            raise ValueError(f"model-template: a looped span {self.span[:2]} starts and ends at a block's first "
                             f"layer, after layer 0 (blocks of {size})")
        self.messages = None
        # crit's row operations on CUDA, None for the torch forms (and in the dry shape, which computes nothing)
        self.ops = model.kernel("row-ops") if callable(getattr(model, "kernel", None)) else None

    def names(self, prefix):
        return [prefix + "message_input.query", prefix + "message_input.query_mlp", prefix + "message_input.key_value"]

    def _vector(self, name):
        return self.m.ck.get(name, self.m.device).float()

    def load(self, prefix):
        m = self.m
        if prefix + "message_input.query" in m.ck:                     # [loop layers][4][hidden]
            self.messages = self._vector(prefix + "message_input.query")
        else:   # kept as two tensors: each loop layer's query and FFN queries, then its key and value queries
            pairs = self._vector(prefix + "message_input.query_mlp").unflatten(0, (-1, 2))
            kv = self._vector(prefix + "message_input.key_value").unflatten(0, (-1, 2))
            self.messages = m.torch.cat([pairs[:, :1], kv, pairs[:, 1:]], dim=1).contiguous()
        layers = self.span[1] - self.span[0]
        if tuple(self.messages.shape) != (layers, 4, m.hidden):
            raise ValueError(f"model-template: {prefix}message_input.query is {list(self.messages.shape)}, the "
                             f"loop's {layers} layers take four queries each")

    def layer(self, p):
        """A looped layer's four message gates (down, then forget and gain matrices), and their stacks for row-ops."""
        m, ck = self.m, self.m.ck
        # down, then forget and gain as one product of the low-rank rows where they are stored alike
        gates = {n: (m.matrices.load([f"{p}{n}_message_gate.down_proj"], "gate"),
                     m.matrices.together([f"{p}{n}_message_gate.forget_gate_proj",
                                          f"{p}{n}_message_gate.message_gate_proj"], "gate"))
                 for n in ("q", "k", "v", "mlp")}
        if self.ops is not None:
            # and as one stack each, for row-ops' low_rank_gates: down [4][rank][2 hidden], up [4][2 hidden][rank]
            bf16 = m.torch.bfloat16
            raw = lambda n, part: ck.get(f"{p}{n}_message_gate.{part}.weight", m.device).to(bf16)  # noqa: E731
            names = ("q", "k", "v", "mlp")
            gates["down"] = m.torch.stack([raw(n, "down_proj") for n in names]).contiguous()
            gates["up"] = m.torch.stack([m.torch.cat([raw(n, "forget_gate_proj"), raw(n, "message_gate_proj")])
                                         for n in names]).contiguous()
        return gates

    def carry(self, itemsize):
        """The bytes a token of the pre-loop row and summaries and the last pass's."""
        return (2 + 2 * self.m.residual.summaries()) * self.m.hidden * itemsize

    def cross(self, layers, state, held, crossing, ctx):
        h, blocks = state
        if not crossing.entered:   # into the loop: what every pass starts from; out of it: nothing is read again
            return state, ((h, blocks, None, None) if crossing.entered is not None else (None,) * 4)
        # a later pass: the last pass's own summaries and row are its messages
        pre_h, pre_blocks = held[:2]
        return (pre_h, pre_blocks), (pre_h, pre_blocks, blocks[:, pre_blocks.shape[1] + 1:], h)

    def join(self, layer, i, held, ctx):
        passed = self.m.loop.passed[i]
        if passed is None or not passed[0]:
            return None
        return _Joiner(self, self.m.residual.mix(held[2], held[3], self.messages[passed[1]]), layer.seam, ctx)

    # -- the arithmetic -------------------------------------------------------------------------------------------------
    def _rms(self, x):
        return self.m.norms.rms_norm(x.float().contiguous(), None, 1e-6)

    def _gate(self, x, message, gate, ctx):
        torch = self.m.torch
        down, both = gate
        hidden = x.shape[-1]
        if self.ops is not None:
            g = ctx.mm(self.ops.pair_norm(x, message), down)
            found = [ctx.mm(g, matrix, out_dtype=torch.float32) for matrix in both]
            fa = found[0] if len(found) == 1 else torch.cat(found, dim=-1)
            return self.ops.gated_join(x, message, fa[:, :hidden], fa[:, hidden:])
        joined = torch.cat([self._rms(x), self._rms(message)], dim=-1).to(torch.bfloat16)
        g = ctx.mm(joined, down)
        found = [ctx.mm(g, matrix, out_dtype=torch.float32).float() for matrix in both]
        fa = found[0] if len(found) == 1 else torch.cat(found, dim=-1)
        f, a = torch.tanh(fa[:, :hidden]), torch.tanh(fa[:, hidden:])
        return (1.0 - f) * x.float() + a * message.float()

    def _fused_rows(self, messages, gates, ctx):
        """The leading tokens whose looped-layer gates take row-ops' fused low_rank_gates: every token of a step or
        round without prompt rows, else the decode tokens before its first prompt chunk (a step's decode rows come
        first, StepLayout), so a decode row's gates are the same alone, beside a prompt chunk and in a round; 0 where
        the kernel or the gates' low-rank form is not there, or there are no messages."""
        if messages is None or self.ops is None or "down" not in gates:
            return 0
        if not ctx.prompt or self.m.rows_alone:   # strict: prompt rows' gates as decode rows' are (exactness)
            return messages.shape[0]
        return next(first for first, _, prompt in ctx.groups if prompt)

    def exactness(self):
        """The level of a looped layer's gates (crit_plugins.exactness): row-ops' fused low_rank_gates computes a
        decode row's (one program a row: row-exact) and, where the model's rows_alone, a prompt row's too, which then
        has the bits of the same token decoded (exact); else prompt rows take them as the step's products, another
        arithmetic than a decode row's, whose own sums keep each row's bits at any chunk (row-exact; the projections
        slot states its products' level). Without row-ops every row takes the products (the slots' levels), and its
        mixes, norms and tanh are row sums and element-wise glue: None."""
        if self.ops is None:
            return kept()
        return kept(ALONE, ALONE if self.m.rows_alone else ALONE._replace(order="the prompt rows'"))


class _Joiner:
    """One looped layer's messages [tokens][4][hidden] and their gates, over its inputs. A step's decode and verify
    rows take the gates in one fused call (one program a row: a round's few rows, where the products' launches would
    cost more than their arithmetic), in a step beside prompt rows too; prompt rows take them as GEMMs (each its
    tensor-core product over the step's rows)."""

    def __init__(self, seam, messages, gates, ctx):
        self.seam, self.messages, self.gates, self.ctx = seam, messages, gates, ctx
        self.fused = seam._fused_rows(messages, gates, ctx)

    def mixer(self, inputs, found=None):
        """The queries', keys' and values' rows with their messages: inputs, the three rows [tokens][hidden]; found,
        the same as one [tokens][3][hidden] where the layer has three."""
        seam, messages, gates, fused = self.seam, self.messages, self.gates, self.fused
        torch, gated = seam.m.torch, None
        if fused < messages.shape[0]:
            gated = [seam._gate(x, messages[:, i], gates[n], self.ctx) for i, (x, n) in enumerate(zip(inputs, "qkv"))]
        if fused:
            x = (inputs[0][:, None, :].expand(-1, 3, -1) if found is None else found)[:fused]
            joined = seam.ops.low_rank_gates(x, messages[:fused, :3], gates["down"][:3], gates["up"][:3])
            gated = [joined[:, i] for i in range(3)] if gated is None else \
                [torch.cat([joined[:, i].to(g.dtype), g[fused:]]) for i, g in enumerate(gated)]
        return gated

    def ffn(self, x):
        """The FFN's input row with its message."""
        seam, messages, gates, fused = self.seam, self.messages, self.gates, self.fused
        gated = seam._gate(x, messages[:, 3], gates["mlp"], self.ctx) if fused < messages.shape[0] else None
        if fused:
            joined = seam.ops.low_rank_gates(x[:fused, None], messages[:fused, 3:4], gates["down"][3:],
                                             gates["up"][3:])[:, 0]
            gated = joined if gated is None else seam.m.torch.cat([joined.to(gated.dtype), gated[fused:]])
        return gated


SEAMS = {PassMessages.name: PassMessages}
