"""Attention residuals over blocks of layers: each block of a layer reads an attention over the rows the blocks before it left.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `block_attention`
and composes the residual block-attention a layout names (README.md)."""
from ..template.blocks import row_sum


class BlockAttention:
    """Attention residuals over blocks of layers.

    The layers are grouped in blocks of `block` (the config's n_layers_per_attn_res_block): at a block's first layer
    the row so far becomes one more block summary, and the layer's own sum starts again from its attention's output.
    Each block input is an attention over the summaries and the row so far, all normed without a weight, by a learned
    query (FP32):

        mix(blocks, h, query) = softmax(query . rms(s) / sqrt(hidden)) . rms(s)   s: the summaries, then h

        q_in = k_in = v_in = mix(blocks, h, attention_query)     (layer 0: h; a full layer has three queries)
        a = mixer(norm(q_in), norm(k_in), norm(v_in)); a = conv_after_attention(a)
        r = a at a block's first layer (h joins the summaries), else h + a
        y = conv_after_ffn(ffn(norm(mix(blocks, r, ffn_query))));  the layer's row: r + y

    The last row is the head's input: mix(blocks, h, final query), then the final norm. A layer of a
    loop's later pass may take rows of the pass before into its inputs (`joins`: the seam's joiner, loop.py's `join`),
    after the mixes and before the norms. Tensor names are transformers' (a layout's names rules rename a checkpoint's
    own); the mixer is a relative-attention block, whose post convolutions the residual runs. Layout keys (beside
    `block`): embed_norm (the embedding's norm, after the lookup), block_key (the config key of the block size,
    n_layers_per_attn_res_block where it gives none).

    On CUDA the mixes run crit's kernel row-ops (the model's kernel("row-ops"): summary_mix, scaled_add; its knobs
    tuned by crit kernels sweep), else the torch forms here, which are its references' arithmetic."""

    name = "block-attention"
    joins = True   # a loop's seam may join rows into a layer's inputs (loop.py)

    def __init__(self, model, spec):
        m = self.m = model
        self.size = int(m.setting(spec.get("block_key", "n_layers_per_attn_res_block")) or 0)
        if self.size < 1:
            raise ValueError("model-template: attention residuals group layers in blocks of the config's "
                             "n_layers_per_attn_res_block")
        self.embed_norm_name = spec.get("embed_norm", "embed_tokens.embed_norm.weight")
        self.width = model.hidden
        self.final = self.embed_norm = self.final_query = None
        # crit's row operations on CUDA, None for the torch forms (and in the dry shape, which computes nothing)
        self.ops = m.kernel("row-ops") if callable(getattr(m, "kernel", None)) else None

    def anchor(self):
        return "post_attention_layernorm.weight"

    def names(self, prefix):
        return [prefix + "norm.weight", prefix + "final_input.query", prefix + self.embed_norm_name]

    def _vector(self, name):
        return self.m.ck.get(name, self.m.device).float()

    def load(self, prefix):
        m = self.m
        self.final = self._vector(prefix + "norm.weight")
        self.final_query = self._vector(prefix + "final_input.query").view(1, -1)
        self.embed_norm = self._vector(prefix + self.embed_norm_name) if prefix + self.embed_norm_name in m.ck \
            else None

    def layer(self, p):
        """Per layer: its queries (attention input: None at layer 0, [1 or 3][hidden]; FFN input [1][hidden]), its
        norms (one for the mixer's rows, or one each for queries, keys and values; the FFN's)."""
        m, ck = self.m, self.m.ck
        attention = self._vector(p + "attention_input.query").view(-1, m.hidden) \
            if p + "attention_input.query" in ck else None
        ffn = self._vector(p + "mlp_input.query").view(1, m.hidden)
        if p + "q_input_layernorm.weight" in ck:
            norms = tuple(self._vector(p + f"{n}_input_layernorm.weight") for n in "qkv")
        else:
            norms = (self._vector(p + "input_layernorm.weight"),)
        post = self._vector(p + "post_attention_layernorm.weight")
        return attention, ffn, norms, post

    def carry(self, itemsize):
        """The state's bytes a token: the row and the summaries a layer may hold (`summaries`)."""
        return (1 + self.summaries()) * self.m.hidden * itemsize

    def summaries(self):
        """The most summaries a layer holds: a block a layer at most, and the embedding row's."""
        return -(-self.m.config.num_hidden_layers // self.size) + 1

    # -- the arithmetic -------------------------------------------------------------------------------------------------
    def _rms(self, x):
        return self.m.norms.rms_norm(x.float().contiguous(), None, 1e-6)

    def mix(self, blocks, h, query):
        """[tokens][queries][hidden] FP32: each query's attention over the summaries [tokens][n][hidden] and the row
        h, the scores' sums in one fixed order."""
        torch = self.m.torch
        if self.ops is not None:   # one program a token and chunk of the row (row-ops' summary_mix)
            return self.ops.summary_mix(blocks, h, query)
        stacked = self._rms(torch.cat([blocks, h[:, None, :]], dim=1))               # [t][n + 1][hidden]
        scores = row_sum(query[None, :, None, :] * stacked[:, None, :, :]) * self.m.hidden ** -0.5
        p = torch.softmax(scores, dim=-1)                                            # [t][queries][n + 1]
        return row_sum((p[..., None] * stacked[:, None]).transpose(-1, -2))          # summed over the n + 1

    def _norm(self, x, weight, dtype):
        x = x.float()
        return self.m.norms.rms_norm(x if x.is_contiguous() else x.contiguous(), weight, self.m.eps, out_dtype=dtype)

    def _layer(self, layer, source, h, blocks, join, ctx):
        torch = self.m.torch
        attention, ffn, norms, post = layer.res
        dtype = h.dtype
        boundary = source % self.size == 0
        found = None
        if attention is None:
            inputs = [h.float()] * 3
        else:
            found = self.mix(blocks, h, attention)
            inputs = [found[:, i] for i in range(found.shape[1])] if found.shape[1] == 3 else [found[:, 0]] * 3
        if join is not None:   # rows of the pass before, joined into the queries', keys' and values' rows
            inputs = join.mixer(inputs, found if found is not None and found.shape[1] == 3 else None)
        if len(norms) == 3:
            rows = tuple(self._norm(x, w, dtype) for x, w in zip(inputs, norms))
        elif join is None:
            rows = (self._norm(inputs[0], norms[0], dtype),) * 3
        else:
            rows = tuple(self._norm(x, norms[0], dtype) for x in inputs)
        a = layer.mixer.forward(rows, ctx)
        a = layer.mixer.post_convolution("attention", a, ctx)
        quick = self.ops is not None
        r = a if quick else a.float()   # a's values: its BF16 rows read as FP32 where they are added
        if boundary:
            blocks = torch.cat([blocks, h[:, None, :]], dim=1)
        else:
            r = self.ops.scaled_add(h, a, 1.0, torch.float32) if quick else h.float() + r
        x = self.mix(blocks, r, ffn)[:, 0]
        if join is not None:
            x = join.ffn(x)
        y = layer.ffn.forward(self._norm(x, post, dtype), ctx)
        y = layer.mixer.post_convolution("ffn", y, ctx)
        if quick:
            return self.ops.scaled_add(r, y, 1.0, dtype)
        return (r + y.float()).to(dtype)

    def begin(self, layers, x, ctx):
        """(h, summaries) before layer 0."""
        if any(layer.before for layer in layers):
            raise ValueError("model-template: attention residuals have no rows added before a layer")
        if self.embed_norm is not None:
            x = self._norm(x, self.embed_norm, x.dtype)
        empty = x.new_zeros(x.shape[0], 0, x.shape[1])
        return x, empty

    def row(self, state):
        """The row a layer reads on entry (the row so far), which a drafter technique may tap (residual.py)."""
        return state[0]

    def advance(self, layers, i, state, ctx, join=None):
        h, blocks = state
        source = self.m.sources[i]
        out = self._layer(layers[i], source, h, blocks, join, ctx)
        if source % self.size == 0:
            blocks = self.m.torch.cat([blocks, h[:, None, :]], dim=1)
        return out, blocks

    def end(self, layers, state, ctx):
        h, blocks = state
        x = self.mix(blocks, h, self.final_query)[:, 0]
        out = self._norm(x, self.final, h.dtype)
        return out, out

    def forward(self, layers, x, ctx):
        state = self.begin(layers, x, ctx)
        for i in range(len(layers)):
            state = self.advance(layers, i, state, ctx)
        return self.end(layers, state, ctx)

    def draft_stored(self, p):
        return False   # the family's draft layer is not composed yet

RESIDUALS = {BlockAttention.name: BlockAttention}
