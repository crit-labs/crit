"""NemoChonk (Mistral 5) hybrid text model: a plain PyTorch port of Mistral's vLLM reference, for transformers.

transformers has no modeling code for this architecture; Mistral's only implementation is its vLLM fork
(github.com/mistral/Mistral5-NemoChonk-Preview, vllm/models/mistral/mistral_large5/nvidia). This file restates its
arithmetic in eager PyTorch, under the checkpoint's own tensor names (Mistral's consolidated layout), so crit's
model tools (tiny checkpoints, layer diffs) have a reference forward. Each piece names the vLLM code it follows.

The stack is the hybrid pattern's blocks (mixer, then at most one FFN) over 3 wide residual streams:

- wide residual (wide_residual.py): a reader mixes the streams with sigmoid(read_logit) and RMS-normalizes; a
  writer scales every stream by 1 - max_forget * sigmoid(-retention_logit) and adds 2 * sigmoid(write_logit) times
  the update.
- gated DeltaProduct (gdp.py): q, k (3 Householder keys a head) and v through a causal depthwise conv with SiLU;
  each token is 3 gated delta-rule steps (decay on the first, the query read on the last); the output is
  RMS-normalized after multiplying by SiLU(gate) per head (RMSNormGated, norm_before_gate=False).
- sparse MQA (sparse_mqa.py, indexer.py): NoPE multi-query attention over the top-k positions a DSA indexer scores,
  sum_h w_h * relu(q_h . k_s); every position while a sequence is no longer than top-k.
- latent shortcut MoE (moe.py): the router and the latent down projection read the block's input streams through
  their own reader; sigmoid scores plus a bias select the top-k, their scores renormalized times routed_scale
  weigh 768-wide experts, whose sum is RMS-normalized and projected up; a shared expert reads the mixer's output.
- FFNs (mlp.py): relu(c * tanh(x / c))^2 between two matrices.

A checkpoint's MoE weights sit under the mixer's sublayer index and a dense FFN's under its own: each non-empty
sublayer is one decoder layer of streams to streams here. Routed experts load as stored, NVFP4 (ModelOpt: E2M1
codes, E4M3 scales per 16, an FP32 multiplier) or 16-bit.
"""


import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3_next.modeling_qwen3_next import torch_chunk_gated_delta_rule

try:
    from .configuration_nemochonk import NemoChonkConfig
except ImportError:  # loaded as a plain module
    from configuration_nemochonk import NemoChonkConfig

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class Reader(nn.Module):
    """WideResidualReadout: the streams mixed by sigmoid(read_logit)."""

    def __init__(self, streams):
        super().__init__()
        self.read_logit = nn.Parameter(torch.zeros(streams))

    def forward(self, streams):
        factors = torch.sigmoid(self.read_logit.float()).to(streams.dtype)
        return torch.einsum("s,...sh->...h", factors, streams)


class Discount(nn.Module):
    def __init__(self, streams):
        super().__init__()
        self.retention_logit = nn.Parameter(torch.zeros(streams))


class Writer(nn.Module):
    """WideResidualConnection.write: streams * retention + update * write."""

    def __init__(self, streams, max_forget):
        super().__init__()
        self.write_logit = nn.Parameter(torch.zeros(streams))
        self.discount = Discount(streams)
        self.max_forget = max_forget

    def forward(self, streams, update):
        # as wide_residual.py's CUDA kernel computes it: FP32 factors, fma(update, write, stream * retention) in FP32,
        # one rounding to the streams' dtype
        write = 2 * torch.sigmoid(self.write_logit.float())
        retention = 1 - self.max_forget * torch.sigmoid(-self.discount.retention_logit.float())
        return (streams.float() * retention[:, None] + update.float().unsqueeze(-2) * write[:, None]).to(streams.dtype)


class Connection(nn.Module):
    def __init__(self, streams, max_forget):
        super().__init__()
        self.reader = Reader(streams)
        self.writer = Writer(streams, max_forget)


def clamped_relu2(x, scale):
    """mlp.py / moe.py clamped_relu2: relu(scale * tanh(x / scale)) squared."""
    return torch.relu(scale * torch.tanh(x.float() / scale)).square().to(x.dtype)


class Linear(nn.Module):
    """A bias-free matrix under the checkpoint's `.weight`; an FP8 `qscale_weight` beside it is unused."""

    def __init__(self, out_features, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class ExpertMatrix(nn.Module):
    """A routed expert matrix: 16-bit `.weight`, or ModelOpt NVFP4 (`.weight` U8 codes low nibble first,
    `.weight_scale` E4M3 per 16 inputs, `.weight_scale_2` an FP32 multiplier), decoded for each call."""

    def __init__(self, out_features, in_features, nvfp4=False):
        super().__init__()
        self.nvfp4 = nvfp4
        if nvfp4:
            self.register_buffer("weight", torch.zeros(out_features, in_features // 2, dtype=torch.uint8))
            self.register_buffer("weight_scale", torch.zeros(out_features, in_features // 16,
                                                             dtype=torch.float8_e4m3fn))
            self.register_buffer("weight_scale_2", torch.ones(1, dtype=torch.float32))
        else:
            self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def dense(self, dtype):
        if not self.nvfp4:
            return self.weight.to(dtype)
        codes = self.weight
        values = torch.tensor(E2M1, dtype=torch.float32, device=codes.device)
        lo, hi = (codes & 0xF).long(), (codes >> 4).long()
        decoded = values[torch.stack([lo, hi], dim=-1).flatten(-2)]
        scales = self.weight_scale.float().repeat_interleave(16, dim=-1)
        return (decoded * scales * self.weight_scale_2.float()).to(dtype)

    def forward(self, x):
        return F.linear(x, self.dense(x.dtype))


class FeedForward(nn.Module):
    def __init__(self, hidden, inner, clamp):
        super().__init__()
        self.w1 = Linear(inner, hidden)
        self.w2 = Linear(hidden, inner)
        self.clamp = clamp

    def forward(self, x):
        return self.w2(clamped_relu2(self.w1(x), self.clamp))


class Expert(nn.Module):
    def __init__(self, latent, inner, clamp, nvfp4=False):
        super().__init__()
        self.w1 = ExpertMatrix(inner, latent, nvfp4)
        self.w2 = ExpertMatrix(latent, inner, nvfp4)
        self.clamp = clamp

    def forward(self, x):
        return self.w2(clamped_relu2(self.w1(x), self.clamp))


class Decay(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.zeros(heads))


class GatedDeltaProduct(nn.Module):
    """gdp.py MistralGDPAttention: gated delta rule with num_householder updates a token."""

    def __init__(self, config):
        super().__init__()
        c = config
        self.heads, self.dk, self.dv = c.linear_num_key_heads, c.linear_key_head_dim, c.linear_value_head_dim
        self.n = c.linear_num_householder
        self.kernel = c.linear_conv_kernel_dim
        self.lower_bound = c.linear_decay_lower_bound
        q_dim, k_dim, v_dim = self.heads * self.dk, self.heads * self.n * self.dk, self.heads * self.n * self.dv
        out_dim = self.heads * self.dv
        self.wq = Linear(q_dim, c.hidden_size)
        self.wk = Linear(k_dim, c.hidden_size)
        self.wv = Linear(v_dim, c.hidden_size)
        self.wo_gate = Linear(out_dim, c.hidden_size)
        self.w_decay = Linear(self.heads, c.hidden_size)
        self.w_beta = Linear(self.heads * self.n, c.hidden_size)
        self.q_conv1d = nn.Module()
        self.q_conv1d.weight = nn.Parameter(torch.empty(q_dim, self.kernel))
        self.k_conv1d = nn.Module()
        self.k_conv1d.weight = nn.Parameter(torch.empty(k_dim, self.kernel))
        self.v_conv1d = nn.Module()
        self.v_conv1d.weight = nn.Parameter(torch.empty(v_dim, self.kernel))
        self.decay = Decay(self.heads)
        self.o_norm = nn.Module()
        self.o_norm.weight = nn.Parameter(torch.ones(out_dim))
        self.eps = c.rms_norm_eps
        self.wo = Linear(c.hidden_size, out_dim)

    def conv(self, x, weight):
        """causal_conv1d_fn with SiLU: [batch, tokens, channels], a depthwise kernel ending at the token."""
        w = weight.reshape(weight.shape[0], -1).to(x.dtype)
        padded = F.pad(x.transpose(1, 2), (self.kernel - 1, 0))
        return F.silu(F.conv1d(padded, w.unsqueeze(1), groups=w.shape[0]).transpose(1, 2))

    def forward(self, x):
        b, t, _ = x.shape
        q = self.conv(self.wq(x), self.q_conv1d.weight).view(b, t, self.heads, self.dk)
        k = self.conv(self.wk(x), self.k_conv1d.weight).view(b, t, self.heads, self.n, self.dk)
        v = self.conv(self.wv(x), self.v_conv1d.weight).view(b, t, self.heads, self.n, self.dv)
        gate = self.wo_gate(x)
        # compute_log_decay and _gates: float32 log decay and update strengths
        g = -self.decay.A_log.float().exp() * F.softplus(self.w_decay(x).float() + self.decay.dt_bias.float())
        if self.lower_bound is not None:
            g = g.clamp_min(self.lower_bound)
        beta = self.w_beta(x).float().sigmoid().view(b, t, self.heads, self.n)
        # _expand_householder_updates: each token's updates as consecutive steps, the decay on the first, q on the last
        q_steps = q.new_zeros(b, t, self.n, self.heads, self.dk)
        q_steps[:, :, -1] = q
        g_steps = g.new_zeros(b, t, self.n, self.heads)
        g_steps[:, :, 0] = g
        steps = t * self.n
        out, _ = torch_chunk_gated_delta_rule(
            q_steps.reshape(b, steps, self.heads, self.dk),
            k.transpose(2, 3).reshape(b, steps, self.heads, self.dk),
            v.transpose(2, 3).reshape(b, steps, self.heads, self.dv),
            g_steps.reshape(b, steps, self.heads),
            beta.transpose(2, 3).reshape(b, steps, self.heads),
            use_qk_l2norm_in_kernel=True)
        out = out.reshape(b, t, self.n, self.heads, self.dv)[:, :, -1].to(x.dtype)
        # RMSNormGated(norm_before_gate=False, silu, group = head_v_dim): norm(out * silu(gate))
        y = (out.float() * F.silu(gate.float()).view(b, t, self.heads, self.dv))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(b, t, -1) * self.o_norm.weight.float()).to(x.dtype)
        return self.wo(y)


class LayerNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps).to(x.dtype)


class Indexer(nn.Module):
    """indexer.py MistralLarge5Indexer (NoPE): scores sum_h w_h * relu(q_h . k_s) * dh^-0.5 * nh^-0.5."""

    def __init__(self, config):
        super().__init__()
        c = config
        self.heads, self.dim = c.index_n_heads, c.index_head_dim
        self.q_input_norm = LayerNorm(c.hidden_size, c.indexer_norm_eps)
        self.wq_b = Linear(self.heads * self.dim, c.hidden_size)
        self.wk = Linear(self.dim, c.hidden_size)
        self.weights_proj = Linear(self.heads, c.hidden_size)
        self.k_norm = LayerNorm(self.dim, c.indexer_norm_eps)
        self.scale = self.dim ** -0.5 * self.heads ** -0.5

    def forward(self, x):
        b, t, _ = x.shape
        q = self.wq_b(self.q_input_norm(x)).view(b, t, self.heads, self.dim).float()
        k = self.k_norm(self.wk(x)).float()
        w = self.weights_proj(x).float() * self.scale
        return q, k, w


class SparseMQA(nn.Module):
    """sparse_mqa.py MistralSparseMQAAttention: NoPE MQA, one KV head, over the indexer's top-k positions."""

    QUERY_CHUNK = 1024

    def __init__(self, config, has_indexer=True):
        super().__init__()
        c = config
        self.heads, self.dim = c.num_attention_heads, c.head_dim
        self.wq = Linear(self.heads * self.dim, c.hidden_size)
        self.wk = Linear(c.num_key_value_heads * self.dim, c.hidden_size)
        self.wv = Linear(c.num_key_value_heads * self.dim, c.hidden_size)
        self.wo = Linear(c.hidden_size, self.heads * self.dim)
        self.indexer = Indexer(c) if has_indexer else None
        self.topk = c.index_topk

    def forward(self, x):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.heads, self.dim)
        k = self.wk(x).view(b, t, self.dim)
        v = self.wv(x).view(b, t, self.dim)
        sparse = self.indexer is not None and t > self.topk
        iq, ik, iw = self.indexer(x) if sparse else (None, None, None)
        outs = []
        positions = torch.arange(t, device=x.device)
        for start in range(0, t, self.QUERY_CHUNK):
            end = min(start + self.QUERY_CHUNK, t)
            allowed = positions[None, :] <= positions[start:end, None]  # [rows, t]
            if sparse:
                scores = torch.einsum("bqhd,bsd->bqhs", iq[:, start:end], ik).relu()
                scores = torch.einsum("bqhs,bqh->bqs", scores, iw[:, start:end])
                scores = scores.masked_fill(~allowed, float("-inf"))
                top = scores.topk(min(self.topk, t), dim=-1).indices
                chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)
                mask = chosen & allowed
            else:
                mask = allowed.expand(b, -1, -1)
            logits = torch.einsum("bqhd,bsd->bhqs", q[:, start:end].float(), k.float()) * self.dim ** -0.5
            logits = logits.masked_fill(~mask[:, None], float("-inf"))
            outs.append(torch.einsum("bhqs,bsd->bqhd", logits.softmax(-1), v.float()).to(x.dtype))
        return self.wo(torch.cat(outs, 1).reshape(b, t, -1))


class LatentMoE(nn.Module):
    """moe.py MistralLatentMoE's routed half: sigmoid routing with a score-space bias, latent experts."""

    def __init__(self, owner, config):
        super().__init__()
        c = config
        self.topk, self.scale = c.num_experts_per_tok, c.routed_scaling_factor
        self.bias_space = c.router_bias_space
        owner.gate = Linear(c.n_routed_experts, c.hidden_size)
        owner.router_biases = nn.Parameter(torch.zeros(c.n_routed_experts))
        owner.routed_expert_down_proj = Linear(c.moe_latent_size, c.hidden_size)
        owner.routed_expert_norm = RMSNorm(c.moe_latent_size, c.rms_norm_eps)
        owner.routed_expert_up_proj = Linear(c.hidden_size, c.moe_latent_size)
        nvfp4 = c.routed_experts_qformat == "nvfp4"
        owner.experts = nn.ModuleList(Expert(c.moe_latent_size, c.moe_intermediate_size, c.activation_tanh_clamp_scale,
                                             nvfp4) for _ in range(c.n_routed_experts))

    def __call__(self, owner, shortcut):
        logits = F.linear(shortcut.float(), owner.gate.weight.float())
        scores = logits.sigmoid()
        bias = owner.router_biases.float()
        keys = logits + bias if self.bias_space == "logit" else scores + bias
        ids = keys.topk(self.topk, dim=-1).indices
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(-1, keepdim=True) * self.scale
        latent = owner.routed_expert_down_proj(shortcut)
        flat, flat_ids, flat_w = latent.reshape(-1, latent.shape[-1]), ids.reshape(-1, self.topk), weights.reshape(-1, self.topk)
        out = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
        for e in flat_ids.unique().tolist():
            rows, slot = (flat_ids == e).nonzero(as_tuple=True)
            out.index_add_(0, rows, owner.experts[e](flat[rows]).float() * flat_w[rows, slot, None])
        out = owner.routed_expert_norm(out.to(latent.dtype).view(latent.shape))
        return owner.routed_expert_up_proj(out)


class Sublayer(nn.Module):
    """One decoder layer of the checkpoint's sublayer numbering: a mixer with its MoE, a dense FFN, or nothing."""

    def __init__(self, config, mixer=None, ffn=None, has_indexer=True):
        super().__init__()
        c, s, f = config, config.num_residual_streams, config.wide_residual_max_forget
        self.mixer, self.ffn = mixer, ffn
        if mixer:
            self.attention_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.attention_connection = Connection(s, f)
            self.attention = GatedDeltaProduct(c) if mixer == "linear_attention" else SparseMQA(c, has_indexer)
        if ffn:
            self.ffn_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.ffn_connection = Connection(s, f)
        if ffn == "dense":
            self.ffn = nn.Module()
            self.ffn.ffn = FeedForward(c.hidden_size, c.intermediate_size, c.activation_tanh_clamp_scale)
        elif ffn == "moe":
            self.shortcut_moe_pre_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.shortcut_moe_reader = Reader(s)
            self.routed = LatentMoE(self, c)
            self.shared_experts = FeedForward(c.hidden_size, c.moe_intermediate_size * c.n_shared_experts,
                                              c.activation_tanh_clamp_scale)
        self.kind = ffn

    def forward(self, streams):
        if self.mixer:
            if self.kind == "moe":
                shortcut = self.shortcut_moe_pre_norm(self.shortcut_moe_reader(streams))
            x = self.attention_norm(self.attention_connection.reader(streams))
            streams = self.attention_connection.writer(streams, self.attention(x))
        if self.kind:
            x = self.ffn_norm(self.ffn_connection.reader(streams))
            if self.kind == "moe":
                # model.py: the routed and shared outputs enter the streams' write as one FP32 sum
                update = self.routed(self, shortcut).float() + self.shared_experts(x).float()
            else:
                update = self.ffn.ffn(x)
            streams = self.ffn_connection.writer(streams, update)
        return streams


class MTPLayer(nn.Module):
    """mtp.py MistralLarge5MTPDecoderLayer: one stream, pre-norm sparse MQA (an indexer of its own), then the latent
    shortcut MoE, whose router and latent projection read shortcut_moe_pre_norm of the layer's input row (the residual
    before the attention) and whose shared expert reads the ffn-normed row; the two summed into the residual."""

    def __init__(self, config):
        super().__init__()
        c = config
        self.attention_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.attention = SparseMQA(c, True)
        self.ffn_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.shortcut_moe_pre_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.routed = LatentMoE(self, c)
        self.shared_experts = FeedForward(c.hidden_size, c.moe_intermediate_size * c.n_shared_experts,
                                          c.activation_tanh_clamp_scale)
        self.kind = "moe"

    def forward(self, x):
        """(out, residual): the layer's FFN output and the residual it is added to (vLLM's fused add-norm: each sum
        rounded to BF16 once)."""
        shortcut = self.shortcut_moe_pre_norm(x)
        r = (x.float() + self.attention(self.attention_norm(x)).float()).to(x.dtype)
        update = (self.routed(self, shortcut).float() + self.shared_experts(self.ffn_norm(r)).float()).to(x.dtype)
        return update, r


def sublayer_plan(config):
    """{sublayer index: (mixer, ffn, has_indexer)}: a mixer at its own index with its MoE, a dense FFN at its own."""
    plan, attention = {}, 0
    pattern = config.hybrid_layer_pattern
    for i, symbol in enumerate(pattern):
        if symbol in "M*":
            mixer = "linear_attention" if symbol == "M" else "full_attention"
            follows = pattern[i + 1] if i + 1 < len(pattern) else ""
            has_indexer = True
            if symbol == "*":
                has_indexer = config.index_topk_pattern[attention] == "F"
                attention += 1
            plan[i] = (mixer, "moe" if follows == "E" else None, has_indexer)
        elif symbol == "-":
            plan[i] = (None, "dense", True)
    return plan


class NemoChonkPreTrainedModel(PreTrainedModel):
    config_class = NemoChonkConfig
    base_model_prefix = ""
    supports_gradient_checkpointing = False
    _no_split_modules = ["Sublayer"]
    _keep_in_fp32_modules = ["experts"]
    _keys_to_ignore_on_load_missing = [r"^mtp_"]
    _keys_to_ignore_on_load_unexpected = [r"qscale_weight", r"vision_encoder\.", r"patch_merger\.",
                                          r"pre_mm_projector_norm\.", r"vision_language_adapter\."]

    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, (Linear, ExpertMatrix, nn.Linear)):
            if module.weight.dtype.is_floating_point:
                module.weight.data.normal_(0.0, std)
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(0.0, std)
        elif isinstance(module, (RMSNorm, LayerNorm)):
            module.weight.data.fill_(1.0)
            if isinstance(module, LayerNorm):
                module.bias.data.zero_()
        elif isinstance(module, GatedDeltaProduct):
            for conv in (module.q_conv1d, module.k_conv1d, module.v_conv1d):
                conv.weight.data.normal_(0.0, 0.3)
            module.o_norm.weight.data.fill_(1.0)
            module.decay.A_log.data.uniform_(-1.0, 1.0)
            module.decay.dt_bias.data.uniform_(-2.0, 0.0)
        elif isinstance(module, (Reader, Writer, Discount)):
            for p in module.parameters(recurse=False):
                p.data.normal_(0.0, 1.0)
        elif isinstance(module, (Sublayer, MTPLayer)) and module.kind == "moe":
            module.router_biases.data.normal_(0.0, 0.01)


class NemoChonkForCausalLM(NemoChonkPreTrainedModel, GenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        c = config
        self.tok_embeddings = nn.Embedding(c.vocab_size, c.hidden_size)
        plan = sublayer_plan(c)
        self.layers = nn.ModuleList(Sublayer(c, *plan[i]) if i in plan else Sublayer(c)
                                    for i in range(len(c.hybrid_layer_pattern)))
        self.wide_residual_readout = Reader(c.num_residual_streams)
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.output = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        mtp = c.mtp_config or {}
        if int(mtp.get("n_layers") or 0):
            if mtp.get("norm_strategy", "megatron") != "megatron" or not mtp.get("is_moe", True):
                raise ValueError(f"the port's MTP layer is the megatron-norm MoE one, not {mtp}")
            self.mtp_layers = nn.ModuleList(MTPLayer(c) for _ in range(int(mtp["n_layers"])))
            self.mtp_linear = Linear(c.hidden_size, 2 * c.hidden_size)
            self.mtp_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.mtp_norm_e = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.mtp_norm_h = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_init()

    def hidden(self, input_ids):
        """The final-normed rows the head reads (the readout of the streams), which the MTP layer reads too."""
        x = self.tok_embeddings(input_ids)
        streams = x.unsqueeze(-2).expand(*x.shape[:-1], self.config.num_residual_streams, x.shape[-1]).contiguous()
        for layer in self.layers:
            streams = layer(streams)
        return self.norm(self.wide_residual_readout(streams))

    def mtp(self, next_ids, hidden):
        """mtp.py MistralLarge5MTPModel: at each position, the next token's embedding and the target's final-normed
        row there (hidden), each RMS-normed (norm_e, norm_h), joined and projected (mtp_linear), through the MTP
        layer (causal over its own positions), then mtp_norm of the residual plus the layer's output: (rows, logits),
        the rows the next depth reads as its hidden and the head's FP32 logits of the token after next."""
        x = self.mtp_linear(torch.cat([self.mtp_norm_e(self.tok_embeddings(next_ids)), self.mtp_norm_h(hidden)], -1))
        for layer in self.mtp_layers:
            update, r = layer(x)
            x = (update.float() + r.float()).to(x.dtype)
        out = self.mtp_norm(x)
        return out, F.linear(out.float(), self.output.weight.float())

    def get_input_embeddings(self):
        return self.tok_embeddings

    def set_input_embeddings(self, value):
        self.tok_embeddings = value

    def get_output_embeddings(self):
        return self.output

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, use_cache=False,
                **kwargs):
        x = self.tok_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        streams = x.unsqueeze(-2).expand(*x.shape[:-1], self.config.num_residual_streams, x.shape[-1]).contiguous()
        for layer in self.layers:
            streams = layer(streams)
        hidden = self.norm(self.wide_residual_readout(streams))
        logits = F.linear(hidden.float(), self.output.weight.float())  # unemb_logits_in_fp32
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits)
