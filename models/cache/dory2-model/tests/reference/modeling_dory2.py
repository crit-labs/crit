"""Nemotron-Labs Dory 2.0: a plain PyTorch port of NVIDIA's vLLM implementation (vllm-project/vllm pull request 69214,
vllm/model_executor/models/dory2.py), for transformers, which has no class for the architecture. crit's reference
forward: its tiny checkpoints, and crit Eval's scores through the checkpoint folder's auto_map.

- 52 sublayers, one block each, x + gate * block(cond(norm(x))): gated DeltaProduct mixers, attention without
  positions, relu^2 MLPs.
- n_input_layers run once, n_recurrent_layers run n_recurrent_loops times over the same weights, n_output_layers once.
- Every sublayer after the input block is conditioned on where the loop stands: a vector c of (progress, budget) gives
  a scale, a shift, an output gate and the gates of a low-rank adapter ahead of the block.
- A loop starts from the state plus the input block's rows (from the second on: normed, scaled, shifted and mixed with
  those rows again) and moves the state toward its last row by a learned rate a channel.

The conditioning is computed in FP32 whatever the model's dtype. No cache: a text's logits are one pass over it."""
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3_next.modeling_qwen3_next import torch_chunk_gated_delta_rule

try:
    from .configuration_dory2 import Dory2Config
except ImportError:   # loaded as a plain module
    from configuration_dory2 import Dory2Config


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def head(linear, c):
    """A conditioning head of c, in FP32."""
    return F.linear(c, linear.weight.float(), linear.bias.float())


class DepthwiseConv(nn.Module):
    """A causal depthwise convolution without a bias, under the checkpoint's [channels][1][kernel] weight."""

    def __init__(self, channels, kernel):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel))

    def forward(self, x):
        padded = F.pad(x.transpose(1, 2), (self.weight.shape[-1] - 1, 0))
        return F.conv1d(padded, self.weight.to(x.dtype), groups=self.weight.shape[0]).transpose(1, 2)


class GatedDeltaProduct(nn.Module):
    """linear_num_householder gated delta-rule updates a token: the decay on the first, the query read after the
    last. The projections keep their update copies one after another (v: copies, heads, values)."""
    PIECE = 1024   # tokens a call of the chunked rule, which starts from the state the one before it left

    def __init__(self, c):
        super().__init__()
        self.n, self.vh, self.dv = c.linear_num_householder, c.linear_num_value_heads, c.linear_value_head_dim
        self.kh, self.dk = c.linear_num_key_heads, c.linear_key_head_dim
        values, keys, hidden = self.vh * self.dv, self.kh * self.dk, c.hidden_size
        self.widths = [self.n * values, self.n * keys, keys]
        self.z_proj = nn.Linear(hidden, values, bias=False)
        self.v_proj = nn.Linear(hidden, self.n * values, bias=False)
        self.k_proj = nn.Linear(hidden, self.n * keys, bias=False)
        self.q_proj = nn.Linear(hidden, keys, bias=False)
        self.b_proj = nn.Linear(hidden, self.n * self.vh, bias=False)
        self.a_proj = nn.Linear(hidden, self.vh, bias=False)
        self.conv1d = DepthwiseConv(sum(self.widths), c.linear_conv_kernel_dim)
        self.A_log = nn.Parameter(torch.zeros(self.vh))
        self.dt_bias = nn.Parameter(torch.zeros(self.vh))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(values))
        self.eps = c.rms_norm_eps
        self.out_proj = nn.Linear(values, hidden, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        n, ratio = self.n, self.vh // self.kh
        mixed = F.silu(self.conv1d(torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1)))
        v, k, q = mixed.split(self.widths, -1)
        v = v.reshape(b, t * n, self.vh, self.dv)
        k = k.reshape(b, t * n, self.kh, self.dk).repeat_interleave(ratio, 2)
        queries = q.new_zeros(b, t, n, self.kh, self.dk)
        queries[:, :, -1] = q.reshape(b, t, self.kh, self.dk)
        q = queries.reshape(b, t * n, self.kh, self.dk).repeat_interleave(ratio, 2)
        decay = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        g = decay.new_zeros(b, t, n, self.vh)
        g[:, :, 0] = decay
        g = g.reshape(b, t * n, self.vh)
        beta = self.b_proj(x).float().sigmoid().reshape(b, t * n, self.vh)
        found, state = [], None
        for at in range(0, t * n, 64 * n * (self.PIECE // 64)):   # whole chunks of 64 updates a call
            part = slice(at, at + 64 * n * (self.PIECE // 64))
            out, state = torch_chunk_gated_delta_rule(q[:, part], k[:, part], v[:, part], g[:, part], beta[:, part],
                                                      initial_state=state, output_final_state=True,
                                                      use_qk_l2norm_in_kernel=True)
            found.append(out)
        out = torch.cat(found, 1).reshape(b, t, n, self.vh, self.dv)[:, :, -1].reshape(b, t, -1)
        y = out.float() * F.silu(self.z_proj(x).float())
        y = y.view(b, t, self.kh, -1)
        y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).view(b, t, -1)
        return self.out_proj((y * self.norm.weight.float()).to(x.dtype))


class NopeAttention(nn.Module):
    """Grouped-query causal attention without positional embeddings."""

    def __init__(self, c):
        super().__init__()
        self.heads, self.kv, self.dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, self.heads * self.dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.kv * self.dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.kv * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, c.hidden_size, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.dim).transpose(1, 2)
        k, v = (p(x).view(b, t, self.kv, self.dim).transpose(1, 2).repeat_interleave(self.heads // self.kv, 1)
                for p in (self.k_proj, self.v_proj))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class LoopConditioning(nn.Module):
    """adapter(scale * x + shift) and the block's output gate, from the conditioning vector."""

    def __init__(self, c):
        super().__init__()
        cond, hidden, rank = c.loop_conditioning_hidden_size, c.hidden_size, c.loop_adapter_rank
        self.gamma_head, self.beta_head = nn.Linear(cond, hidden), nn.Linear(cond, hidden)
        self.gate_head = nn.Linear(cond, hidden)
        self.rank = rank
        if rank:
            self.adapter_gate = nn.Linear(cond, rank)
            self.up_proj = nn.Linear(rank, hidden, bias=False)
            self.down_proj = nn.Linear(hidden, rank, bias=False)

    def forward(self, x, c):
        y = ((1 + head(self.gamma_head, c)) * x.float() + head(self.beta_head, c)).to(x.dtype)
        if self.rank:
            y = y + self.up_proj((head(self.adapter_gate, c) * self.down_proj(y).float()).to(x.dtype))
        return y, 1 + head(self.gate_head, c)


class Dory2DecoderLayer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mixer = {"linear_attention": GatedDeltaProduct, "full_attention": NopeAttention,
                      "mlp": MLP}[c.layer_types[index]](c)
        self.loop_conditioning = LoopConditioning(c) if index >= c.n_input_layers else None

    def forward(self, hidden_states, cond=None):
        h = self.norm(hidden_states)
        if self.loop_conditioning is None:
            return hidden_states + self.mixer(h)
        h, gate = self.loop_conditioning(h, cond)
        return hidden_states + (self.mixer(h).float() * gate).to(hidden_states.dtype)


def sinusoids(value, dim, device):
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=device, dtype=torch.float32) / half)
    args = value * freqs * 100.0
    return torch.cat([args.cos(), args.sin()])


class LoopConditioner(nn.Module):
    """(progress, budget) -> c."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, progress, budget):
        device = self.mlp[0].weight.device
        found = torch.cat([sinusoids(progress, self.dim, device), sinusoids(budget, self.dim, device)])
        return head(self.mlp[2], F.silu(head(self.mlp[0], found)))


class LoopSeam(nn.Module):
    def __init__(self, c):
        super().__init__()
        cond, hidden = c.loop_conditioning_hidden_size, c.hidden_size
        self.entry_norm = RMSNorm(hidden, c.rms_norm_eps)
        self.entry_gamma, self.entry_beta = nn.Linear(cond, hidden), nn.Linear(cond, hidden)
        self.exit_gate = nn.Linear(cond, hidden)
        self.input_mix = nn.Linear(cond, hidden) if c.loop_input_mixing else None

    def entry(self, loop_input, input_h, c):
        h = (1 + head(self.entry_gamma, c)) * self.entry_norm(loop_input).float() + head(self.entry_beta, c)
        if self.input_mix is not None:
            h = h + head(self.input_mix, c) * input_h.float()
        return h.to(loop_input.dtype)

    def exit(self, state, new, c, first):
        gate = (1.0 if first else 0.0) + head(self.exit_gate, c)
        return state.float() + gate * (new - state.float())


class StateUpdate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.base_alpha_raw = nn.Parameter(torch.zeros(c.hidden_size))

    def forward(self, state, h, loop_input):
        rate = torch.sigmoid(self.proj(loop_input).float()) * F.softplus(self.base_alpha_raw.float())
        return state.float() + rate * (h.float() - state.float())


class Dory2PreTrainedModel(PreTrainedModel):
    config_class = Dory2Config
    base_model_prefix = "model"
    _no_split_modules = ["Dory2DecoderLayer"]
    _supports_sdpa = True

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(0.0, 0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(0.0, 0.02)
        elif isinstance(module, RMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, GatedDeltaProduct):
            module.conv1d.weight.data.normal_(0.0, 0.4)
            module.norm.weight.data.fill_(1.0)
            module.A_log.data.uniform_(-1.0, 1.0)
            module.dt_bias.data.uniform_(-2.0, 0.0)


class Dory2Model(Dory2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        c = config
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Dory2DecoderLayer(c, i) for i in range(c.num_hidden_layers))
        self.norm_f = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.loop_conditioner = LoopConditioner(c.loop_conditioning_hidden_size)
        self.loop_seam = LoopSeam(c)
        self.state_update = StateUpdate(c)
        self.post_init()

    def condition(self, step):
        """c of loop `step` (step == n_recurrent_loops: the output block)."""
        loops, most = self.config.n_recurrent_loops, self.config.loop_conditioning_max_loops
        return self.loop_conditioner(min((step + 1) / loops, 1.0), min(loops, most) / most)

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, **kwargs):
        if past_key_values is not None or kwargs.get("cache") is not None:
            raise ValueError("the port keeps no cache: a text is one pass over it")
        c = self.config
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers[:c.n_input_layers]:
            h = layer(h)
        input_h = state = h
        for step in range(c.n_recurrent_loops):
            cond = self.condition(step)
            loop_input = state + input_h
            h = self.loop_seam.entry(loop_input, input_h, cond) if step else loop_input
            for layer in self.layers[c.n_input_layers:c.n_input_layers + c.n_recurrent_layers]:
                h = layer(h, cond)
            new = self.state_update(state, h, loop_input)
            state = self.loop_seam.exit(state, new, cond, step == 0).to(h.dtype)
        cond = self.condition(c.n_recurrent_loops)
        for layer in self.layers[c.n_input_layers + c.n_recurrent_layers:]:
            state = layer(state, cond)
        return BaseModelOutputWithPast(last_hidden_state=self.norm_f(state))


class Dory2ForCausalLM(Dory2PreTrainedModel, GenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        self.model = Dory2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, use_cache=False,
                past_key_values=None, **kwargs):
        hidden = self.model(input_ids, inputs_embeds, past_key_values).last_hidden_state
        logits = F.linear(hidden.float(), self.lm_head.weight.float())
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits)
