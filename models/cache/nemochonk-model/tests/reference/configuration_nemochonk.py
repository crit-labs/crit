"""Configuration of the NemoChonk (Mistral 5) hybrid text model, ported from Mistral's params.json.

A port of the architecture Mistral's vLLM fork (vllm/models/mistral/mistral_large5) implements, written for this
engine build because transformers has no modeling code for it. Field names follow the vLLM fork's remap of
params.json (transformers_utils/configs/mistral.py, _remap_mistral_large5_args).
"""

from transformers import PretrainedConfig


SUBLAYER_TYPES = {"M": "linear_attention", "*": "attention", "E": "moe", "-": "mlp"}


def sublayer_types(pattern):
    """One type a sublayer (the checkpoint's layer numbering): linear_attention (M), attention (*), moe (E), mlp (-)."""
    return [SUBLAYER_TYPES[symbol] for symbol in pattern]


def parse_hybrid_layer_pattern(pattern):
    """Blocks of one mixer (M: gated DeltaProduct, *: sparse attention) and at most one FFN (-: dense, E: MoE)."""
    mixers, ffns = [], []
    for index, symbol in enumerate(pattern):
        if symbol in "M*":
            mixers.append("linear_attention" if symbol == "M" else "full_attention")
            ffns.append("none")
        elif symbol in "-E" and ffns and ffns[-1] == "none":
            ffns[-1] = "dense" if symbol == "-" else "moe"
        else:
            raise ValueError(f"unexpected {symbol!r} at {index} of hybrid_layer_pattern {pattern!r}")
    return mixers, ffns


class NemoChonkConfig(PretrainedConfig):
    model_type = "nemochonk"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, vocab_size=262144, hidden_size=3072, intermediate_size=12288, num_sublayers=72,
                 hybrid_layer_pattern="M-*E", num_attention_heads=16, num_key_value_heads=1, head_dim=256,
                 rms_norm_eps=1e-5, max_position_embeddings=1048576, activation_tanh_clamp_scale=16.0,
                 linear_num_key_heads=24, linear_num_value_heads=24, linear_key_head_dim=128,
                 linear_value_head_dim=64, linear_conv_kernel_dim=4, linear_num_householder=3,
                 linear_decay_lower_bound=None, num_residual_streams=3, wide_residual_max_forget=0.1,
                 n_routed_experts=512, num_experts_per_tok=10, moe_intermediate_size=4096, moe_latent_size=768,
                 n_shared_experts=1, routed_scaling_factor=3.16, router_bias_space="score",
                 index_topk=2048, index_n_heads=4, index_head_dim=128, indexer_norm_eps=1e-6,
                 index_topk_pattern=None, mtp_config=None, routed_experts_qformat=None,
                 tie_word_embeddings=False, bos_token_id=1,
                 eos_token_id=2, pad_token_id=11, **kwargs):
        for derived in ("layers_block_type", "num_hidden_layers", "hidden_act", "layer_types"):
            kwargs.pop(derived, None)   # written by to_dict, derived from the pattern
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_sublayers = num_sublayers
        self.hybrid_layer_pattern = hybrid_layer_pattern
        # The decoder's layers are the checkpoint's sublayers (layers.0 .. layers.71): one block each, typed in
        # layers_block_type (a mixer's MoE is stored under the mixer's index and runs in the moe sublayer after it).
        self.mixer_types, self.ffn_layer_types = parse_hybrid_layer_pattern(hybrid_layer_pattern)
        self.layers_block_type = sublayer_types(hybrid_layer_pattern)
        self.num_hidden_layers = len(hybrid_layer_pattern)
        self.hidden_act = "relu2"   # clamped: relu(s tanh(x / s))^2, s = activation_tanh_clamp_scale
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.activation_tanh_clamp_scale = activation_tanh_clamp_scale
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_num_householder = linear_num_householder
        self.linear_decay_lower_bound = linear_decay_lower_bound
        self.num_residual_streams = num_residual_streams
        self.wide_residual_max_forget = wide_residual_max_forget
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.n_shared_experts = n_shared_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.router_bias_space = router_bias_space
        self.index_topk = index_topk
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.indexer_norm_eps = indexer_norm_eps
        n_attention = self.mixer_types.count("full_attention")
        self.index_topk_pattern = list(index_topk_pattern or ["F"] * n_attention)
        self.mtp_config = mtp_config
        self.routed_experts_qformat = routed_experts_qformat
        super().__init__(tie_word_embeddings=tie_word_embeddings, bos_token_id=bos_token_id,
                         eos_token_id=eos_token_id, pad_token_id=pad_token_id, **kwargs)
