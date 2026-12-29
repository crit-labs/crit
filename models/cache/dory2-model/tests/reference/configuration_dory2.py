"""Configuration of Nemotron-Labs Dory 2.0, a looped hybrid decoder, for the port beside this file.

transformers has no class for the architecture; the fields are the checkpoint's config.json's, their defaults the
release's (vLLM's Dory2Config)."""
from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig

KINDS = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}
PATTERN = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"


@strict
class Dory2Config(PreTrainedConfig):
    model_type = "dory2"

    vocab_size: int = 131072
    hidden_size: int = 3072
    num_hidden_layers: int = 52
    layer_types: list[str] | None = None
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    recurrent_kv_cache_mode: str = "per_loop"
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    hidden_act: str = "relu2"
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 11
    pad_token_id: int | None = 11

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = [KINDS[symbol] for symbol in PATTERN]
        super().__post_init__(**kwargs)

    def validate_layer_type(self):
        """transformers knows no MLP sublayers: the kinds are the release's three, one a sublayer."""
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - set(KINDS.values()):
            raise ValueError(f"layer_types lists {self.num_hidden_layers} of {', '.join(KINDS.values())}")

    def validate_loop(self):
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers:
            raise ValueError("the layers before, in and after the loop are not num_hidden_layers")
        if self.recurrent_kv_cache_mode != "per_loop":
            raise ValueError("the port keeps each loop's keys and values apart (recurrent_kv_cache_mode per_loop)")
