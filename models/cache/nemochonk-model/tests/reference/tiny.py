"""A small random NemoChonk checkpoint with every part the real one ships, from the port (modeling_nemochonk.py):
GDP, sparse MQA (an indexer whose budget a short prompt passes), dense and MoE sublayers in the real pattern's
arrangements, NVFP4 routed experts in ModelOpt's layout, the FP8 block scales beside the trunk's matrices, and the
image encoder's tensors (unread by the engine) and the MTP layer (mtp_layers.0, mtp_linear, mtp_norm*), which the
engine drafts from.

    python tiny.py OUT"""
import json
import os
import shutil
import sys
from pathlib import Path

import torch

HF = Path(__file__).resolve().parent   # the port beside this file
sys.path.insert(0, str(HF))
import modeling_nemochonk as port  # noqa: E402
from configuration_nemochonk import NemoChonkConfig  # noqa: E402

# a checkpoint's variant for a diagnosis: NEMOCHONK_PATTERN, _TOPK, _IHEADS (indexer heads), _CLAMP (tanh clamp scale)
PATTERN = os.environ.get("NEMOCHONK_PATTERN", "M-M*EMEM*EM-")
# Sixteen indexer heads: with two, a position's score is exactly 0 for a quarter of the keys (every relu cut), and the
# choice among positions tied at 0 is either implementation's to make. 32 picks: prompts of the checks pass it.
TOPK = int(os.environ.get("NEMOCHONK_TOPK", 32))
INDEX_HEADS = int(os.environ.get("NEMOCHONK_IHEADS", 16))
CLAMP = float(os.environ.get("NEMOCHONK_CLAMP", 16.0))


def config(pattern=PATTERN, topk=TOPK):
    return NemoChonkConfig(
        vocab_size=256, hidden_size=64, intermediate_size=96, hybrid_layer_pattern=pattern, num_attention_heads=4,
        num_key_value_heads=1, head_dim=32, rms_norm_eps=1e-5, activation_tanh_clamp_scale=CLAMP,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, linear_num_householder=3, num_residual_streams=3, wide_residual_max_forget=0.1,
        n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, moe_latent_size=64,
        routed_scaling_factor=3.16, index_topk=topk, index_n_heads=INDEX_HEADS,
        index_head_dim=64, indexer_norm_eps=1e-6,
        routed_experts_qformat="nvfp4", torch_dtype="bfloat16",
        mtp_config={"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": True, "shortcut_moe": True,
                    "dsa": {"topk": topk, "n_heads": INDEX_HEADS, "head_dim": 64}})


def randomize(model, generator):
    """The NVFP4 experts random (codes, E4M3 block scales, a power-of-two global scale), the norms near one, the
    LayerNorms' biases and the residual logits non-trivial, and the routers spread: at the init's scale every sigmoid
    score sits within a few hundredths of 0.5, so two experts tie within BF16's step at many tokens (a trained
    router's logits spread over several units)."""
    with torch.no_grad():
        # the MTP layer's after the decoder's: the decoder's draws are those of a checkpoint without one
        for mtp in (False, True):
            for name, module in model.named_modules():
                if name.startswith("mtp") != mtp:
                    continue
                if isinstance(module, port.ExpertMatrix) and module.nvfp4:
                    module.weight.copy_(torch.randint(0, 256, module.weight.shape, generator=generator,
                                                      dtype=torch.uint8))
                    scales = torch.rand(module.weight_scale.shape, generator=generator) * 3 + 0.5
                    module.weight_scale.copy_(scales.to(torch.float8_e4m3fn))
                    # weights of about 0.1: the init scale of the trunk, not saturating the clamp
                    module.weight_scale_2.fill_(2.0 ** -7)
                elif isinstance(module, (port.RMSNorm, port.LayerNorm)):
                    module.weight.copy_(1 + 0.2 * torch.randn(module.weight.shape, generator=generator))
                    if isinstance(module, port.LayerNorm):
                        module.bias.copy_(0.1 * torch.randn(module.bias.shape, generator=generator))
            for name, p in model.named_parameters():
                if name.startswith("mtp") != mtp:
                    continue
                if name.endswith(("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")):
                    p.copy_(0.4 * torch.randn(p.shape, generator=generator))
                elif name.endswith(".gate.weight"):
                    p.mul_(8)


def build(out, pattern=PATTERN, topk=TOPK, seed=0):
    torch.manual_seed(seed)
    c = config(pattern, topk)
    model = port.NemoChonkForCausalLM(c)
    randomize(model, torch.Generator().manual_seed(seed + 1))
    return model


def keep_expert_dtypes(model):
    """model.to(bfloat16) casts every floating buffer: the experts' E4M3 scales and FP32 global scales go back."""
    for module in model.modules():
        if isinstance(module, port.ExpertMatrix) and module.nvfp4:
            module.weight_scale = module.weight_scale.to(torch.float8_e4m3fn)
            module.weight_scale_2 = module.weight_scale_2.to(torch.float32)


def save(model, out):
    """The checkpoint as the real one ships it: the port's tensors, an FP8 block scale beside each trunk matrix the
    real one quantizes, the image encoder's tensors, the config and code files and the tokenizer."""
    out = Path(out)
    model.save_pretrained(out, safe_serialization=True)
    from safetensors.torch import load, save_file
    files = sorted(out.glob("*.safetensors"))
    tensors = {}
    for f in files:
        tensors.update(load(f.read_bytes()))   # from bytes: Windows refuses to delete a file still mapped
        f.unlink()
    for name in list(tensors):
        if (name.endswith(".weight") and tensors[name].dim() == 2 and tensors[name].dtype == torch.bfloat16
                and (".attention.w" in name or ".ffn.ffn." in name or ".shared_experts." in name)
                and tensors[name].shape[1] % 32 == 0):
            rows, cols = tensors[name].shape
            tensors[name[:-len("weight")] + "qscale_weight"] = torch.full((rows, cols // 32), 2.0 ** -8)
    hidden = model.config.hidden_size
    g = torch.Generator().manual_seed(7)
    extra = {"vision_encoder.patch_conv.weight": (hidden, 3, 4, 4), "vision_encoder.ln_pre.weight": (hidden,),
             "vision_language_adapter.w_in.weight": (hidden, hidden), "patch_merger.merging_layer.weight": (hidden, 4 * hidden),
             "pre_mm_projector_norm.weight": (hidden,)}
    for name, shape in extra.items():
        tensors[name] = (0.02 * torch.randn(shape, generator=g)).to(torch.bfloat16)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    index = out / "model.safetensors.index.json"
    if index.exists():
        index.unlink()
    for name in ("configuration_nemochonk.py", "modeling_nemochonk.py"):
        if (HF / name).exists() and not (out / name).exists():
            shutil.copy(HF / name, out / name)
    cfg = json.loads((out / "config.json").read_text())
    cfg["auto_map"] = {"AutoConfig": "configuration_nemochonk.NemoChonkConfig",
                       "AutoModelForCausalLM": "modeling_nemochonk.NemoChonkForCausalLM"}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    return out


if __name__ == "__main__":
    model = build(sys.argv[1])
    model.to(torch.bfloat16)
    keep_expert_dtypes(model)
    save(model, sys.argv[1])
    print("saved", sys.argv[1])
