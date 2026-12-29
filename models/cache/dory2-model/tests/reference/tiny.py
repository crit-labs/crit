"""A small random Dory 2.0 checkpoint from the port beside this file (modeling_dory2.py), with every part the release
has: gated DeltaProduct, attention and MLP sublayers before, inside and after a loop of three passes, the loop's
conditioning (every head and adapter away from zero), its seam and its state update.

    python tiny.py OUT"""
import json
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modeling_dory2 as port  # noqa: E402
from configuration_dory2 import KINDS, Dory2Config  # noqa: E402

PATTERN, SPANS, LOOPS = "M-*-M-M*-M-*", (4, 5, 3), 3   # sublayers; before, in and after the loop; its passes


def config(**changed):
    return Dory2Config(**{**dict(
        vocab_size=256, hidden_size=64, num_hidden_layers=len(PATTERN), layer_types=[KINDS[s] for s in PATTERN],
        n_input_layers=SPANS[0], n_recurrent_layers=SPANS[1], n_output_layers=SPANS[2], n_recurrent_loops=LOOPS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=128, linear_num_value_heads=8,
        linear_value_head_dim=16, linear_num_key_heads=2, linear_key_head_dim=16, loop_conditioning_hidden_size=16,
        loop_adapter_rank=8, max_position_embeddings=4096, dtype="bfloat16"), **changed})


def build(seed=0, **changed):
    torch.manual_seed(seed)
    model = port.Dory2ForCausalLM(config(**changed))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("norm.weight", "norm_f.weight")):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif ".loop_conditioning." in name or ".loop_conditioner." in name or ".loop_seam." in name:
                p.copy_(0.1 * torch.randn_like(p))   # scales, shifts and gates each move their row
            elif name.endswith("base_alpha_raw"):
                p.copy_(0.5 + 0.5 * torch.randn_like(p))
    return model


def code(folder):
    """The port's code beside a checkpoint, named in its config's auto_map."""
    folder = Path(folder)
    for name in ("configuration_dory2.py", "modeling_dory2.py"):
        shutil.copy(HERE / name, folder / name)
    path = folder / "config.json"
    found = json.loads(path.read_text(encoding="utf-8"))
    found["auto_map"] = {"AutoConfig": "configuration_dory2.Dory2Config",
                         "AutoModelForCausalLM": "modeling_dory2.Dory2ForCausalLM"}
    path.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    return folder


if __name__ == "__main__":
    made = build().to(torch.bfloat16)
    made.save_pretrained(sys.argv[1], safe_serialization=True)
    print("saved", code(sys.argv[1]))
