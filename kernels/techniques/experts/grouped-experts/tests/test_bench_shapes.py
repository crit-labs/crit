"""grouped-experts' sweep benches find the routed experts' shapes in a model by how it stores them, without a GPU."""
import importlib.util
from pathlib import Path
import sys

import pytest

from crit_kernels.model import Model

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "tests"))
from support import layouts  # noqa: E402

CONFIG = {"model_type": "layouts", "hidden_size": 128, "moe_intermediate_size": 128, "num_experts": 8,
          "num_experts_per_tok": 2}
NVFP4 = {"weight": ("U8", (128, 64)), "weight_scale": ("F8_E4M3", (128, 8)), "weight_scale_2": ("F32", ())}
AWQ = {"qweight": ("I32", (128, 16)), "qzeros": ("I32", (1, 16)), "scales": ("F16", (1, 128))}
# what the experts store: (their tensors, the quantization config, (the format the kernels name it, a4) of each shape)
STORED = {
    "input scales": ({**NVFP4, "input_scale": ("F32", ())}, {"quant_method": "modelopt"}, {("nvfp4", 0), ("nvfp4", 1)}),
    "no input scale": (NVFP4, {"quant_method": "modelopt"}, {("nvfp4", 0)}),
    "a scale a row": ({"weight": ("F8_E4M3", (128, 128)), "weight_scale": ("F32", (128, 1))}, {}, {("fp8:channel", 0)}),
    "a scale a block": ({"weight": ("F8_E4M3", (256, 128)), "weight_scale": ("F32", (2, 1))}, {}, {("fp8:block", 0)}),
    "awq": (AWQ, {"quant_method": "awq", "bits": 4, "group_size": 128}, {("int4_zp", 0)}),
    "plain": ({"weight": ("BF16", (128, 128))}, {}, {("bf16", 0)}),
    "exponents (no pass)": ({"weight": ("F8_E4M3", (128, 128)), "weight_scale": ("U8", (128, 4))}, {}, set()),
}


@pytest.mark.parametrize("stored", STORED)
def test_the_experts_shapes_follow_how_the_checkpoint_stores_them(tmp_path, stored):
    spec = importlib.util.spec_from_file_location("grouped_experts_bench", Path(__file__).parents[1] / "bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    tensors, quantization, want = STORED[stored]
    folder = layouts.describe(tmp_path, {"config.json": {**CONFIG, "quantization_config": quantization}})
    layouts.shard(folder / "model.safetensors", {f"model.layers.0.mlp.experts.{e}.up_proj.{suffix}": entry
                                                 for e in range(8) for suffix, entry in tensors.items()})
    shapes = bench.expert_shapes(Model(folder))
    assert {(bench.NAMES[s["format"]], s["a4"]) for s in shapes} == want
    assert {(s["hidden"], s["experts"], s["top"]) for s in shapes} <= {(128, 8, 2)}
