"""One small model in every way checkpoints lay a model out: LAYOUTS place its files, CONFIGS its quantization config,
MATRICES hold a matrix of every format an engine runs as stored. Whatever reads checkpoints has to read the same
model from all of them (tests/test_checkpoint_layouts.py).

    path = layouts.write(folder, layout="shards in a subfolder", config="llm_config")

INTEGERS are the schemes of integer and trellis codes, each a checkpoint of its own with its config. The tensors'
bytes are counted (no two blocks of them alike), so a reader that hands over the wrong ones is told apart.
"""
import json
import math
from pathlib import Path
import struct

from crit_core.model.safetensors import DTYPE_BITS

# {matrix: (its tensors by suffix, (dtype, shape), its logical shape, its format)}
MATRICES = {
    "model.embed_tokens": ({"weight": ("BF16", (96, 64))}, (96, 64), "bf16"),
    "model.layers.0.self_attn.q_proj": ({"weight": ("U8", (64, 32)), "weight_scale": ("F8_E4M3", (64, 4)),
                                         "weight_scale_2": ("F32", ()), "input_scale": ("F32", ())}, (64, 64), "nvfp4"),
    "model.layers.0.self_attn.k_proj": ({"weight": ("U8", (32, 32)), "weight_scale": ("F8_E4M3", (32, 4)),
                                         "weight_scale_2": ("F32", ())}, (32, 64), "nvfp4"),   # no scale of its inputs
    "model.layers.0.self_attn.v_proj": ({"weight": ("U8", (32, 32)), "weight_scale.nvfp4_csf_fixed": ("U8", (2, 48)),
                                         "weight_scale.nvfp4_csf_exceptions": ("U32", (1,)),
                                         "weight_scale_2": ("F32", ())}, (32, 64), "nvfp4"),   # compressed scales
    "model.layers.0.self_attn.o_proj": ({"weight": ("F8_E4M3", (64, 64)), "weight_scale": ("F32", (64, 1))},
                                        (64, 64), "fp8:channel"),
    "model.layers.0.mlp.gate_proj": ({"weight": ("F8_E4M3", (128, 64)), "weight_scale": ("U8", (128, 2))},
                                     (128, 64), "mxfp8"),
    "model.layers.0.mlp.router": ({"weight": ("F8_E4M3", (8, 32)), "weight_scale": ("U8", (8, 1))}, (8, 32), "mxfp8"),
    "model.layers.0.mlp.up_proj": ({"weight": ("F8_E4M3", (128, 64)), "weight_scale": ("F32", (4, 2))},
                                   (128, 64), "fp8:block"),
    "model.layers.0.mlp.down_proj": ({"weight": ("F8_E4M3", (64, 128)), "weight_scale": ("F32", (1,))},
                                     (64, 128), "fp8:tensor"),
    "model.layers.1.mlp.experts.up_proj": ({"weight": ("BF16", (4, 32, 64))}, (4, 32, 64), "bf16"),   # a stack
    "model.layers.1.memory.shard_0": ({"weight": ("U8", (16, 32)), "weight_scale": ("F8_E4M3", (16, 4))},
                                      (16, 64), None),   # a table's shard: its scale is stored once for all of them
    "lm_head": ({"weight": ("F32", (96, 64))}, (96, 64), "bf16"),
    "mtp.layers.0.self_attn.q_proj": ({"weight": ("BF16", (64, 64))}, (64, 64), "bf16"),
}
OTHERS = {"model.norm.weight": ("BF16", (64,)), "model.layers.1.memory.weight_scale_2": ("F32", ())}
TENSORS = {**{f"{base}.{suffix}": entry for base, (tensors, _, _) in MATRICES.items()
              for suffix, entry in tensors.items()}, **OTHERS}
QUANTIZATION = {"quant_method": "modelopt", "quant_algo": "MIXED"}
CONFIG = {"model_type": "layouts", "num_hidden_layers": 2, "hidden_size": 64, "vocab_size": 96}
CONFIGS = {
    "root": {"config.json": {**CONFIG, "quantization_config": QUANTIZATION}},
    "text_config": {"config.json": {"model_type": "wrapper", "text_config": {**CONFIG,
                                                                             "quantization_config": QUANTIZATION}}},
    "llm_config": {"config.json": {"model_type": "wrapper", "llm_config": {**CONFIG,
                                                                           "quantization_config": QUANTIZATION}}},
    "hf_quant_config.json": {"config.json": CONFIG, "hf_quant_config.json": {
        "producer": {"name": "modelopt"}, "quantization": {"quant_algo": "MIXED"}}},
}

# {scheme: (config.json's quantization_config, a matrix's tensors, its logical shape, bits a weight, group of a scale)}
INTEGERS = {
    "awq": ({"quant_method": "awq", "bits": 4, "group_size": 32, "version": "gemm"},
            {"qweight": ("I32", (64, 12)), "qzeros": ("I32", (2, 12)), "scales": ("F16", (2, 96))}, (96, 64), 4, 32),
    "gptq": ({"quant_method": "gptq", "bits": 4, "group_size": 64},
             {"qweight": ("I32", (16, 96)), "qzeros": ("I32", (2, 12)), "scales": ("F16", (2, 96))}, (96, 128), 4, 64),
    "int": ({"quant_method": "compressed-tensors", "config_groups": {"group_0": {
        "targets": ["Linear"], "weights": {"num_bits": 4, "group_size": 32}}}},
            {"weight_packed": ("I32", (96, 8)), "weight_scale": ("BF16", (96, 2))}, (96, 64), 4, 32),
    "mlx": ({"bits": 4, "group_size": 64}, {"weight": ("U32", (96, 16)), "scales": ("F16", (96, 2)),
                                            "biases": ("F16", (96, 2))}, (96, 128), 4, 64),
    "exl3": ({"quant_method": "exl3"}, {"trellis": ("I16", (4, 6, 40)), "su": ("F16", (64,)), "sv": ("F16", (96,))},
             (96, 64), 2.5, None),
}


def nbytes(entry):
    return DTYPE_BITS[entry[0]] * math.prod(entry[1]) // 8


def shard(path, tensors, seed=0):
    """A safetensors file of {name: (dtype, shape)}, its bytes counted from `seed`; returns the path."""
    header, at = {}, 0
    for name, entry in tensors.items():
        header[name] = {"dtype": entry[0], "shape": list(entry[1]), "data_offsets": [at, at + nbytes(entry)]}
        at += nbytes(entry)
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = b"".join(struct.pack("<I", seed + k) for k in range(at // 4 + 1))
    path.write_bytes(struct.pack("<Q", len(data)) + data + count[:at])
    return path


def _halves():
    names = list(TENSORS)
    return ({name: TENSORS[name] for name in names[::2]}, {name: TENSORS[name] for name in names[1::2]})


def _apart():
    draft = {name: entry for name, entry in TENSORS.items() if name.startswith("mtp.")}
    return {name: entry for name, entry in TENSORS.items() if name not in draft}, draft


def _index(folder, files):
    weight_map = {name: file for file, tensors in files.items() for name in tensors}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    for k, (file, tensors) in enumerate(files.items()):
        shard(folder / file, tensors, seed=k << 20)


def _one_file(folder):
    shard(folder / "model.safetensors", TENSORS)


def _shards(folder):
    _index(folder, dict(zip(("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), _halves())))


def _subfolder(folder):
    _index(folder, dict(zip(("tensors/a.safetensors", "tensors/b.safetensors"), _halves())))


def _draft_apart(folder):
    model, draft = _apart()
    _index(folder, {"model-00001-of-00001.safetensors": model})
    shard(folder / "draft_layer.safetensors", draft, seed=1 << 20)


def _draft_beside_one_file(folder):
    model, draft = _apart()
    shard(folder / "model.safetensors", model)
    shard(folder / "model-mtp.safetensors", draft, seed=1 << 20)


def _no_index(folder):
    for k, (name, tensors) in enumerate(zip(("part-a", "part-b"), _halves())):
        shard(folder / f"{name}.safetensors", tensors, seed=k << 20)


def _second_copy(folder):
    _shards(folder)
    shard(folder / "consolidated.safetensors", {"layers.0.attention.wq.weight": ("BF16", (64, 64))}, seed=1 << 21)


LAYOUTS = {"one file": _one_file, "shards": _shards, "shards in a subfolder": _subfolder,
           "a draft layer the index does not name": _draft_apart, "a draft layer beside one file": _draft_beside_one_file,
           "files without an index": _no_index, "a second copy under its own names": _second_copy}


def describe(folder, files):
    """Write description files ({name: JSON value}) into `folder`; returns it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (folder / name).write_text(json.dumps(value), encoding="utf-8")
    return folder


def write(folder, layout="one file", config="root"):
    """The model in `layout`, its quantization config where `config` keeps it, in `folder`; returns the folder."""
    folder = describe(folder, CONFIGS[config])
    LAYOUTS[layout](folder)
    return folder


def write_integers(folder, scheme):
    """A checkpoint of one matrix, model.layers.0.mlp.up_proj, in INTEGERS' `scheme`; returns the folder."""
    quantization, tensors = INTEGERS[scheme][:2]
    key = "quantization" if scheme == "mlx" else "quantization_config"
    folder = describe(folder, {"config.json": {**CONFIG, key: quantization}})
    shard(folder / "model.safetensors", {f"model.layers.0.mlp.up_proj.{suffix}": entry
                                         for suffix, entry in tensors.items()})
    return folder
