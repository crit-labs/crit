"""What a sweep finds in a checkpoint (crit_kernels.model.Model): the matrices rows are multiplied by, alike in every
layout and format a model comes in (tests/support/layouts.py), or the matrices an engine loaded in their place."""
import json
from pathlib import Path
import sys

import pytest

from crit_kernels.model import Model, loaded_matrices
from crit_kernels.weight_formats import int4_shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
from gguf_writer import gguf_bytes  # noqa: E402
from support import layouts  # noqa: E402

UP = "model.layers.0.mlp.up_proj"


@pytest.mark.parametrize("layout", layouts.LAYOUTS)
def test_every_layout_gives_the_same_matrices(tmp_path, layout):
    """Each by the name an engine's facts give its format, but for the lookup table (a head is stored beside it) and a
    table's shard."""
    model = Model(layouts.write(tmp_path, layout))
    found = {m["name"]: m for m in model.stored()}
    assert {name: (m["N"], m["K"], m["format"]) for name, m in found.items()} == {
        base: (*shape[-2:], format.split(":")[0]) for base, (_, shape, format) in layouts.MATRICES.items()
        if format and base != "model.embed_tokens"}
    assert {name: m["experts"] for name, m in found.items() if "experts" in m} == {
        "model.layers.1.mlp.experts.up_proj": 4}
    assert model.tensors == layouts.TENSORS and model.quantization == layouts.QUANTIZATION


def test_matrices_include_the_stacks_engines_load(tmp_path):
    """Siblings of one module that read the same input (q, k, v; gate and up) are also swept as one stacked matrix."""
    (stack,) = (m for m in Model(layouts.write(tmp_path)).matrices() if "stacked" in m)   # o_proj reads another input
    assert stack == {"name": "model.layers.0.self_attn.k_proj|q_proj|v_proj", "N": 128, "K": 64, "format": "nvfp4",
                     "stacked": [f"model.layers.0.self_attn.{part}_proj" for part in "kqv"]}


def test_the_table_a_head_is_tied_to_is_the_heads_matrix(tmp_path):
    table = {"model.embed_tokens.weight": ("F16", (96, 64)), "model.vision.pos_embed.weight": ("F16", (32, 64))}
    layouts.shard(layouts.describe(tmp_path, {"config.json": layouts.CONFIG}) / "model.safetensors", table)
    assert Model(tmp_path).matrices() == [{"name": "model.embed_tokens", "N": 96, "K": 64, "format": "bf16"}]


def test_integer_and_trellis_matrices_by_what_they_store(tmp_path):
    """AWQ's and GPTQ's are int4_zp keys with their group (weight_formats), no format an engine runs as stored."""
    for scheme in ("awq", "gptq"):
        _, _, (n, k), _, group = layouts.INTEGERS[scheme]
        model = Model(layouts.write_integers(tmp_path / scheme, scheme))
        assert int4_shapes(model) == [{"name": UP, "weights": 4, "N": n, "K": k, "group": group}]
        assert model.matrices() == []
    model = Model(layouts.write_integers(tmp_path / "exl3", "exl3"))
    assert model.matrices() == [{"name": UP, "N": 96, "K": 64, "format": "exl3", "bits": 2.5}]
    assert int4_shapes(model) == []


def test_a_lone_gguf_files_matrices_are_its_shapes(tmp_path):
    """By their GGUF type, an expert stack with its count; its lookup table and norms are left out, and its config is
    the one Core derives."""
    tensors = [("blk.0.attn_q.weight", "Q4_K", (4, 256)), ("blk.0.ffn_up_exps.weight", "IQ3_S", (2, 3, 256)),
               ("blk.0.attn_norm.weight", "F32", (32,)), ("token_embd.weight", "Q8_0", (8, 256)),
               ("output.weight", "F16", (8, 256)), ("blk.0.attn_k.weight", "TQ2_0", (4, 256))]
    metadata = [("general.architecture", "llama"), ("llama.embedding_length", 256), ("llama.block_count", 1),
                ("llama.feed_forward_length", 512), ("llama.attention.head_count", 4), ("llama.context_length", 64),
                ("llama.attention.layer_norm_rms_epsilon", 1e-5), ("llama.vocab_size", 8)]
    path = tmp_path / "model.gguf"
    path.write_bytes(gguf_bytes(metadata, tensors))
    model = Model(path)
    assert {m["name"]: m for m in model.matrices()} == {
        "blk.0.attn_q": {"name": "blk.0.attn_q", "N": 4, "K": 256, "format": "Q4_K"},
        "blk.0.ffn_up_exps": {"name": "blk.0.ffn_up_exps", "N": 3, "K": 256, "format": "IQ3_S", "experts": 2},
        "output": {"name": "output", "N": 8, "K": 256, "format": "bf16"},
        "blk.0.attn_k": {"name": "blk.0.attn_k", "N": 4, "K": 256, "format": "TQ2_0"}}
    assert model.get("hidden_size") == 256


def test_the_matrices_an_engine_loaded_replace_the_checkpoints_own(tmp_path):
    """crit run serve --check's report keeps the served engine's facts."""
    matrices = [{"N": 6144, "K": 5120, "format": "fp8"}, {"N": 34816, "K": 5120, "format": "nvfp4"}]
    report = {"attempt_id": "attempt-0002", "checks": [
        {"name": "consecutive", "state": "passed"},
        {"name": "draft_bytes", "state": "passed", "engine_facts": {"matrices": matrices}}]}
    path = tmp_path / "serve-check-attempt-0002.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert Model(tmp_path, loaded_matrices(path)).matrices() == [
        {"name": f"loaded.{k}", **matrix} for k, matrix in enumerate(matrices)]
    (tmp_path / "empty.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no loaded matrices"):
        loaded_matrices(tmp_path / "empty.json")
    with pytest.raises(FileNotFoundError, match="holds no checkpoint"):
        Model(tmp_path)   # a folder without one has shapes only where they are given
