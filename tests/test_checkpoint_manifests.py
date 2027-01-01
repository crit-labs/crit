"""The model plugins' loads planned over every real checkpoint crit targets, from their manifests (tests/manifests:
the safetensors headers and configs, no weights; tests/support/manifests.py writes them), on the CPU.

Each checkpoint whose model_type a finished model plugin serves (models/cache) loads through that plugin's own code
(tests/support/dry_plan.py: its ComposedModel over the manifest's headers, the slots filled by stand-ins that take the formats the
library's plugins take), with its lookup tables on the device and off it, and must read every tensor of the
checkpoint outside its vision and audio towers: a tensor no part of the model reads is one its load ignores (a
table's scale left behind, a draft layer dropped), unless the plugin's layout declares that kind of tensor unread
with its reason (`unread`: a static scale its arithmetic computes itself). A checkpoint no model plugin serves is
listed, not failed."""
from pathlib import Path
import tempfile
import unittest

from support import manifests

try:
    import torch
    from support import dry_plan
except ImportError:   # pragma: no cover - torch is in every environment the plugin tests run in
    torch = None


class ManifestFileTests(unittest.TestCase):
    def test_a_manifest_keeps_every_tensors_name_dtype_and_shape_and_small_values(self):
        import json
        import struct
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
            entries, data = {}, b""
            names = [f"model.layers.{i}.mlp.experts.{e}.gate_proj.weight" for i in range(3) for e in range(4)]
            names += ["model.layers.1.ple.multipliers", "model.layers.7.self_attn.q_proj.weight"]
            for name in names:
                shape, dtype = ([2], "I64") if "multipliers" in name else ([4, 8], "BF16")
                size = 2 * 8 if dtype == "I64" else 4 * 8 * 2
                payload = bytes(range(size)) if dtype == "I64" else bytes(size)
                entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + size]}
                data += payload
            header = json.dumps(entries).encode()
            (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
            manifest = manifests.read(folder, name="probe")
            path = manifests.write(manifest, folder / "probe.json.gz")
            found = manifests.tensors(manifests.load(path))
            self.assertEqual(sorted(found), sorted(names))
            self.assertEqual(found["model.layers.2.mlp.experts.3.gate_proj.weight"].shape, (4, 8))
            self.assertEqual(found["model.layers.1.ple.multipliers"].value, bytes(range(16)))
            experts = next(g for g in manifest["groups"] if "experts" in g["name"])
            self.assertEqual(experts["grid"], [[[0, 2]], [[0, 3]]])   # 12 tensors as two ranges


class LayerCutTests(unittest.TestCase):
    def test_a_cut_reads_a_config_nested_under_llm_config_that_lists_its_layer_kinds(self):
        # A multimodal release: its text config under llm_config, no num_hidden_layers, its layers' kinds by block type
        from crit.preflight import cut as layer_cut
        config = {"model_type": "wrapper", "llm_config": {
            "hidden_size": 8, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "layers_block_type": ["mamba", "moe", "mamba", "attention", "moe", "mamba"]}}
        self.assertEqual(layer_cut.default_layers(config), [0, 1, 2, 3])
        cut = layer_cut.Cut([0, 1, 3], 6).config(config)
        self.assertEqual(cut["llm_config"]["layers_block_type"], ["mamba", "moe", "attention"])
        self.assertNotIn("num_hidden_layers", cut["llm_config"])   # its count stays its kinds' list's length
        self.assertIs(layer_cut.text_config(config), config["llm_config"])
        with self.assertRaisesRegex(ValueError, "neither num_hidden_layers"):
            layer_cut.default_layers({"hidden_size": 8})

    def test_a_cut_keeps_the_letters_of_its_layers_in_a_layer_type_pattern(self):
        from crit.preflight import cut as layer_cut
        config = {"model_type": "hybrid", "num_hidden_layers": 6, "hidden_size": 8, "n_routed_experts": 4,
                  "num_experts_per_tok": 2, "hybrid_override_pattern": "MEMEM*"}
        self.assertEqual(layer_cut.default_layers(config), [0, 1, 2, 3, 4, 5])
        cut = layer_cut.Cut([0, 1, 5], 6).config(config)
        self.assertEqual((cut["hybrid_override_pattern"], cut["num_hidden_layers"]), ("ME*", 3))

    def test_a_cut_keeps_its_layers_byte_for_byte_and_rewrites_every_layer_reference(self):
        import json
        import os
        import struct
        from crit.preflight import cut as layer_cut
        from crit_core.model.safetensors import INDEX_NAME, inspect_safetensors

        def shard(path, tensors):
            entries, data = {}, b""
            for name, payload in tensors.items():
                entries[name] = {"dtype": "U8", "shape": [len(payload)], "data_offsets": [len(data), len(data) + len(payload)]}
                data += payload
            header = json.dumps(entries).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + data)

        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "source"), Path(folder, "cut")
            source.mkdir()
            layers = {f"model.layers.{i}.{part}.weight": bytes([i, n]) * 8
                      for i in range(4) for n, part in enumerate(("mlp.experts.0.up_proj", "self_attn.q_proj"))}
            shard(source / "model-1.safetensors", {**layers, "model.embed_tokens.weight": b"e" * 16,
                                                   "model.visual.blocks.0.weight": b"v" * 16,
                                                   "mtp.layers.0.mlp.gate.weight": b"m" * 16})
            shard(source / "table.safetensors", {"model.layers.2.ple.ngram_embedding.shard_0.weight": b"t" * 64})
            weight_map = {n: "model-1.safetensors" for n in [*layers, "model.embed_tokens.weight",
                                                             "model.visual.blocks.0.weight",
                                                             "mtp.layers.0.mlp.gate.weight"]}
            weight_map["model.layers.2.ple.ngram_embedding.shard_0.weight"] = "table.safetensors"
            (source / INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
            quant = {"targets": [f"model.layers.{i}.mlp.experts" for i in range(4)],
                     "ignore": ["model.layers.1.self_attn*", "model.layers.2.self_attn*", "mtp.layers.0.self_attn*"],
                     "quantized_layers": {f"model.layers.{i}.self_attn.q_proj": {"quant_algo": "MXFP8"} for i in range(4)}}
            config = {"model_type": "probe", "num_hidden_layers": 4, "ple_layer_ids": [3], "mlp_only_layers": [0],
                      "layer_types": ["linear", "linear", "linear", "full"], "quantization_config": quant}
            (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (source / "tokenizer.json").write_text("{}", encoding="utf-8")
            summary = layer_cut.cut(source, target, [0, 2, 3])
            found = json.loads((target / "config.json").read_text(encoding="utf-8"))
            self.assertEqual((found["num_hidden_layers"], found["layer_types"], found["ple_layer_ids"],
                              found["mlp_only_layers"]), (3, ["linear", "linear", "full"], [2], [0]))
            q = found["quantization_config"]
            self.assertEqual(q["targets"], [f"model.layers.{i}.mlp.experts" for i in range(3)])
            self.assertEqual(q["ignore"], ["model.layers.1.self_attn*", "mtp.layers.0.self_attn*"])
            self.assertEqual(sorted(q["quantized_layers"]), [f"model.layers.{i}.self_attn.q_proj" for i in range(3)])
            # the table's shard keeps its own name for its layer 2... renumbered to 1: written again, not linked
            self.assertEqual(summary["linked"], [])
            got = {}
            for name in ("model-1.safetensors", "table.safetensors"):
                data = (target / name).read_bytes()
                got.update({t.name: data[t.data_begin:t.data_end] for t in inspect_safetensors(target / name).tensors})
            self.assertEqual(got["model.layers.1.mlp.experts.0.up_proj.weight"], layers["model.layers.2.mlp.experts.0.up_proj.weight"])
            self.assertEqual(got["model.layers.2.self_attn.q_proj.weight"], layers["model.layers.3.self_attn.q_proj.weight"])
            self.assertEqual(got["model.layers.1.ple.ngram_embedding.shard_0.weight"], b"t" * 64)
            self.assertEqual(got["mtp.layers.0.mlp.gate.weight"], b"m" * 16)
            self.assertNotIn("model.visual.blocks.0.weight", got)
            self.assertEqual(sorted(json.loads((target / INDEX_NAME).read_text())["weight_map"]), sorted(got))
            self.assertTrue((target / "tokenizer.json").is_file())
            # a prefix of the layers renames nothing: a shard of kept tensors alone is the same file
            prefix = layer_cut.cut(source, Path(folder, "prefix"), [0, 1, 2])
            self.assertEqual(prefix["linked"], ["table.safetensors"])
            self.assertEqual(os.stat(source / "table.safetensors").st_ino,
                             os.stat(Path(folder, "prefix", "table.safetensors")).st_ino)

    def test_a_gguf_is_cut_block_by_block_with_its_metadata(self):
        import json
        from crit.preflight import cut as layer_cut
        from crit_core.model import open_model
        from gguf_writer import gguf_bytes
        arch = "deepseek2"
        metadata = [("general.architecture", arch), (f"{arch}.block_count", 5), (f"{arch}.nextn_predict_layers", 1),
                    (f"{arch}.leading_dense_block_count", 1), (f"{arch}.attention.window", [True, False, True, False, False]),
                    (f"{arch}.ple.layers", [0, 2]), (f"{arch}.ple.offsets", [1, 2, 3, 4, 5, 6]),
                    (f"{arch}.ple.file", "table.gguf"), ("tokenizer.ggml.tokens", ["a", "b", "c", "d", "e"]),
                    ("general.name", "probe")]
        tensors = [("token_embd.weight", "F32", (5, 4), bytes(range(80)))]
        tensors += [(f"blk.{i}.ffn_up.weight", "Q8_0", (3, 32), bytes([i]) * 102) for i in range(5)]
        config = {"model_type": "probe", "num_hidden_layers": 4, "joined": [1, 3],
                  "layer_types": ["full_attention", "sliding_attention", "full_attention", "full_attention"]}
        plugin = {"layout": {"before": [{"block": "table", "layers": "joined"}]}}
        self.assertEqual(layer_cut.table_keys(plugin), ("ple_layer_ids", "joined"))
        self.assertEqual(layer_cut.default_layers(config, ("joined",)), [0, 1])
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "source"), Path(folder, "cut")
            source.mkdir()
            (source / "model.gguf").write_bytes(gguf_bytes(metadata, tensors))
            (source / "table.gguf").write_bytes(gguf_bytes([("general.architecture", arch)],
                                                           [("per_layer_token_embd.weight", "BF16", (6, 4))]))
            (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
            summary = layer_cut.cut(source, target, [0, 1, 2], tables=("joined",))
            self.assertEqual((summary["linked"], summary["written"]), (["table.gguf"], ["model.gguf"]))
            found, whole = open_model(target), open_model(source)
            get = found.weights.get
            self.assertEqual((get(".block_count"), get(".leading_dense_block_count"), get(".attention.window")),
                             (4, 1, (True, False, True, False)))   # three layers and the draft block
            self.assertEqual(found.draft_blocks, {3})
            self.assertEqual((get(".ple.layers"), get(".ple.offsets")), ((0, 2), (1, 2, 3, 4, 5, 6)))
            self.assertEqual(get("tokenizer.ggml.tokens"), ("a", "b", "c", "d", "e"))
            self.assertEqual(found.weights.files[0].value_types, whole.weights.files[0].value_types)
            self.assertEqual(found.json("config.json")["num_hidden_layers"], 3)
            for new, old in enumerate((0, 1, 2, 4)):
                tensor = found.tensors[f"blk.{new}.ffn_up.weight"]
                self.assertEqual(tensor.shard.read_bytes()[tensor.data_begin:tensor.data_end], bytes([old]) * 102)
            layer_cut.cut(source, Path(folder, "one"), [1, 2], tables=("joined",))   # a layer renumbered
            get = open_model(Path(folder, "one")).weights.get
            self.assertEqual((get(".ple.layers"), get(".ple.offsets"), get(".leading_dense_block_count")),
                             ((1,), (4, 5, 6), 0))


@unittest.skipIf(torch is None, "torch")
class DeclaredUnreadTests(unittest.TestCase):
    """A layout's `unread` declarations excuse the tensors they name alone: any other tensor left unread still fails."""
    DECLARED = [{"names": r"^layers\.\d+\.(q|o)_proj\.input_scale$", "beside": "F8_E4M3", "reason": "per-row scaling"},
                {"names": r"^mtp\.layers\.\d+\.k_proj\.k_scale$", "reason": "its pool's own scales"}]
    DTYPES = {"layers.0.q_proj.weight": "F8_E4M3", "layers.0.q_proj.input_scale": "F32",
              "layers.0.o_proj.weight": "U8", "layers.0.o_proj.input_scale": "F32",
              "layers.0.q_proj.weight_scale": "F32", "mtp.layers.0.k_proj.weight": "BF16",
              "mtp.layers.0.k_proj.k_scale": "F32", "mtp.layers.0.v_proj.v_scale": "F32",
              "vision_tower.blocks.0.weight": "BF16"}

    def test_a_declared_kind_is_excused_with_its_reason(self):
        seen = {"layers.0.q_proj.weight", "layers.0.o_proj.weight", "layers.0.o_proj.input_scale",
                "layers.0.q_proj.weight_scale", "mtp.layers.0.k_proj.weight", "mtp.layers.0.v_proj.v_scale"}
        left, declared = dry_plan.unread(self.DTYPES, seen, self.DECLARED)
        self.assertEqual((left, declared), ([], {"per-row scaling": 1, "its pool's own scales": 1}))

    def test_an_undeclared_unread_tensor_still_fails(self):
        # nothing read: the weights and scales no declaration names, the input scale beside an NVFP4 (U8) weight a
        # declaration beside F8_E4M3 does not excuse, and a v_scale no pattern matches are all listed
        left, declared = dry_plan.unread(self.DTYPES, set(), self.DECLARED)
        self.assertEqual(left, ["layers.0.o_proj.input_scale", "layers.0.o_proj.weight", "layers.0.q_proj.weight",
                                "layers.0.q_proj.weight_scale", "mtp.layers.0.k_proj.weight",
                                "mtp.layers.0.v_proj.v_scale"])
        self.assertEqual(declared, {"per-row scaling": 1, "its pool's own scales": 1})
        self.assertEqual(dry_plan.unread(self.DTYPES, set(), ())[0][:2],   # no declarations: every one listed
                         ["layers.0.o_proj.input_scale", "layers.0.o_proj.weight"])


_PLANS = {}


def planned(name, manifest, placement):
    """dry_plan.plan's report of a checkpoint's load, planned once for the tests that read it (ten seconds for a
    checkpoint of 375,000 tensors)."""
    if (name, placement) not in _PLANS:
        _PLANS[name, placement] = dry_plan.plan(manifest, placement)
    return _PLANS[name, placement]


@unittest.skipIf(torch is None, "torch")
class ManifestPlanTests(unittest.TestCase):
    def test_every_covered_checkpoint_loads_and_reads_every_tensor(self):
        found = manifests.available()
        self.assertTrue(found, "tests/manifests holds the target checkpoints' manifests")
        uncovered = []
        for name, path in found.items():
            manifest = manifests.load(path)
            for placement in ("tables-on", "tables-off"):
                with self.subTest(checkpoint=name, placement=placement):
                    report = planned(name, manifest, placement)
                    if not report["covered"]:
                        uncovered.append(f"{name} ({report['model_type']})")
                        break
                    self.assertIsNone(report["error"], report["error"])
                    self.assertEqual(report["unread"][:10], [], f"{len(report['unread'])} tensors no part of the "
                                                                 "model read")
        if uncovered:
            print("checkpoints no finished model plugin serves: " + ", ".join(uncovered))

    def test_a_draft_layers_link_reserve_counts_every_plan_of_a_captured_round(self):
        # FP4-Local Flash-Next stores its draft layer's experts W4A16 beside the decoder's W4A4: beside the CPU tier
        # that layer's misses go over the link, from a reserve of the slots one decode round routes in it. A captured
        # round lists its victims once, and the draft layer runs each request's catch-up (width + 1 columns) and then
        # its chain's width - 1 steps in it: 4 requests at width 3 and top 10 route 4 x 6 x 10 = 240, not the catch-up's
        # 160 alone, so the reserve is 240 and a prompt takes 512 + 240 + 1 = 753 of the cache's slots.
        found = manifests.available()
        name = "nvidia-Qwen3.8-Flash-Next-FP4-Local"
        if name not in found:
            self.skipTest(f"no {name} manifest")
        report = planned(name, manifests.load(found[name]), "tables-on")
        self.assertIsNone(report["error"], report["error"])
        begun = report["experts"]
        draft = begun["layers"] - 1
        self.assertEqual((begun["a4"][draft], {begun["a4"][layer] for layer in range(draft)}), (False, {True}))
        concurrency, width = 4, 3   # the models core's defaults
        self.assertEqual((begun["decode_rows"], begun["top"]), (concurrency * (width + 1 + width - 1), 10))
        reserve = min(begun["experts"], begun["decode_rows"] * begun["top"])
        self.assertEqual((reserve, begun["experts"] + reserve + 1), (240, 753))


if __name__ == "__main__":
    unittest.main()
