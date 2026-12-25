"""crit plugins offload: the library plugins' options for experts larger than the device, derived from config.json and
crit Eval's placement, and a routing trace replayed through the expert cache's residency offline."""
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "models/core/python", "cli", "tests"): sys.path.insert(0, str(ROOT / _folder))
from crit import offload  # noqa: E402
from crit_core.model import open_model  # noqa: E402
from support import layouts  # noqa: E402

CONFIG = {"architectures": ["Qwen4ExpForConditionalGeneration"],
          "text_config": {"num_experts": 64, "num_experts_per_tok": 4, "moe_intermediate_size": 128,
                          "hidden_size": 256, "num_hidden_layers": 6},
          "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                  "quantized_layers": {"layers.0.mlp.experts": {"quant_algo": "NVFP4"}}}}


def expert(prefix, suffixes):
    """One expert's tensors under `prefix`, its three matrices each of `suffixes` ({suffix: (dtype, shape)})."""
    return {f"{prefix}.{part}_proj.{suffix}": entry for part in ("gate", "up", "down")
            for suffix, entry in suffixes.items()}


NVFP4 = {"weight": ("U8", (128, 128)), "weight_scale": ("F8_E4M3", (128, 16)), "weight_scale_2": ("F32", ())}
BF16 = {"weight": ("BF16", (128, 256))}


def placement(name="sparse_device_host", cache_bytes=None, floors=None, tables=None):
    return {"scenario": name, "expert_cache_bytes": cache_bytes, "lookup_tables": tables,
            "plain_pass_floor_ms": floors or {}, "plain_pass_ceiling_tps": {}}


class OffloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = layouts.describe(temp.name, {"config.json": CONFIG})
        layouts.shard(self.model / "model.safetensors", expert("model.layers.0.mlp.experts.0", NVFP4))
        self.size = offload.bundle_bytes("nvfp4", 256, 128)

    def plan(self, found, **kwargs):
        context = types.SimpleNamespace(placement=lambda *a, **k: found)
        kwargs.setdefault("vram_headroom_bytes", 1 << 30)   # not this machine's setting
        with mock.patch.dict(sys.modules, {"crit_eval.limits.context": context}):
            return offload.plan(self.model, {}, 4096, settings={}, **kwargs)

    def test_it_reads_the_experts_shape(self):
        self.assertEqual(offload.expert_shape(CONFIG), (6, 64, 4, 256, 128))
        self.assertIsNone(offload.expert_shape({"hidden_size": 8}))
        # A multimodal release's text config under llm_config, its layers listed by block type, ungated relu2 experts
        # in a latent width, its quantization at the root: read through the checkpoint's view
        nested = {"model_type": "wrapper", "quantization_config": {"quant_algo": "NVFP4"},
                  "llm_config": {"hidden_size": 64, "moe_latent_size": 32, "n_routed_experts": 8,
                                 "num_experts_per_tok": 2, "moe_intermediate_size": 48, "mlp_hidden_act": "relu2",
                                 "layers_block_type": ["mamba", "moe", "attention", "moe"]}}
        self.assertEqual(offload.expert_shape(nested), (2, 8, 2, 32, 48))
        self.assertFalse(offload.expert_gated(nested))
        self.assertTrue(offload.expert_gated(CONFIG))

    def test_the_experts_format_is_the_one_their_matrices_are_stored_in(self):
        # The config says what a release meant to quantize; the experts' own tensors say what it stores.
        expert0, fp8, integers = "model.layers.0.mlp.experts.0", ("F8_E4M3", (128, 256)), layouts.INTEGERS
        cases = [("nvfp4", expert(expert0, NVFP4), {}), ("bf16", expert(expert0, BF16), {}),
                 ("fp8:channel", expert(expert0, {"weight": fp8, "weight_scale": ("F32", (128, 1))}), {}),
                 ("fp8:block", expert(expert0, {"weight": fp8, "weight_scale": ("F32", (4, 8))}), {}),
                 ("mxfp8", expert(expert0, {"weight": fp8, "weight_scale": ("U8", (128, 8))}), {}),
                 ("int4_zp:32", expert(expert0, integers["awq"][1]), {"quantization_config": integers["awq"][0]}),
                 ("int4_zp:64", expert(expert0, integers["gptq"][1]), {"quantization_config": integers["gptq"][0]}),
                 ("mlx", expert(expert0, integers["mlx"][1]), {"quantization": integers["mlx"][0]}),
                 # a draft layer's experts left in 16 bits beside the decoder's: the format of most of them
                 ("nvfp4", {**expert(expert0, NVFP4), **expert("model.layers.1.mlp.experts.0", NVFP4),
                            **expert("mtp.layers.0.mlp.experts.0", BF16)}, {}),
                 ("bf16", expert("model.layers.0.mlp", NVFP4), {})]   # no matrix is an expert's
        for k, (format, tensors, config) in enumerate(cases):
            with self.subTest(case=k, format=format):
                folder = layouts.describe(self.model / f"model{k}", {"config.json": config})
                layouts.shard(folder / "model.safetensors", tensors)
                self.assertEqual(offload.expert_format(open_model(folder)), format)
        with self.assertRaisesRegex(ValueError, "an expert bundle is .*, not 'mlx'"):   # no engine keeps such bundles
            offload.bundle_bytes("mlx", 256, 128)
        # names of a release's own, as its model plugin's layout reads them
        plugin = {"layout": {"names": [["\\.moe\\.expert_(\\d+)\\.", ".mlp.experts.\\1."]]}}
        layouts.shard(self.model / "own" / "model.safetensors", expert("model.layers.0.moe.expert_7", NVFP4))
        own = open_model(self.model / "own")
        self.assertEqual((offload.expert_format(own), offload.expert_format(own, plugin)), ("bf16", "nvfp4"))

    def test_the_plugin_times_the_miss_path_where_the_cpus_floor_wins(self):
        value = self.plan(placement(cache_bytes=100 * self.size + 5, floors={"link": 30.0, "cpu": 17.0, "split": 15.0}),
                          cores=6)
        self.assertEqual(value["miss_path"], "cpu")
        self.assertEqual(value["selection"], {"experts": "expert-offload", "expert_source": "expert-tensors"})
        self.assertEqual(value["options"]["expert-offload"],
                         {"misses": "auto", "workers": 5})   # timed in the loaded engine
        self.assertEqual(value["cache"]["slots"], 100)
        preserve = self.plan(placement(cache_bytes=self.size, floors={"cpu": 1.0}), quality_mode="preserve",
                             vram_headroom_bytes=3 << 29)
        self.assertNotIn("prompt_arithmetic", preserve["options"]["expert-offload"])   # the plugin's own choice
        # The run's VRAM headroom is the device's to keep (Core's, from the candidate's configuration): no option.
        self.assertNotIn("margin_mib", preserve["options"]["expert-offload"])

    def test_the_link_alone_copies_misses_where_it_wins_or_the_cpu_cannot_compute_them(self):
        value = self.plan(placement(cache_bytes=10 * self.size, floors={"link": 10.0, "cpu": 17.0}))
        self.assertEqual(value["miss_path"], "link")
        self.assertEqual(value["options"]["expert-offload"]["misses"], "link")
        self.assertEqual(value["options"]["device-placement"]["off_device"], "")

    def test_lookup_tables_stay_off_the_device_beside_a_cache(self):
        value = self.plan(placement(cache_bytes=10 * self.size, floors={"link": 10.0},
                                    tables={"bytes": 3 << 30, "tier": "host"}))
        self.assertEqual(value["options"]["device-placement"]["off_device"], "tables.")
        self.assertTrue(any("token embeddings" in note and "embeddings slot" in note for note in value["notes"]))

    def test_recurrent_states_are_elastic_beside_the_cache_as_the_kv_pools_are(self):
        value = self.plan(placement(cache_bytes=10 * self.size, floors={"link": 10.0}))
        self.assertNotIn("sequential-recurrence", value["options"])
        text = {**CONFIG["text_config"], "full_attention_interval": 2}
        (self.model / "config.json").write_text(json.dumps({**CONFIG, "text_config": text}), encoding="utf-8")
        value = self.plan(placement(cache_bytes=10 * self.size, floors={"link": 10.0}))
        self.assertEqual(value["options"]["attention-state"], {"elastic": True})
        self.assertEqual(value["options"]["sequential-recurrence"], {"elastic": True})

    def test_experts_that_fit_need_no_cache(self):
        value = self.plan(placement("fits_device"))
        self.assertEqual(value["options"], {})

    def test_a_lone_gguf_plans_from_its_derived_config_and_its_experts_stored_formats(self):
        # A GGUF file without a folder of description files: its config is the one its metadata derives, its experts
        # are expert-offload's GGUF bundles in each layer's stored formats (a wider layer in pieces of the slot)
        sys.path.insert(0, str(ROOT / "tests"))
        from crit_core import registry
        from gguf_writer import gguf_bytes
        from test_core_source import TENSORS, metadata
        from crit_core.model.gguf_files import base_config

        def rule(model, get):
            config, _, _ = base_config(model, get)
            return {**config, "model_type": "crit_test_moe", "architectures": ["Qwen4ExpForCausalLM"],
                    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64}
        registry.register("gguf_config", {"crit-test-moe": rule})
        stacks = [(f"blk.{i}.ffn_{part}_exps.weight", kind, (4, rows, cols))
                  for i, kind in ((0, "Q8_0"), (1, "Q4_0"))
                  for part, rows, cols in (("gate", 64, 32), ("up", 64, 32), ("down", 32, 64))]
        gguf = self.model / "model.gguf"
        gguf.write_bytes(gguf_bytes(metadata("crit-test-moe"), TENSORS + stacks))
        (self.model / "config.json").unlink()
        weights = types.SimpleNamespace(tensors={name: types.SimpleNamespace(dtype=kind) for name, kind, _ in stacks})
        self.assertEqual(offload.gguf_formats(weights, 2), {0: ("Q8_0", "Q8_0"), 1: ("Q4_0", "Q4_0")})
        with self.assertRaisesRegex(ValueError, "experts of 2 layers, not the config's 3"):
            offload.gguf_formats(weights, 3)
        size = offload.gguf_bundle_bytes(weights, 2, 32, 64)
        self.model = gguf
        value = self.plan(placement(cache_bytes=10 * size, floors={"link": 10.0}))
        self.assertEqual(value["experts"], {"layers": 2, "per_layer": 4, "per_token": 2, "hidden": 32, "inter": 64,
                                            "format": "gguf", "bundle_bytes": size})
        self.assertEqual(value["cache"]["slots"], 10)

    def test_a_trace_is_replayed_at_several_sizes_and_copy_budgets(self):
        import numpy  # noqa: F401  (before plan() patches sys.modules: the replay's import is not taken back)
        rng = random.Random(3)
        hot = [rng.sample(range(64), 8) for _ in range(6)]   # skewed routing: most routes on 8 experts a layer
        trace = [(layer, rng.sample(hot[layer], 3) + rng.sample(range(64), 1)) for _ in range(200) for layer in range(6)]
        value = self.plan(placement(cache_bytes=60 * self.size, floors={"cpu": 1.0}), trace=trace)
        rows = value["trace"]["replay"]
        self.assertEqual({r["slots"] for r in rows}, {45, 60, 75})
        self.assertEqual({r["policy"] for r in rows}, {"recent", "static"})
        self.assertEqual({r["swaps"] for r in rows if r["policy"] == "recent"}, set(offload.SWAPS))
        best = value["trace"]["best"]
        self.assertGreater(best["hit_rate"], 0.5)
        self.assertEqual(value["options"]["expert-offload"]["swaps"], best["swaps"])
        more = {r["slots"]: r["hit_rate"] for r in rows if r["policy"] == "recent" and r["swaps"] == best["swaps"]}
        self.assertGreaterEqual(more[75], more[45])           # more slots never hit less on this routing
        self.assertIn("copies a round", offload.render(value))
        with self.assertRaisesRegex(ValueError, "outside"):
            offload.replay_trace([(9, [0])], 6, 64, 10)
        # With a profile the trace is also replayed with a pinned core: the hot experts pinned hit as the plain
        # rule does here, and a core of experts the trace never routes costs the hits their slots would have had.
        profile = [layer * 64 + e for layer in range(6) for e in hot[layer]]
        value = self.plan(placement(cache_bytes=60 * self.size, floors={"cpu": 1.0}), trace=trace, profile=profile)
        pinned = value["trace"]["pinned"]
        self.assertEqual([row["pinned"] for row in pinned], [0, 15, 30, 45])
        self.assertGreaterEqual(pinned[1]["hit_rate"], pinned[0]["hit_rate"] - 0.02)
        self.assertIn("15 pinned", offload.render(value))
        cold = [k for k in range(6 * 64) if k not in set(profile)]
        wrong = offload.replay_pinned(trace, 6, 64, 60, cold)
        self.assertLess(wrong[3]["hit_rate"], wrong[0]["hit_rate"] - 0.2)

    def test_a_trace_holds_the_draft_layers_routes_past_the_decoders(self):
        # A checkpoint with a routed draft (MTP) layer: the engine's cache numbers its experts past the decoder's
        # routed layers, and the trace record-routes writes holds them; the replay takes them as a layer of their own.
        import numpy  # noqa: F401  (before plan() patches sys.modules: the replay's import is not taken back)
        trace = [(layer, [layer, layer + 1]) for _ in range(50) for layer in range(7)]
        with self.assertRaisesRegex(ValueError, "outside 6 layers"):
            self.plan(placement(cache_bytes=60 * self.size, floors={"cpu": 1.0}), trace=trace)
        text = {**CONFIG["text_config"], "num_nextn_predict_layers": 1}
        (self.model / "config.json").write_text(json.dumps({**CONFIG, "text_config": text}), encoding="utf-8")
        value = self.plan(placement(cache_bytes=60 * self.size, floors={"cpu": 1.0}), trace=trace)
        self.assertGreater(value["trace"]["best"]["hit_rate"], 0.9)

    def test_a_trace_reads_from_json_or_json_lines(self):
        path = self.model / "trace.json"
        path.write_text(json.dumps([[0, [1, 2]], [1, [3]]]), encoding="utf-8")
        self.assertEqual(offload.read_trace(path), [(0, [1, 2]), (1, [3])])
        path.write_text("[0, [1, 2]]\n[1, [3]]\n", encoding="utf-8")
        self.assertEqual(offload.read_trace(path), [(0, [1, 2]), (1, [3])])


if __name__ == "__main__":
    unittest.main()
