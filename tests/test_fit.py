import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "../crit-eval", "kernels", "cli", "tests"): sys.path.insert(0, str(ROOT / _folder))

try:
    import torch
    import transformers
except ImportError:
    torch = transformers = None

from crit import fit

# A probe result of a 24 GB device, as crit eval probe writes one
DEVICE = {"backend": "cuda", "device": "Test GPU", "compute_capability": "8.9", "bandwidth_gbs": 1000.0,
          "tflops": {"bf16": 100.0, "fp8": 200.0}, "memory_total_bytes": 24 << 30, "memory_free_bytes": 23 << 30,
          "host_memory_total_bytes": 64 << 30, "host_memory_available_bytes": 60 << 30, "unsupported_formats": ["nvfp4"]}


def safetensors_bytes(header):
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw


class HeadersOnlyTests(unittest.TestCase):
    def test_a_repository_is_its_config_and_each_shards_header_read_by_ranges(self):
        header = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [8, 4], "data_offsets": [0, 64]}}
        files = {"config.json": b'{"model_type": "llama"}', "model.safetensors": safetensors_bytes(header) + b"\0" * 64}
        asked = []

        def fetch(url, headers=None):
            name = url.rsplit("/", 1)[1]
            asked.append((name, (headers or {}).get("Range")))
            if name not in files:
                import urllib.error
                raise urllib.error.HTTPError(url, 404, "missing", {}, None)
            data = files[name]
            if headers and "Range" in headers:
                start, end = (int(x) for x in headers["Range"].split("=")[1].split("-"))
                return data[start:end + 1]
            return data

        with tempfile.TemporaryDirectory() as directory:
            folder = fit.headers_only("owner/model@abc", Path(directory), fetch)
            self.assertEqual((folder / "model.safetensors").read_bytes(), safetensors_bytes(header) + b"\0" * 64,
                             "the header, then a hole as long as the tensors")
            self.assertIn(("model.safetensors", "bytes=0-7"), asked)
            self.assertNotIn(("model.safetensors", None), asked, "no shard is read whole")
            asked.clear()
            self.assertEqual(fit.headers_only("owner/model@abc", Path(directory), fetch), folder)
            self.assertEqual(asked, [], "a fetched repository is read from the cache")

    def test_a_folder_named_as_crit_pull_lays_it_out_names_its_repository(self):
        self.assertEqual(fit.repository_of(Path("/m/owner--Model-1.5-NVFP4@abc123")), "owner/Model-1.5-NVFP4")
        self.assertIsNone(fit.repository_of(Path("/m/model")))

    def test_a_name_that_is_neither_a_folder_nor_a_repository_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no checkpoint folder"):
            fit.headers_only("not a model", Path("."), None)


@unittest.skipIf(torch is None, "torch and transformers")
class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # (Windows: a safetensors file crit fit mapped may still be open when the class ends)
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        config = transformers.LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
        cls.model = Path(cls.temp.name) / "model"
        transformers.LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(cls.model, safe_serialization=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_the_ceiling_is_the_placement_context_and_floors_labelled_as_bounds(self):
        report = fit.fit(self.model, DEVICE, {}, context=2048, prompts=(512, 1024, 8192))
        self.assertEqual(report["kind"], "ceiling")
        self.assertEqual(report["context"]["fits"], 2048)
        self.assertEqual(report["placement"]["scenario"], "fits_device")
        self.assertIn("device", report["decode"])
        self.assertEqual([row["prompt_tokens"] for row in report["prompt"]], [512, 1024],
                         "no prompt longer than the context that fits")
        self.assertTrue(all("floor_ms" in row["prefill"] and "floor_ms" in row["ttft"] for row in report["prompt"]))
        text = "\n".join(fit.render(report, [{"engine": "o/e", "summary": "s", "results": [
            {"gpu": "Test GPU", "quality_mode": "preserve", "stats": {"decode_tok_s": 5, "context_tokens": 2048}}]}]))
        self.assertIn("not forecasts", text)
        self.assertIn("crit-hub o/e", text)

    def test_the_cli_reads_the_device_named_and_says_what_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "device.json"
            probe.write_text(json.dumps(DEVICE), encoding="utf-8")
            self.assertEqual(fit.main([str(self.model), "--device", str(probe), "--context", "1024", "--json",
                                       "--project", directory]), 0)
            self.assertEqual(fit.main([str(self.model), "--project", directory]), 1)


if __name__ == "__main__":
    unittest.main()
