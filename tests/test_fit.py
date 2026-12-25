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
from crit_core.model import open_model
from support import layouts

# A probe result of a 24 GB device, as crit eval probe writes one
DEVICE = {"backend": "cuda", "device": "Test GPU", "compute_capability": "8.9", "bandwidth_gbs": 1000.0,
          "tflops": {"bf16": 100.0, "fp8": 200.0}, "memory_total_bytes": 24 << 30, "memory_free_bytes": 23 << 30,
          "host_memory_total_bytes": 64 << 30, "host_memory_available_bytes": 60 << 30, "unsupported_formats": ["nvfp4"]}


def safetensors_bytes(header):
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw


def hosted(files, asked=()):
    """headers_only's fetch of a repository whose files `files(name)` gives (None: no such file); each read is appended
    to `asked`, (name, its Range header)."""
    def fetch(url, headers=None):
        name = url.split("/resolve/", 1)[1].split("/", 1)[1]
        if asked != ():
            asked.append((name, (headers or {}).get("Range")))
        data = files(name)
        if data is None:
            import urllib.error
            raise urllib.error.HTTPError(url, 404, "missing", {}, None)
        if headers and "Range" in headers:
            start, end = (int(x) for x in headers["Range"].split("=")[1].split("-"))
            return data[start:end + 1]
        return data
    return fetch


class HeadersOnlyTests(unittest.TestCase):
    def test_a_repository_is_its_config_and_each_shards_header_read_by_ranges(self):
        header = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [8, 4], "data_offsets": [0, 64]}}
        files = {"config.json": b'{"model_type": "llama"}', "model.safetensors": safetensors_bytes(header) + b"\0" * 64}
        asked = [("", None)]
        fetch = hosted(files.get, asked)
        with tempfile.TemporaryDirectory() as directory:
            folder = fit.headers_only("owner/model@abc", Path(directory), fetch)
            self.assertEqual((folder / "model.safetensors").read_bytes(), safetensors_bytes(header) + b"\0" * 64,
                             "the header, then a hole as long as the tensors")
            self.assertIn(("model.safetensors", "bytes=0-7"), asked)
            self.assertNotIn(("model.safetensors", None), asked, "no shard is read whole")
            asked.clear()
            self.assertEqual(fit.headers_only("owner/model@abc", Path(directory), fetch), folder)
            self.assertEqual(asked, [], "a fetched repository is read from the cache")

    def test_a_repository_whose_shards_and_quantization_config_lie_apart_is_described_as_its_folder_is(self):
        with tempfile.TemporaryDirectory() as directory:
            model = layouts.write(Path(directory, "model"), "shards in a subfolder", "hf_quant_config.json")

            def read(name):
                return (model / name).read_bytes() if (model / name).is_file() else None
            fetched = open_model(fit.headers_only("owner/model", Path(directory, "cache"), hosted(read)))
            whole = open_model(model)
            self.assertEqual({name: (t.dtype, t.shape) for name, t in fetched.tensors.items()},
                             {name: (t.dtype, t.shape) for name, t in whole.tensors.items()})
            self.assertEqual(fetched.quantization, whole.quantization)
            self.assertEqual({base: m.format for base, m in fetched.matrices.items()},
                             {base: m.format for base, m in whole.matrices.items()})

    def test_a_folder_named_as_crit_pull_lays_it_out_names_its_repository(self):
        self.assertEqual(fit.repository_of(Path("/m/owner--Model-1.5-NVFP4@abc123")), "owner/Model-1.5-NVFP4")
        self.assertIsNone(fit.repository_of(Path("/m/model")))

    def test_a_name_that_is_neither_a_checkpoint_nor_a_repository_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no checkpoint and no Hugging Face repository"):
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

    def test_a_model_that_writes_canvases_is_priced_a_canvas_a_pass(self):
        import shutil
        plain = fit.fit(self.model, DEVICE, {}, context=2048)["decode"]["device"]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            model = Path(directory) / "model"
            shutil.copytree(self.model, model)
            config = json.loads((model / "config.json").read_text(encoding="utf-8"))
            (model / "config.json").write_text(json.dumps({**config, "canvas_length": 256}), encoding="utf-8")
            (model / "generation_config.json").write_text(json.dumps({"max_denoising_steps": 8}), encoding="utf-8")
            report = fit.fit(model, DEVICE, {}, context=2048)
        self.assertEqual(report["canvas"], {"tokens": 256, "passes": 8})
        row = report["decode"]["device"]
        self.assertGreaterEqual(row["floor_ms"], plain["floor_ms"])
        self.assertGreater(row["tok_s"], 0)
        self.assertIn("a pass over a canvas of 256 tokens", "\n".join(fit.render(report)))

    def test_the_cli_reads_the_device_named_and_says_what_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "device.json"
            probe.write_text(json.dumps(DEVICE), encoding="utf-8")
            self.assertEqual(fit.main([str(self.model), "--device", str(probe), "--context", "1024", "--json",
                                       "--project", directory]), 0)
            self.assertEqual(fit.main([str(self.model), "--project", directory]), 1)

    def test_a_lone_gguf_has_its_ceiling_as_a_folder_has(self):
        import contextlib
        import io
        from gguf_writer import gguf_bytes
        from test_core_source import TENSORS, metadata
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            probe, gguf = Path(directory) / "device.json", Path(directory) / "model-Q8_0.gguf"
            probe.write_text(json.dumps(DEVICE), encoding="utf-8")
            gguf.write_bytes(gguf_bytes(metadata("llama"), TENSORS))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                self.assertEqual(fit.main([str(gguf), "--device", str(probe), "--context", "64", "--json",
                                           "--project", directory]), 0)
            report = json.loads(printed.getvalue())
            self.assertEqual((report["context"]["fits"], report["placement"]["scenario"]), (64, "fits_device"))


if __name__ == "__main__":
    unittest.main()
