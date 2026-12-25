"""Every part of crit that reads a checkpoint reads the same model from every layout one comes in (support/layouts.py):
shards in a subfolder, a draft layer in a file of its own, files without an index, a quantization config nested or in
ModelOpt's own file, a scale that is not stored. What Core's description says (crit_core.model.open_model) is what the
others have to say."""
import importlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "models/core/python", "cli", "tests"): sys.path.insert(0, str(ROOT / _folder))
from crit import models  # noqa: E402
from crit.preflight import candidate, cut, records  # noqa: E402
from crit_core.model import ModelSourceError, open_model  # noqa: E402
from gguf_writer import gguf_bytes  # noqa: E402
from support import layouts  # noqa: E402


class LayoutCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def in_every_layout(self, check):
        """check(folder) for the model in each layout, a subtest each."""
        for k, name in enumerate(layouts.LAYOUTS):
            with self.subTest(layout=name):
                check(layouts.write(self.root / f"layout{k}", name))


class DescriptionTests(LayoutCase):
    def test_every_layout_holds_the_same_tensors_and_matrices(self):
        def check(folder):
            source = open_model(folder)
            self.assertEqual({name: (t.dtype, t.shape) for name, t in source.tensors.items()}, layouts.TENSORS)
            self.assertEqual({base: (m.shape, m.format) for base, m in source.matrices.items()},
                             {base: (shape, format) for base, (_, shape, format) in layouts.MATRICES.items()})
        self.in_every_layout(check)

    def test_a_scale_that_is_not_stored_is_stated_absent(self):
        found = open_model(layouts.write(self.root)).matrices
        q, k, v, shard = (found[f"model.layers.{name}"] for name in (
            "0.self_attn.q_proj", "0.self_attn.k_proj", "0.self_attn.v_proj", "1.memory.shard_0"))
        self.assertEqual((q.input_scale, k.input_scale), ("model.layers.0.self_attn.q_proj.input_scale", None))
        self.assertEqual((k.scale_encoding, v.scale_encoding), (None, "csf"))
        self.assertEqual((shard.scheme, shard.scales, shard.global_scale, shard.format), ("nvfp4", None, None, None))

    def test_the_quantization_config_is_found_wherever_the_model_keeps_it(self):
        for k, name in enumerate(layouts.CONFIGS):
            with self.subTest(config=name):
                source = open_model(layouts.write(self.root / str(k), config=name))
                self.assertEqual(source.quantization, layouts.QUANTIZATION)
        self.assertEqual(open_model(layouts.describe(self.root / "none", {"config.json": layouts.CONFIG})).quantization,
                         {})

    def test_codes_an_engine_does_not_run_as_stored_keep_their_scheme_shape_bits_and_group(self):
        for scheme, (_, _, shape, bits, group) in layouts.INTEGERS.items():
            with self.subTest(scheme=scheme):
                (matrix,) = open_model(layouts.write_integers(self.root / scheme, scheme)).matrices.values()
                self.assertEqual((matrix.scheme, matrix.shape, matrix.bits, matrix.group, matrix.format),
                                 (scheme, shape, bits, group, None))

    def test_a_tensor_in_two_files_is_refused_naming_both(self):
        folder = layouts.write(self.root, "a draft layer beside one file")
        layouts.shard(folder / "model-mtp.safetensors", {"lm_head.weight": ("F32", (96, 64))})
        source = open_model(folder)
        self.assertEqual(source.json("config.json")["model_type"], "layouts")   # its description still reads
        with self.assertRaisesRegex(ModelSourceError, "lm_head.weight.* is in model.safetensors and in model-mtp"):
            source.tensors

    def test_a_description_file_is_an_object_or_absent(self):
        folder = layouts.describe(self.root, {"config.json": layouts.CONFIG, "generation_config.json": [1]})
        source = open_model(folder)
        self.assertIsNone(source.json("tokenizer_config.json"))
        with self.assertRaisesRegex(ModelSourceError, "generation_config.json must hold a JSON object"):
            source.json("generation_config.json")
        (folder / "generation_config.json").write_text('{"top_p": NaN}')   # as transformers writes one
        self.assertNotEqual(source.json("generation_config.json")["top_p"], 0)


class IdentityTests(LayoutCase):
    def test_a_copy_keeps_its_identity_and_any_file_written_anew_changes_it(self):
        def check(folder):
            identity = open_model(folder).identity
            names = [file.path.relative_to(folder) for file in open_model(folder).weight_files(drafts=True)]
            for name in (None, "config.json", *names):
                copy = Path(shutil.copytree(folder, self.root / f"{folder.name} {name}".replace("/", " ")))
                if name is None:
                    self.assertEqual(open_model(copy).identity, identity)
                    continue
                file, written = copy / name, os.stat(copy / name).st_mtime_ns
                data = bytearray(file.read_bytes())
                data[-2] ^= 1   # one weight's value, or one letter of the config: every name, shape and size stays
                file.write_bytes(data)
                os.utime(file, ns=(written, written + 10 ** 9))
                self.assertNotEqual(open_model(copy).identity, identity, name)
        self.in_every_layout(check)


class CommandTests(LayoutCase):
    PLUGIN = {"id": "layouts-model", "layout": {"draft": {"prefix": "mtp."}}}

    def read(self, folder):
        """What the preflight and crit models inspect say of the model in `folder`."""
        return candidate.facts(folder, self.PLUGIN), models.inspect(folder), records.cuttable(folder)

    def test_the_commands_read_the_same_model_from_every_layout(self):
        first = self.read(layouts.write(self.root / "first"))
        facts, needs, cuttable = first
        self.assertEqual((facts["draft_layer"], facts["stored"], facts["vocab_size"], cuttable),
                         (True, ["stored:modelopt"], 96, True))
        self.assertIn("model.layers.N.mlp.router.weight", needs["unread"]["tensors"])
        self.in_every_layout(lambda folder: self.assertEqual(self.read(folder), first))

    def test_the_stored_facts_come_from_the_quantization_config_wherever_the_model_keeps_it(self):
        for k, name in enumerate(layouts.CONFIGS):
            with self.subTest(config=name):
                folder = layouts.write(self.root / str(k), config=name)
                self.assertEqual(candidate.facts(folder, self.PLUGIN)["stored"], ["stored:modelopt"])

    def test_a_cut_of_every_layout_holds_each_kept_tensor_once_as_it_is_stored(self):
        def stored(folder):
            found = {}
            for name, tensor in open_model(folder).tensors.items():
                with open(tensor.shard, "rb") as file:
                    file.seek(tensor.data_begin)
                    found[name] = tensor.dtype, tensor.shape, file.read(tensor.nbytes)
            return found

        def check(folder):
            want = {name.replace("model.layers.1.", "model.layers.0."): tensor
                    for name, tensor in stored(folder).items() if not name.startswith("model.layers.0.")}
            whole, second = Path(f"{folder} whole"), Path(f"{folder} second")
            cut.cut(folder, second, [1])
            self.assertEqual(stored(second), want)
            self.assertEqual(cut.cut(folder, whole, [0, 1])["written"], [])   # every file kept whole: the same files
            self.assertEqual(stored(whole), stored(folder))
            for made in (whole, second):   # the files keep their places, and a publisher's second copy stays behind
                self.assertLessEqual({file.relative_to(made) for file in made.rglob("*.safetensors")},
                                     {file.path.relative_to(folder) for file in open_model(folder).weight_files(True)})
        self.in_every_layout(check)


def plugin_module(folder, name=""):
    """The module of the plugin in `folder` as Core's loader imports it, or `name` in its package."""
    from crit_plugins.assemble import plugin_package
    from crit_plugins.manifest import load_manifest
    package = plugin_package(load_manifest(ROOT / folder)).__name__
    return importlib.import_module(package + (f".{name}" if name else ".plugin"))


def whole(path):
    """The checkpoint's config and description files as a composed model hands them to its blocks."""
    source = open_model(path)
    return SimpleNamespace(config=source.json("config.json"), json=source.json)


@unittest.skipIf(torch is None, "torch")
class EngineTests(LayoutCase):
    """What an engine takes of a checkpoint: the models core's reads and the projections' prices."""

    def template(self, name):
        return plugin_module("models/core/model-template", f"template.{name}")

    def test_the_models_core_reads_the_same_matrices_from_every_layout(self):
        checkpoint = self.template("checkpoint")

        def check(folder):
            source = open_model(folder)
            ck, matrices = checkpoint.open_checkpoint(folder, source.json("config.json"), {})
            read = matrices(ck, None, source.quantization, "cpu")
            self.assertEqual({name: (t.dtype, t.shape) for name, t in ck.headers.items()}, layouts.TENSORS)
            for base, (_, shape, format) in layouts.MATRICES.items():
                if format is None:   # a table's shard: its scale is stored once for all of them
                    self.assertRaisesRegex(ValueError, "without .*weight_scale_2", read.format, base)
                    continue
                self.assertEqual((read.format(base), read.rows(base), read.stored(base)[0]), (format, shape[0], format))
            ck.close()
        self.in_every_layout(check)

    def test_the_projections_price_and_check_the_same_matrices_in_every_layout(self):
        from crit_plugins import kernels
        projections = plugin_module("inference/techniques/projections/quantized-projections")
        for use in (kernels.use_quality_mode, kernels.use_exactness, kernels.use_activations):
            self.addCleanup(use, None)
        options = {"head": "auto", "trunk": "auto", "trunk_keep": "router"}
        dense = 96 * 64, 64 * 64   # the head, stored in 32 bits, and the draft layer's projection

        def check(folder):
            context = SimpleNamespace(model=folder)
            for mode, held in (("preserve", 2 * sum(dense)), ("speed", sum(dense) + 4 * (96 + 64))):   # FP8 in speed
                kernels.use_quality_mode(mode)
                self.assertEqual(projections.resolve(context, options, None),
                                 {"stored_matrix_bytes": 4 * dense[0] + 2 * dense[1], "held_matrix_bytes": held})
            with self.assertRaises(ValueError) as refused:
                projections.resolve(context, {**options, "prompt_gemm": "tile", "decode_activations": "bf16"}, None)
            for format in ("fp8", "mxfp8", "nvfp4"):
                self.assertIn(f"asks the {format} matrices' prompt rows to multiply {format} activations",
                              str(refused.exception))
        kernels.use_activations("stored")
        self.in_every_layout(check)

    def test_a_ggufs_end_and_special_tokens_are_those_of_the_files_it_derives(self):
        tokens = ["a", "<|end|>", "b", "<|mask|>"]
        folder = layouts.describe(self.root / "folder", {
            "config.json": layouts.CONFIG, "generation_config.json": {"eos_token_id": 1}, "tokenizer.json": {
                "added_tokens": [{"id": i, "content": tokens[i], "special": True} for i in (1, 3)]}})
        gguf = self.root / "model-Q8_0.gguf"
        from test_core_source import TENSORS, metadata
        gguf.write_bytes(gguf_bytes(metadata("llama", **{
            "tokenizer.ggml.tokens": tokens + ["[PAD]"] * 4, "tokenizer.ggml.token_type": [1, 3, 1, 3, 5, 5, 5, 5],
            "tokenizer.ggml.merges": [], "tokenizer.ggml.padding_token_id": None}), TENSORS))
        for path in (folder, gguf):
            self.assertEqual(self.template("checkpoint").stop_tokens(whole(path)), [1])
            self.assertEqual(self.template("shortlist").special_ids(whole(path)), {1, 3})

    def test_the_configs_end_tokens_serve_where_no_generation_config_names_any(self):
        stops = self.template("checkpoint").stop_tokens
        for k, (files, expected) in enumerate((
                ({"config.json": {"eos_token_id": [7, 5]}}, [5, 7]),
                ({"config.json": {"eos_token_id": 7, "text_config": {"eos_token_id": 9}}}, [9]),
                ({"config.json": {"eos_token_id": 7}, "generation_config.json": {"eos_token_id": [2, 0]}}, [0, 2]),
                ({"config.json": {"eos_token_id": 7}, "generation_config.json": {"top_p": 0.9}}, [7]),
                ({"config.json": {}}, []))):
            with self.subTest(files=files):
                self.assertEqual(stops(whole(layouts.describe(self.root / str(k), files))), expected)


if __name__ == "__main__":
    unittest.main()
