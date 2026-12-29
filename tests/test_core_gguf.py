"""Core's strict GGUF reader and the check of a GGUF against the base model's config.json and tokenizer beside it."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "tests"): sys.path.insert(0, str(ROOT / _folder))
sys.path.insert(0, str(ROOT / "models" / "core" / "python"))
import crit_models  # noqa: E402,F401 - its GGUF checks (attention by layer kind, experts, rotary base) join Core's
from crit_core.model import (GgufError, check_gguf_folder, find_gguf, inspect_gguf, inspect_gguf_model,  # noqa: E402
                             load_model_config)
from gguf_writer import ARRAY, BOOL, FLOAT64, INT8, STRING, UINT8, gguf_bytes, tensor_bytes  # noqa: E402

TENSORS = [("token_embd.weight", "F16", (8, 32)), ("blk.0.attn_q.weight", "Q4_K", (4, 256)),
           ("blk.0.attn_norm.weight", "F32", (32,)), ("blk.0.ffn_up_exps.weight", "IQ3_S", (2, 3, 256))]
CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64,
          "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
          "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "vocab_size": 8}
TOKENS = ["a", "b", "c", "ab", "<|end|>", "[PAD5]", "[PAD6]", "[PAD7]"]


def model_metadata(**overrides):
    values = {"general.architecture": "qwen3", "qwen3.block_count": 2, "qwen3.embedding_length": 32,
              "qwen3.feed_forward_length": 64, "qwen3.attention.head_count": 4, "qwen3.attention.head_count_kv": 2,
              "qwen3.attention.key_length": 8, "qwen3.context_length": 4096,
              "qwen3.attention.layer_norm_rms_epsilon": 1e-6, "qwen3.rope.freq_base": 1000000.0,
              "tokenizer.ggml.tokens": TOKENS, "tokenizer.ggml.merges": ["a b"]}
    values.update(overrides)
    return [(key, value) for key, value in values.items() if value is not None]


class GgufFiles(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, data, name="model.gguf"):
        path = self.root / name
        path.write_bytes(data)
        return path

    def rejects(self, data, message, name="model.gguf"):
        with self.assertRaisesRegex(GgufError, message):
            inspect_gguf(self.write(data, name))


class ReaderTests(GgufFiles):
    def test_metadata_tensors_and_offsets(self):
        data = bytes(range(256)) * 9
        metadata = [("general.architecture", "qwen3"), ("x.u8", 7, UINT8), ("x.i8", -3, INT8),
                    ("x.f64", 0.25, FLOAT64), ("x.flag", True, BOOL), ("x.text", "héllo"),
                    ("x.ints", [1, 2, 3]), ("x.words", ["a", "bc"]), ("x.nested", [[1, 2], [3]], ARRAY, ARRAY)]
        tensors = [("blk.0.attn_q.weight", "Q4_K", (4, 256), data[:tensor_bytes("Q4_K", (4, 256))]),
                   ("n", "F32", (7,))]
        path = self.write(gguf_bytes(metadata, tensors))
        file = inspect_gguf(path)
        self.assertEqual(file.version, 3)
        self.assertEqual(file.architecture, "qwen3")
        self.assertEqual(dict(file.metadata), {"general.architecture": "qwen3", "x.u8": 7, "x.i8": -3, "x.f64": 0.25,
                                               "x.flag": True, "x.text": "héllo", "x.ints": (1, 2, 3),
                                               "x.words": ("a", "bc"), "x.nested": ((1, 2), (3,))})
        self.assertEqual(file.value_types["x.nested"], "ARRAY[ARRAY[UINT32]]")
        self.assertEqual(file.value_types["x.u8"], "UINT8")
        q, n = file.tensors
        self.assertEqual((q.dtype, q.shape, q.ne, q.nbytes, q.elements), ("Q4_K", (4, 256), (256, 4), 576, 1024))
        self.assertEqual(path.read_bytes()[q.data_begin:q.data_end], data[:576])
        self.assertEqual((n.dtype, n.shape, n.nbytes, n.data_begin - q.data_end), ("F32", (7,), 28, 0))
        self.assertEqual(q.data_begin % 32, 0)
        self.assertEqual(file.header_sha256, __import__("hashlib").sha256(path.read_bytes()[:file.data_offset]).hexdigest())

    def test_custom_alignment_and_version_2(self):
        tensors = [("a", "F32", (3,)), ("b", "Q8_0", (1, 32))]
        file = inspect_gguf(self.write(gguf_bytes([("general.alignment", 64)], tensors, version=2, alignment=64)))
        self.assertEqual((file.version, file.alignment), (2, 64))
        self.assertEqual([t.data_begin % 64 for t in file.tensors], [0, 0])

    def test_rejections(self):
        good = [("a", "F32", (4,)), ("b", "F32", (4,))]
        self.rejects(gguf_bytes(magic=b"GGML"), "not a GGUF file")
        self.rejects(gguf_bytes(version=1), "version 1 is not supported")
        self.rejects(b"GGUF" + struct.pack(">IQQ", 3, 0, 0), "big-endian GGUF is not supported")
        self.rejects(gguf_bytes([("k", 1), ("k", 2)]), "'k' appears twice")
        self.rejects(gguf_bytes([("k", 1, 13)]), "unknown value type 13")
        self.rejects(gguf_bytes([("k", b"\xff\xfe", STRING)]), "not valid UTF-8")
        self.rejects(gguf_bytes([("k", [[[1]]], ARRAY, ARRAY)]), "nests arrays deeper than 2")
        self.rejects(gguf_bytes([("general.alignment", 48)]), "power of two")
        self.rejects(gguf_bytes([("general.alignment", -32, 5)]), "UINT32 power of two")
        self.rejects(gguf_bytes((), [("a", "F32", (4,)), ("a", "F32", (4,))]), "'a' appears twice")
        self.rejects(gguf_bytes((), [("a", "Q4_K", (2, 128))]), "not a multiple of Q4_K's 256-element block")
        self.rejects(gguf_bytes((), good, offsets=[0, 16]), "not a multiple of the 32-byte alignment")
        self.rejects(gguf_bytes((), good, offsets=[0, 64]), "hole at data offset 32")
        self.rejects(gguf_bytes((), [("a", "F32", (16,)), ("b", "F32", (4,))], offsets=[0, 32]), "overlap")
        self.rejects(gguf_bytes((), good, trailing=bytes(32)), "32 trailing bytes")
        self.rejects(gguf_bytes((), good)[:-40], "past the")
        self.rejects(gguf_bytes([("k", "x" * 64)])[:40], "past the end of the file")
        self.rejects(gguf_bytes(), "expected a .gguf file", name="model.bin")
        data = bytearray(gguf_bytes((), [("a", "F32", (4,))]))
        data[data.index(b"a") + 1:data.index(b"a") + 5] = struct.pack("<I", 5)
        self.rejects(bytes(data), "rank 5")
        data = bytearray(gguf_bytes((), [("a", "F32", (4,))]))
        data[data.index(b"a") + 13:data.index(b"a") + 17] = struct.pack("<I", 31)
        self.rejects(bytes(data), "unknown ggml type 31")

    def test_split_sets_join_in_order(self):
        for no, tensors in enumerate([[("a", "F32", (4,))], [("b", "F32", (8,))], [("c", "Q8_0", (2, 32))]]):
            metadata = [("split.no", no, 2), ("split.count", 3, 2), ("split.tensors.count", 3, 4)]
            if no == 0:
                metadata.insert(0, ("general.architecture", "llama"))
            self.write(gguf_bytes(metadata, tensors), f"m-{no + 1:05d}-of-00003.gguf")
        self.write(gguf_bytes([("general.architecture", "clip")]), "mmproj-m-f16.gguf")
        self.assertEqual(find_gguf(self.root).name, "m-00001-of-00003.gguf")
        model = inspect_gguf_model(self.root)
        self.assertEqual(list(model.tensors), ["a", "b", "c"])
        self.assertEqual([file.path.name for file in model.files],
                         ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"])
        self.assertEqual((model.architecture, model.tensor_bytes), ("llama", 16 + 32 + 68))
        (self.root / "m-00002-of-00003.gguf").unlink()
        with self.assertRaisesRegex(GgufError, "split part m-00002-of-00003.gguf is missing"):
            inspect_gguf_model(self.root)

    def test_split_parts_must_say_their_place(self):
        self.write(gguf_bytes([("split.no", 0, 2), ("split.count", 2, 2)]), "m-00001-of-00002.gguf")
        self.write(gguf_bytes([("split.no", 0, 2), ("split.count", 2, 2)]), "m-00002-of-00002.gguf")
        with self.assertRaisesRegex(GgufError, "do not say part 2 of 2"):
            inspect_gguf_model(self.root / "m-00001-of-00002.gguf")
        with self.assertRaisesRegex(GgufError, "not the first part"):
            inspect_gguf_model(self.root / "m-00002-of-00002.gguf")

    def test_one_model_per_folder(self):
        self.assertIsNone(find_gguf(self.root))
        self.write(gguf_bytes(), "a.gguf")
        self.write(gguf_bytes(), "b.gguf")
        with self.assertRaisesRegex(GgufError, "2 .gguf files of 2 models"):
            find_gguf(self.root)


    def test_a_model_names_the_file_that_holds_its_lookup_table(self):
        named = [("general.architecture", "qwen3"), ("qwen3.ple.file", "table.gguf")]
        self.write(gguf_bytes(named, [("a", "F32", (4,))]), "m.gguf")
        with self.assertRaisesRegex(GgufError, "table.gguf, which holds more of the model's tensors, is missing"):
            inspect_gguf_model(self.root)
        self.write(gguf_bytes([("general.architecture", "qwen3")], [("t", "BF16", (3, 8))]), "table.gguf")
        self.assertEqual(find_gguf(self.root).name, "m.gguf")
        model = inspect_gguf_model(self.root)
        self.assertEqual({name: info.shard.name for name, info in model.tensors.items()},
                         {"a": "m.gguf", "t": "table.gguf"})
        self.write(gguf_bytes([("general.architecture", "llama")], [("t", "BF16", (3, 8))]), "table.gguf")
        with self.assertRaisesRegex(GgufError, "general.architecture is 'llama'"):
            inspect_gguf_model(self.root)
        self.write(gguf_bytes(), "other.gguf")   # a file no model names is another model
        with self.assertRaisesRegex(GgufError, "keep one model per folder"):
            find_gguf(self.root)
        (self.root / "other.gguf").unlink()
        self.write(gguf_bytes([named[0], ("qwen3.ple.file", "../table.gguf")], [("a", "F32", (4,))]), "m.gguf")
        with self.assertRaisesRegex(GgufError, "not the name of another .gguf file beside it"):
            find_gguf(self.root)


class FolderCheckTests(GgufFiles):
    def folder(self, metadata=None, config=None, vocab=None, merges=("a b",), template=None):
        self.write(gguf_bytes(metadata or model_metadata(), TENSORS))
        (self.root / "config.json").write_text(json.dumps(config or CONFIG))
        vocab = vocab or {token: i for i, token in enumerate(TOKENS[:4])}
        tokenizer = {"model": {"type": "BPE", "vocab": vocab, "merges": list(merges)},
                     "added_tokens": [{"id": 4, "content": "<|end|>", "special": True}]}
        (self.root / "tokenizer.json").write_text(json.dumps(tokenizer))
        if template is not None:
            (self.root / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
        return check_gguf_folder(inspect_gguf_model(self.root), load_model_config(self.root), self.root)

    def test_matching_folder(self):
        check = self.folder()
        self.assertEqual((check.errors, check.notes), ((), ()))

    def test_shape_and_arithmetic_disagreements_are_errors(self):
        check = self.folder(model_metadata(**{"qwen3.block_count": 3, "qwen3.attention.head_count_kv": 4,
                                              "qwen3.rope.freq_base": 10000.0}))
        self.assertEqual(check.errors, ("layers: GGUF 3, config.json 2", "key/value heads: GGUF 4, config.json 2",
                                        "RoPE base: GGUF 10000.0, config.json 1000000.0"))
        with self.assertRaisesRegex(GgufError, "the GGUF and the folder's files disagree: layers"):
            check.raise_errors(self.root)

    def test_draft_blocks_and_per_layer_arrays(self):
        # block_count counts the MTP blocks; zero KV heads mark recurrent layers.
        check = self.folder(model_metadata(**{"qwen3.block_count": 3, "qwen3.nextn_predict_layers": 1,
                                              "qwen3.attention.head_count_kv": [0, 2]}))
        self.assertEqual(check.errors, ())

    def test_attention_geometry_per_layer_kind(self):
        # Sliding layers have 2 KV heads of 8, the full layer 1 of 16 (its own keys), per-layer in the GGUF.
        config = {**CONFIG, "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 64,
                  "num_global_key_value_heads": 1, "global_head_dim": 16}
        metadata = {"qwen3.attention.head_count_kv": [2, 1], "qwen3.attention.key_length": 16,
                    "qwen3.attention.key_length_swa": 8}
        self.assertEqual(self.folder(model_metadata(**metadata), config).errors, ())
        self.assertEqual(self.folder(model_metadata(**{**metadata, "qwen3.attention.head_count_kv": [2, 2]}),
                                     config).errors,
                         ("key/value heads: GGUF 2 at layer 1 (full_attention), config.json 1",))
        self.assertEqual(self.folder(model_metadata(**{**metadata, "qwen3.attention.key_length_swa": 16}),
                                     config).errors, ("sliding head size: GGUF 16, config.json 8",))
        self.assertEqual(self.folder(model_metadata(**{**metadata, "qwen3.attention.key_length": 8}), config).errors,
                         ("head size: GGUF 8, config.json 16",))

    def test_latent_attention_whose_sliding_layers_have_heads_of_their_own(self):
        config = {**CONFIG, "num_key_value_heads": 4, "head_dim": 2, "layer_types": ["sparse", "sliding_attention"],
                  "sliding_window": 64, "swa_num_attention_heads": 8, "kv_lora_rank": 16, "qk_rope_head_dim": 2,
                  "qk_nope_head_dim": 6, "v_head_dim": 8}
        metadata = {"qwen3.attention.head_count": [4, 8], "qwen3.attention.head_count_kv": 1,
                    "qwen3.attention.key_length": 18, "qwen3.attention.value_length": 16,
                    "qwen3.attention.key_length_mla": 8, "qwen3.attention.value_length_mla": 8}
        self.assertEqual(self.folder(model_metadata(**metadata), config).errors, ())
        self.assertEqual(self.folder(model_metadata(**{**metadata, "qwen3.attention.head_count": [4, 4]}),
                                     config).errors,
                         ("attention heads: GGUF 4 at layer 1 (sliding_attention), config.json 8",))
        self.assertEqual(self.folder(model_metadata(**{**metadata, "qwen3.attention.key_length": 17}), config).errors,
                         ("cached key width: GGUF 17, config.json 18",))

    def test_tokenizer_disagreements(self):
        self.assertEqual(self.folder(vocab={"a": 0, "b": 1, "x": 2, "ab": 3}).errors,
                         ("token 2: GGUF 'c', tokenizer.json 'x'",))
        self.assertEqual(self.folder(merges=("a c",)).errors,
                         ("BPE merges differ from merge 0 (GGUF 1, tokenizer.json 1)",))
        self.assertEqual(self.folder(vocab={"a": 0, "b": 1, "c": 2, "ab": 3, "z": 9}).errors,
                         ("tokenizer.json has 1 tokens past the GGUF's 8, from id 9",))

    def test_notes(self):
        check = self.folder(model_metadata(**{"qwen3.context_length": 8192, "tokenizer.chat_template": "{{ x }}"}),
                            template="{{ y }}")
        self.assertEqual(check.errors, ())
        self.assertEqual(check.notes, ("the GGUF declares 8192 positions, config.json 4096; Eval uses config.json's",
                                       "the folder's chat template differs from the GGUF's tokenizer.chat_template; "
                                       "the folder's is used"))


class TensorBytesTests(GgufFiles):
    def test_a_matrix_and_an_expert_stack_read_as_their_stored_rows(self):
        import numpy as np
        from crit_core.model.gguf_blocks import GgufTensors, stored_values
        q4k = bytes(range(256)) * 2 + bytes(64)          # 4 rows of one 144-byte Q4_K block
        iq3 = bytes((7 * i) % 256 for i in range(660))   # 2 experts x 3 rows of one 110-byte IQ3_S block
        tensors = [("blk.0.attn_q.weight", "Q4_K", (4, 256), q4k),
                   ("blk.0.ffn_up_exps.weight", "IQ3_S", (2, 3, 256), iq3)]
        path = self.write(gguf_bytes(model_metadata(), tensors))
        with GgufTensors(inspect_gguf_model(path)) as reader:
            rows = reader.rows("blk.0.attn_q.weight")
            self.assertEqual(rows.shape, (4, 144))
            self.assertEqual(rows.tobytes(), q4k)
            self.assertFalse(rows.flags.writeable)
            stack = reader.rows("blk.0.ffn_up_exps.weight")
            self.assertEqual((stack.shape, stack.tobytes()), ((2, 3, 110), iq3))
            self.assertEqual(stored_values(np.array(rows), 12, 256).shape, (4, 256))
            with self.assertRaisesRegex(KeyError, "no tensor 'missing'"):
                reader.rows("missing")

    def test_q1_0_and_q2_0_values_as_their_reference_decoder_gives_them(self):
        # Q2_0: d (FP16), 16 bytes of 2-bit codes a 64-value block, value j ((byte j / 4 >> 2 (j % 4)) & 3) - 1 times
        # d; Q1_0: d and 16 bytes of sign bits a 128-value block, value j +d where bit j % 8 of byte j / 8 is set.
        import numpy as np
        from crit_core.model.gguf_blocks import TYPES, row_bytes, stored_values
        g = np.random.default_rng(7)
        for name, block in (("Q2_0", 64), ("Q1_0", 128)):
            k, n = 3 * block, 4
            raw = g.integers(0, 256, (n, row_bytes(TYPES[name], k)), dtype=np.uint8)
            scales = g.normal(size=(n, 3)).astype(np.float16)
            raw.reshape(n, 3, 18)[..., :2] = scales.view(np.uint8).reshape(n, 3, 2)
            want = np.zeros((n, k), np.float32)
            for r in range(n):
                for b in range(3):
                    d, qs = np.float32(scales[r, b]), raw[r, 18 * b + 2:18 * b + 18]
                    for j in range(block):
                        want[r, block * b + j] = (np.float32(int(qs[j // 4] >> 2 * (j % 4) & 3) - 1) * d
                                                  if name == "Q2_0" else d if qs[j // 8] >> (j % 8) & 1 else -d)
            got = stored_values(raw, TYPES[name], k)
            self.assertTrue(np.array_equal(got.view(np.uint32), want.view(np.uint32)), name)


if __name__ == "__main__":
    unittest.main()
