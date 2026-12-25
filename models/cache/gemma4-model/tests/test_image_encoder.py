"""The image encoder gemma4-model's layout composes (image-rows) against transformers' own, piece by piece on a tiny
random Gemma 4 checkpoint: the patches its host half cuts against the reference's image processor, bit for bit,
and the rows its device half computes against the reference's image features. The whole engine over images:
test_images.py."""
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
import zlib

try:
    import torch
except ImportError:
    torch = None
try:
    import transformers
except ImportError:
    transformers = None
from crit_core.model import open_model

HERE = Path(__file__).resolve().parents[1]
PROCESSOR = {"do_convert_rgb": True, "do_normalize": False, "do_rescale": True, "do_resize": True,
             "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0], "max_soft_tokens": 70, "patch_size": 4,
             "pooling_kernel_size": 2, "resample": 3, "rescale_factor": 1 / 255}
SPEC = json.loads((HERE / "layout.json").read_text(encoding="utf-8"))["images"]


def technique():
    from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
    return mounted("image_rows")


def png(pixels):
    """An RGB image ([height][width][3] uint8) as a PNG's bytes."""
    height, width, _ = pixels.shape
    raw = b"".join(b"\x00" + bytes(row.reshape(-1).tolist()) for row in pixels)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@unittest.skipIf(torch is None or transformers is None, "torch and transformers, the reference")
class ProcessorTests(unittest.TestCase):
    def test_its_patches_are_the_reference_processors(self):
        # The pixels and places the encoder reads, against transformers' processor over the same image: the same
        # resize (torch's interpolation of the bytes), rescale and patches, bit for bit.
        try:
            processor = transformers.Gemma4ImageProcessor(max_soft_tokens=70, patch_size=4, pooling_kernel_size=2)
        except ImportError as error:   # the processor needs torchvision
            self.skipTest(f"transformers' image processor does not load here ({type(error).__name__})")
        import sys
        module = sys.modules[technique().prepared.__module__]
        for seed, (height, width) in enumerate(((50, 80), (33, 200), (64, 64), (300, 20), (16, 16), (90, 131))):
            with self.subTest(size=(height, width)):
                g = torch.Generator().manual_seed(20 + seed)
                image = torch.randint(0, 256, (height, width, 3), dtype=torch.uint8, generator=g)
                want = processor(images=[image.permute(2, 0, 1)], return_tensors="pt")
                found = module.prepared(png(image), "image/png", {**module.PROCESSOR, **PROCESSOR}, 2)
                count = found["pixels"].shape[0]
                self.assertEqual(found["rows"], int(want["num_soft_tokens_per_image"][0]))
                self.assertTrue(torch.equal(found["pixels"], want["pixel_values"][0][:count]))
                self.assertTrue(torch.equal(found["places"], want["image_position_ids"][0][:count]))
                self.assertTrue(bool((want["image_position_ids"][0][count:] == -1).all()))


@unittest.skipIf(torch is None or transformers is None, "torch and transformers, the reference")
class EncoderTests(unittest.TestCase):
    """The encoder's rows against transformers' over the same patches: with and without the stored bounds, bias and
    scale, grouped key heads and one a query head, read through this plugin's layout."""

    def checkpoint(self, **vision):
        if not hasattr(transformers, "Gemma4ForConditionalGeneration"):
            self.skipTest(f"transformers {transformers.__version__} lacks the architecture")
        text = transformers.Gemma4TextConfig(
            vocab_size=64, vocab_size_per_layer_input=64, hidden_size=48, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=24, global_head_dim=24, sliding_window=8,
            layer_types=["full_attention"], hidden_size_per_layer_input=0, pad_token_id=0, eos_token_id=1,
            bos_token_id=2)
        config = transformers.Gemma4Config(
            text_config=text, audio_config=None, image_token_id=60, boi_token_id=61, eoi_token_id=62,
            vision_config=transformers.Gemma4VisionConfig(**{
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": 8, "patch_size": 4, "pooling_kernel_size": 2,
                "position_embedding_size": 64, "standardize": True, "use_clipped_linears": True, **vision}))
        torch.manual_seed(0)
        model = transformers.Gemma4ForConditionalGeneration(config).eval()
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "vision_tower" in name and "norm" in name:
                    parameter.copy_(1 + 0.2 * torch.randn(parameter.shape, generator=g))
                elif name.endswith("position_embedding_table"):
                    parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.5)
                elif name.endswith("input_proj.weight"):
                    parameter.mul_(12.0)
            for name, buffer in model.named_buffers():
                if name.endswith(("input_min", "output_min")):
                    buffer.fill_(-0.4)
                elif name.endswith(("input_max", "output_max")):
                    buffer.fill_(0.5)
                elif name.endswith("std_bias"):
                    buffer.copy_(torch.randn(buffer.shape, generator=g) * 0.1)
                elif name.endswith("std_scale"):
                    buffer.copy_(1 + torch.rand(buffer.shape, generator=g))
        return model

    def block(self, model, folder):
        """The technique's block over the reference's tensors, as the composed model hands them: its checkpoint,
        its decoder's prefix and width, the whole checkpoint's config and description files, and this layout's
        `images`."""
        tensors = dict(model.state_dict())

        class Checkpoint:
            def __contains__(self, name):
                return name in tensors

            def get(self, name, device):
                return tensors[name]

            def names(self):
                return list(tensors)

            def shape(self, name):
                return tuple(tensors[name].shape)
        (Path(folder) / "preprocessor_config.json").write_text(json.dumps(PROCESSOR), encoding="utf-8")
        composed = SimpleNamespace(torch=torch, device=torch.device("cpu"), prefix="model.language_model.",
                                   ck=Checkpoint(), hidden=48,
                                   whole=SimpleNamespace(config=model.config.to_dict(), json=open_model(folder).json))
        cls = technique().INPUTS[SPEC["block"]]
        self.assertIsNone(cls.serves(composed, SPEC))
        return cls(composed, SPEC), cls.device_bytes(composed, SPEC)

    def reference(self, model, image):
        pixels = torch.zeros(1, 280, image["pixels"].shape[1])
        places = torch.full((1, 280, 2), -1, dtype=torch.int64)
        count = image["pixels"].shape[0]
        pixels[0, :count], places[0, :count] = image["pixels"], image["places"]
        with torch.no_grad():
            return model.model.get_image_features(pixels, places).pooler_output[0]

    def images(self):
        from crit_plugins import Image
        g = torch.Generator().manual_seed(9)
        for height, width in ((50, 80), (33, 200), (64, 64), (300, 20), (16, 16)):
            squares = torch.randint(0, 256, (-(-height // 8), -(-width // 8), 3), dtype=torch.uint8, generator=g)
            pixels = squares.repeat_interleave(8, dim=0).repeat_interleave(8, dim=1)[:height, :width]
            yield Image(png(pixels), "image/png", "auto")

    def assertRows(self, model, block):
        for image in self.images():
            ids, inputs = block.prepare([5, 60, 6], [image], lambda: False)
            rows = inputs[0]["rows"]
            self.assertEqual(ids, [5, 61] + [60] * rows + [62, 6])
            found, want = block.rows(inputs[0]), self.reference(model, inputs[0])
            self.assertEqual(tuple(found.shape), (rows, 48))
            self.assertLess(float((found - want).abs().max()), 1e-5 * max(1.0, float(want.abs().max())))

    def test_its_rows_are_the_reference_encoders(self):
        model = self.checkpoint()
        with tempfile.TemporaryDirectory() as folder:
            block, nbytes = self.block(model, folder)
            self.assertEqual(nbytes, 4 * sum(tensor.numel() for name, tensor in model.state_dict().items()
                                             if name.startswith(("model.vision_tower.", "model.embed_vision."))))
            self.assertRows(model, block)

    def test_a_checkpoint_without_bounds_bias_and_scale_is_read_the_same(self):
        # No clamps and no standardisation stored (the block reads what the checkpoint stores), one key head a
        # query head.
        model = self.checkpoint(standardize=False, use_clipped_linears=False, num_key_value_heads=4)
        with tempfile.TemporaryDirectory() as folder:
            block, _ = self.block(model, folder)
            self.assertIsNone(block.std_bias)
            self.assertEqual(block.layers[0]["q_proj"][1:], (None, None, None, None))
            self.assertRows(model, block)


if __name__ == "__main__":
    unittest.main()
