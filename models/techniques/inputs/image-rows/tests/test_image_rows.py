"""image-rows: its code mounts beside model-template's and registers what entry.json says it provides; its host half
(a PNG decoded without an imaging library, the fitted size) against the format's rules, and its encoder against the
README's formulas written out a patch and a head at a time over a random checkpoint under the technique's tensor
names. Against a reference implementation, as a whole engine: the tests of the model plugins that compose it."""
import json
import math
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
from crit_core.model import open_model

HERE = Path(__file__).resolve().parents[1]
PROCESSOR = {"do_convert_rgb": True, "do_normalize": False, "do_rescale": True, "do_resize": True,
             "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0], "max_soft_tokens": 70, "patch_size": 4,
             "pooling_kernel_size": 2, "resample": 3, "rescale_factor": 1 / 255}


def mounted():
    from crit.models import mounted as mount   # crit's CLI: the technique as model-template mounts it
    return mount(json.loads((HERE / "entry.json").read_text(encoding="utf-8"))["source"])


def pixels_module():
    import sys
    return sys.modules[mounted().prepared.__module__]


def png(rows, colour=2, filters=(0,), palette=None):
    """A PNG of `rows` ([height][width][channels] uint8 list rows), each row filtered by the next of `filters`."""
    height, width, channels = len(rows), len(rows[0]), len(rows[0][0])
    raw, before = b"", bytes(width * channels)
    for y, row in enumerate(rows):
        line, kind = bytes(v for pixel in row for v in pixel), filters[y % len(filters)]
        out = bytearray(line)
        for i in range(len(line)):
            left = line[i - channels] if i >= channels else 0
            above, corner = before[i], before[i - channels] if i >= channels else 0
            if kind == 1:
                out[i] = (line[i] - left) & 255
            elif kind == 2:
                out[i] = (line[i] - above) & 255
            elif kind == 3:
                out[i] = (line[i] - ((left + above) >> 1)) & 255
            elif kind == 4:
                p = left + above - corner
                pa, pb, pc = abs(p - left), abs(p - above), abs(p - corner)
                out[i] = (line[i] - (left if pa <= pb and pa <= pc else above if pb <= pc else corner)) & 255
        raw, before = raw + bytes([kind]) + bytes(out), line

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, colour, 0, 0, 0))
            + (chunk(b"PLTE", bytes(palette)) if palette else b"")
            + chunk(b"IDAT", zlib.compress(raw)[:40]) + chunk(b"IDAT", zlib.compress(raw)[40:]) + chunk(b"IEND", b""))


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = mounted()
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))


@unittest.skipIf(torch is None, "torch")
class PixelTests(unittest.TestCase):
    def image(self, seed, height, width, channels=3):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, 256, (height, width, channels), dtype=torch.uint8, generator=g)

    def test_a_png_is_decoded_by_the_formats_rules_under_every_row_filter(self):
        decode = pixels_module()._png
        image = self.image(1, 11, 7)
        for filters in ((0,), (1,), (2,), (3,), (4,), (0, 1, 2, 3, 4)):
            with self.subTest(filters=filters):
                self.assertTrue(torch.equal(decode(png(image.tolist(), filters=filters)), image))
        # an alpha channel is dropped, a grey image repeated over the channels, a palette looked up
        alpha = self.image(2, 5, 6, 4)
        self.assertTrue(torch.equal(decode(png(alpha.tolist(), colour=6, filters=(4, 1))), alpha[..., :3]))
        grey = self.image(3, 4, 9, 1)
        self.assertTrue(torch.equal(decode(png(grey.tolist(), colour=0, filters=(3,))), grey.expand(4, 9, 3)))
        table = self.image(4, 1, 16)[0]
        index = self.image(5, 6, 5, 1) % 16
        found = decode(png(index.tolist(), colour=3, palette=table.reshape(-1).tolist()))
        self.assertTrue(torch.equal(found, table[index[..., 0].long()]))

    def test_what_it_cannot_decode_is_refused_with_the_reason(self):
        module = pixels_module()
        sixteen = b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sIIBBBBBI", 13, b"IHDR", 2, 2, 16, 2, 0, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, "8 bits a channel"):
            module._png(sixteen + struct.pack(">I4s", 1, b"IDAT") + b"x" + bytes(4))
        with self.assertRaisesRegex(ValueError, "damaged|cut short"):
            module._png(png(self.image(6, 8, 8).tolist())[:-40] + bytes(40))
        try:
            import PIL   # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(ValueError, "Pillow"):
                module.decode(b"\xff\xd8\xff\xe0 not a PNG", "image/jpeg")
        else:
            with self.assertRaisesRegex(ValueError, "cannot be decoded"):
                module.decode(b"\xff\xd8\xff\xe0 not an image", "image/jpeg")

    def test_the_decoder_here_reads_a_png_as_the_imaging_library_does(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow: the decoder here is then the only one (held to the format's rules above)")
        import io
        module = pixels_module()
        for mode, channels in (("RGB", 3), ("RGBA", 4), ("L", 1)):
            image = self.image(7 + channels, 19, 23, channels)
            buffer = io.BytesIO()
            Image.fromarray(image.numpy() if channels > 1 else image[..., 0].numpy(), mode).save(buffer, format="PNG")
            data = buffer.getvalue()
            self.assertTrue(torch.equal(module._png(data).permute(2, 0, 1), module.decode(data)), mode)

    def test_an_image_is_fitted_to_whole_pooled_patches_within_the_most_it_may_take(self):
        fitted = pixels_module().fitted
        # (height, width) -> the size it is resized to, at 4 pixels a patch, 280 patches at most, 2x2 pooled
        for size, want in (((50, 80), (48, 80)), ((33, 200), (24, 160)), ((64, 64), (64, 64)),
                           ((300, 20), (256, 16)), ((16, 16), (64, 64)), ((2000, 3), (560, 8)), ((7, 4000), (8, 560))):
            with self.subTest(size=size):
                found = fitted(*size, 4, 280, 2)
                self.assertEqual(found, want)
                self.assertLessEqual(found[0] * found[1], 280 * 16)
                self.assertEqual((found[0] % 8, found[1] % 8), (0, 0))


SECTION = {"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
           "rms_norm_eps": 1e-6, "hidden_activation": "gelu_pytorch_tanh", "pooling_kernel_size": 2,
           "rope_parameters": {"rope_theta": 100.0}}
WIDTH, INNER, HIDDEN = 32, 48, 40   # the encoder's width, its MLPs' and the decoder's


def checkpoint(section=SECTION, tower="vision_tower.", projector="embed_vision.", bounds=True, standardise=True):
    """{name: tensor} of a random encoder under the names the technique reads."""
    g = torch.Generator().manual_seed(3)

    def random(*shape, scale=1.0):
        return torch.randn(*shape, generator=g) * scale
    tensors = {tower + "patch_embedder.input_proj.weight": random(WIDTH, 48, scale=1.5),
               tower + "patch_embedder.position_embedding_table": random(2, 64, WIDTH, scale=0.5),
               projector + "embedding_projection.weight": random(HIDDEN, WIDTH, scale=0.3)}
    keys = section["num_key_value_heads"] * section["head_dim"]
    queries = section["num_attention_heads"] * section["head_dim"]
    shapes = {"self_attn.q_proj": (queries, WIDTH), "self_attn.k_proj": (keys, WIDTH), "self_attn.v_proj": (keys, WIDTH),
              "self_attn.o_proj": (WIDTH, queries), "mlp.gate_proj": (INNER, WIDTH), "mlp.up_proj": (INNER, WIDTH),
              "mlp.down_proj": (WIDTH, INNER)}
    for i in range(section["num_hidden_layers"]):
        at = f"{tower}encoder.layers.{i}."
        for part, shape in shapes.items():
            tensors[f"{at}{part}.linear.weight"] = random(*shape, scale=0.4)
            if bounds:   # bounds that clip some values
                for name, value in (("input_min", -0.9), ("input_max", 1.1), ("output_min", -0.8), ("output_max", 0.7)):
                    tensors[f"{at}{part}.{name}"] = torch.tensor(value)
        for part in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "post_feedforward_layernorm"):
            tensors[f"{at}{part}.weight"] = 1 + random(WIDTH, scale=0.2)
        for part in ("q_norm", "k_norm"):
            tensors[f"{at}self_attn.{part}.weight"] = 1 + random(section["head_dim"], scale=0.2)
    if standardise:
        tensors[tower + "std_bias"] = random(WIDTH, scale=0.1)
        tensors[tower + "std_scale"] = 1 + torch.rand(WIDTH, generator=g)
    return tensors


def by_the_formulas(tensors, section, image, tower="vision_tower.", projector="embed_vision."):
    """The README's formulas, a patch and a head at a time in FP64: the rows of `image` ({"pixels", "places"})."""
    wide = torch.float64
    eps, kernel = section["rms_norm_eps"], section["pooling_kernel_size"]
    heads, groups, size = section["num_attention_heads"], section["num_key_value_heads"], section["head_dim"]
    theta = section["rope_parameters"]["rope_theta"]

    def stored(name):
        return tensors[name].to(wide) if name in tensors else None

    def clamped(x, low, high):
        return x if low is None else torch.minimum(torch.maximum(x, low), high)

    def linear(x, at):
        x = clamped(x, stored(at + "input_min"), stored(at + "input_max"))
        return clamped(stored(at + "linear.weight") @ x, stored(at + "output_min"), stored(at + "output_max"))

    def rms(x, weight=None):
        y = x / torch.sqrt((x * x).mean() + eps)
        return y if weight is None else y * weight

    def act(x):
        if section["hidden_activation"] == "silu":
            return x * torch.sigmoid(x)
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

    def turned(vector, place):
        # each half of a head is pairs (i, i + a quarter) turned by the coordinate times theta^(-2i / half)
        half, out = size // 2, vector.clone()
        for k, coordinate in enumerate(place):
            for i in range(half // 2):
                angle = coordinate * theta ** (-2 * i / half)
                a, b = vector[k * half + i], vector[k * half + half // 2 + i]
                out[k * half + i] = a * math.cos(angle) - b * math.sin(angle)
                out[k * half + half // 2 + i] = b * math.cos(angle) + a * math.sin(angle)
        return out
    places = [tuple(int(v) for v in place) for place in image["places"]]
    table = stored(tower + "patch_embedder.position_embedding_table")
    h = [stored(tower + "patch_embedder.input_proj.weight") @ (2 * pixels.to(wide) - 1) + table[0][x] + table[1][y]
         for pixels, (x, y) in zip(image["pixels"], places)]
    for i in range(section["num_hidden_layers"]):
        at = f"{tower}encoder.layers.{i}."
        normed = [rms(row, stored(at + "input_layernorm.weight")) for row in h]

        def split(row, part, count, weight, place=None):
            found = linear(row, f"{at}self_attn.{part}.").view(count, size)
            found = [rms(head, weight) for head in found]
            return found if place is None else [turned(head, place) for head in found]
        q = [split(row, "q_proj", heads, stored(at + "self_attn.q_norm.weight"), place) for row, place in zip(normed, places)]
        k = [split(row, "k_proj", groups, stored(at + "self_attn.k_norm.weight"), place) for row, place in zip(normed, places)]
        v = [split(row, "v_proj", groups, None) for row in normed]
        for p in range(len(h)):
            mixed = []
            for head in range(heads):
                group = head // (heads // groups)
                weights = torch.softmax(torch.stack([q[p][head] @ k[j][group] for j in range(len(h))]), dim=0)
                mixed.append(sum(weights[j] * v[j][group] for j in range(len(h))))
            h[p] = h[p] + rms(linear(torch.cat(mixed), at + "self_attn.o_proj."), stored(at + "post_attention_layernorm.weight"))
        for p in range(len(h)):
            x = rms(h[p], stored(at + "pre_feedforward_layernorm.weight"))
            x = linear(act(linear(x, at + "mlp.gate_proj.")) * linear(x, at + "mlp.up_proj."), at + "mlp.down_proj.")
            h[p] = h[p] + rms(x, stored(at + "post_feedforward_layernorm.weight"))
    rows = []
    for top in range(0, max(y for _, y in places) + 1, kernel):
        for left in range(0, max(x for x, _ in places) + 1, kernel):
            square = [row for row, (x, y) in zip(h, places) if left <= x < left + kernel and top <= y < top + kernel]
            pooled = sum(square) / len(square) * math.sqrt(WIDTH)
            if tower + "std_bias" in tensors:
                pooled = (pooled - stored(tower + "std_bias")) * stored(tower + "std_scale")
            rows.append(stored(projector + "embedding_projection.weight") @ rms(pooled))
    return torch.stack(rows)


@unittest.skipIf(torch is None, "torch")
class EncoderTests(unittest.TestCase):
    """The encoder's rows against the formulas over the same patches, a random checkpoint: with and without the
    stored bounds, bias and scale, grouped key heads and one a query head, the encoder beside the decoder and under
    the layout's own names."""

    def block(self, tensors, folder, config=None, prefix="model.language_model.", spec=None):
        """The technique's block as a composed model hands it its checkpoint, its decoder's prefix and width, and
        the whole checkpoint's config and description files."""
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
        config = config or {"vision_config": SECTION, "image_token_id": 60, "boi_token_id": 61, "eoi_token_id": 62}
        composed = SimpleNamespace(torch=torch, device=torch.device("cpu"), prefix=prefix, ck=Checkpoint(),
                                   hidden=HIDDEN, whole=SimpleNamespace(config=config, json=open_model(folder).json))
        cls = mounted().INPUTS["image-rows"]
        self.assertIsNone(cls.serves(composed, spec or {}))
        return cls(composed, spec or {}), cls.device_bytes(composed, spec or {})

    def images(self):
        from crit_plugins import Image
        g = torch.Generator().manual_seed(9)
        for height, width in ((20, 36), (64, 64), (40, 12), (16, 16)):
            squares = torch.randint(0, 256, (-(-height // 8), -(-width // 8), 3), dtype=torch.uint8, generator=g)
            pixels = squares.repeat_interleave(8, dim=0).repeat_interleave(8, dim=1)[:height, :width]
            yield Image(png(pixels.tolist()), "image/png", "auto")

    def assertRows(self, block, tensors, section=SECTION, tokens=(61, 60, 62), **names):
        begin, image_token, end = tokens
        for image in self.images():
            ids, inputs = block.prepare([5, image_token, 6], [image], lambda: False)
            rows = inputs[0]["rows"]
            around = ([begin] if begin is not None else []), ([end] if end is not None else [])
            self.assertEqual(ids, [5] + around[0] + [image_token] * rows + around[1] + [6])
            found, want = block.rows(inputs[0]), by_the_formulas(tensors, section, inputs[0], **names)
            self.assertEqual(tuple(found.shape), (rows, HIDDEN))
            self.assertLess(float((found - want).abs().max()), 1e-4 * max(1.0, float(want.abs().max())))
            places, soft = block.soft(inputs)
            self.assertEqual(places.tolist(), list(range(inputs[0]["at"], inputs[0]["at"] + rows)))
            self.assertTrue(torch.equal(soft, found))

    def test_its_rows_are_the_formulas(self):
        tensors = {"model." + name: tensor for name, tensor in checkpoint().items()}
        tensors["model.language_model.embed_tokens.weight"] = torch.zeros(4, HIDDEN)   # the decoder's, not counted
        with tempfile.TemporaryDirectory() as folder:
            block, nbytes = self.block(tensors, folder)
            self.assertEqual(nbytes, 4 * sum(tensor.numel() for name, tensor in tensors.items()
                                             if "language_model" not in name))
            self.assertEqual(block.facts(), {"rows": 70, "patch": 4, "kernel": 2, "layers": 2, "width": WIDTH})
            self.assertEqual(block.exactness(), {"decode": None, "prompt": "exact"})
            self.assertRows(block, tensors, tower="model.vision_tower.", projector="model.embed_vision.")
            # the bounds clip: without them the rows are others
            free = {name: tensor for name, tensor in tensors.items() if not name.endswith(("_min", "_max"))}
            other, _ = self.block(free, folder)
            image = block.prepare([60], list(self.images())[:1], lambda: False)[1][0]
            self.assertGreater(float((block.rows(image) - other.rows(image)).abs().max()), 0.05)
            # two images of one size give other rows: the rows follow the pixels
            g = torch.Generator().manual_seed(4)
            from crit_plugins import Image
            second = Image(png(torch.randint(0, 256, (64, 64, 3), dtype=torch.uint8, generator=g).tolist()), "image/png", "auto")
            a = block.rows(block.prepare([60], [list(self.images())[1]], lambda: False)[1][0])
            b = block.rows(block.prepare([60], [second], lambda: False)[1][0])
            self.assertGreater(float((a - b).abs().mean()), 0.2 * float(a.abs().mean()))

    def test_its_pooling_is_each_squares_mean_and_repeats_bit_for_bit_on_the_device(self):
        # A sum by atomics (index_add_ on a GPU) gave other bits each run, and greedy replies over the image that
        # differed from one run to the next.
        tensors = {"model." + name: tensor for name, tensor in checkpoint().items()}
        with tempfile.TemporaryDirectory() as folder:
            block, _ = self.block(tensors, folder)
        g = torch.Generator().manual_seed(3)
        places = torch.stack(torch.meshgrid(torch.arange(14), torch.arange(10), indexing="xy"), -1).reshape(-1, 2)
        h = torch.randn(places.shape[0], 8, generator=g)
        want = torch.stack([h[(places[:, 0] // 2 == x) & (places[:, 1] // 2 == y)].mean(0)
                            for y in range(5) for x in range(7)])
        self.assertLess(float((block._pooled(h, places) - want).abs().max()), 1e-6)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            h_at, places_at = h.to(device), places.to(device)
            first = block._pooled(h_at, places_at)
            for _ in range(20):
                self.assertTrue(torch.equal(block._pooled(h_at, places_at), first), device)

    def test_a_checkpoint_without_bounds_bias_and_scale_and_with_its_own_names_is_read_the_same(self):
        # No clamps and no standardisation stored (the block reads what the checkpoint stores), one key head a
        # query head, another gate, the tensors and the token ids under other names, no begin or end token, and
        # the encoder beside a decoder at the root: the layout's fields.
        section = {**SECTION, "num_key_value_heads": 4, "hidden_activation": "silu"}
        tensors = checkpoint(section, tower="eye.", projector="eye_out.", bounds=False, standardise=False)
        config = {"eye_config": section, "picture_id": 9, "boi_token_id": None, "eoi_token_id": None}
        spec = {"section": "eye_config", "tower": "eye.", "projector": "eye_out.", "tokens": {"image": "picture_id"}}
        with tempfile.TemporaryDirectory() as folder:
            block, _ = self.block(tensors, folder, config, prefix="decoder.", spec=spec)
            self.assertIsNone(block.std_bias)
            self.assertEqual(block.layers[0]["q_proj"][1:], (None, None, None, None))
            self.assertRows(block, tensors, section, tokens=(None, 9, None), tower="eye.", projector="eye_out.")

    def test_a_checkpoint_without_the_encoder_or_its_processor_config_is_not_served(self):
        tensors = {"model." + name: tensor for name, tensor in checkpoint().items()}
        cls = mounted().INPUTS["image-rows"]
        with tempfile.TemporaryDirectory() as folder:
            block, _ = self.block(tensors, folder)
            (Path(folder) / "preprocessor_config.json").unlink()
            config = {"vision_config": SECTION, "image_token_id": 60}
            composed = SimpleNamespace(prefix="model.language_model.", ck=list(tensors),
                                       whole=SimpleNamespace(config=config, json=open_model(folder).json))
            self.assertIn("no image processor config", cls.serves(composed, {}))
            composed.whole.config = {"image_token_id": 60}
            self.assertIn("no entry of its image encoder", cls.serves(composed, {}))
            composed.ck = [name for name in tensors if "vision_tower" not in name]
            self.assertIn("stores no image encoder", cls.serves(composed, {}))
            with self.assertRaisesRegex(ValueError, "more image placeholders"):
                block.prepare([60, 60], list(self.images())[:1], lambda: False)
            with self.assertRaisesRegex(ValueError, "without its placeholder"):
                block.prepare([5], list(self.images())[:1], lambda: False)
            # a request cancelled while its images are prepared leaves the prompt as it came
            self.assertEqual(block.prepare([5, 60], list(self.images())[:1], lambda: True), ([5, 60], []))


if __name__ == "__main__":
    unittest.main()
