"""gemma4-model with images as a whole engine (crit_models.testing): a Gemma 4 checkpoint that carries its image
encoder, against transformers' log-probabilities and greedy choices of the same checkpoint over the same images."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import unittest
import zlib

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY
LIMIT = 0.08        # the most a reply's distributions may leave the reference's, a token on average (nats)
ALTERNATIVES = 8    # the most likely tokens a reply token's distribution is compared over
IMAGE, BEGIN, END = 250, 251, 252   # the placeholder an image's rows stand at, and the tokens around them
PROCESSOR = {"do_convert_rgb": True, "do_normalize": False, "do_rescale": True, "do_resize": True,
             "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0], "max_soft_tokens": 70, "patch_size": 4,
             "pooling_kernel_size": 2, "resample": 3, "rescale_factor": 1 / 255}


def png(pixels):
    """An RGB image ([height][width][3] uint8) as a PNG's bytes."""
    height, width, _ = pixels.shape
    raw = b"".join(b"\x00" + bytes(row.reshape(-1).tolist()) for row in pixels)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def picture(seed, height, width):
    """A random image of flat squares of 8 pixels (its patches then differ from one image to the next more than
    noise's means do), as a request carries it (crit_plugins.Image)."""
    from crit_plugins import Image
    g = torch.Generator().manual_seed(seed)
    squares = torch.randint(0, 256, (-(-height // 8), -(-width // 8), 3), dtype=torch.uint8, generator=g)
    pixels = squares.repeat_interleave(8, dim=0).repeat_interleave(8, dim=1)[:height, :width]
    return Image(png(pixels), "image/png", "auto")


@unittest.skipIf(torch is None, "torch")
class ImageTests(t.Engines):
    """A Gemma 4 checkpoint with its image encoder (the layout's `images`: image-rows): an image's placeholder in
    the prompt becomes the rows its patches give through the encoder (clipped projections, standardised and
    projected into the decoder's width), which the decoder reads in place of embedding rows. The prefill chunk is
    shorter than an image's rows, so an image's rows span prompt chunks."""
    plugin = HERE
    options = {**t.OPTIONS, "prefill_chunk": 32}
    reference_fp32 = on_average = True

    @classmethod
    def checkpoint(cls, root):
        if not hasattr(transformers, "Gemma4ForConditionalGeneration"):
            return None
        text = transformers.Gemma4TextConfig(
            vocab_size=256, vocab_size_per_layer_input=256, hidden_size=128, intermediate_size=256,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32, global_head_dim=64,
            num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=24,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            enable_moe_block=False, hidden_size_per_layer_input=0, max_position_embeddings=2048, rms_norm_eps=1e-6,
            tie_word_embeddings=False, final_logit_softcapping=30.0, pad_token_id=0, eos_token_id=1, bos_token_id=2,
            rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
                                                "rope_type": "proportional"},
                             "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}})
        vision = transformers.Gemma4VisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, patch_size=4, pooling_kernel_size=2, position_embedding_size=64, standardize=True,
            use_clipped_linears=True)
        config = transformers.Gemma4Config(text_config=text, vision_config=vision, audio_config=None,
                                           image_token_id=IMAGE, boi_token_id=BEGIN, eoi_token_id=END,
                                           video_token_id=253, audio_token_id=254, tie_word_embeddings=False)
        model = transformers.Gemma4ForConditionalGeneration(config)
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "vision_tower" in name:
                    if name.endswith("position_embedding_table"):   # a row a coordinate, not all ones
                        parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.5)
                    elif name.endswith("input_proj.weight"):
                        # a patch's row follows its pixels more than its place: one image's rows are not the next's
                        parameter.mul_(12.0)
                    elif "norm" in name:
                        parameter.copy_(1.0 + torch.randn(parameter.shape, generator=g) * 0.2)
                elif name.endswith(("q_norm.weight", "k_norm.weight")):
                    parameter.copy_(0.35 + torch.randn(parameter.shape, generator=g) * 0.03)   # (test_device.py)
                elif "post_" in name and name.endswith(".weight"):
                    parameter.copy_(0.1 + torch.randn(parameter.shape, generator=g) * 0.02)
                elif "norm" in name and name.endswith(".weight"):
                    parameter.copy_(1.0 + torch.randn(parameter.shape, generator=g) * 0.1)
            for name, buffer in model.named_buffers():
                if name.endswith("layer_scalar"):
                    buffer.fill_(0.5 + 0.25 * int(name.split(".")[-2]))
                elif name.endswith(("input_min", "output_min")):   # bounds that clip some values
                    buffer.fill_(-0.4)
                elif name.endswith(("input_max", "output_max")):
                    buffer.fill_(0.5)
                elif name.endswith("std_bias"):
                    buffer.copy_(torch.randn(buffer.shape, generator=g) * 0.1)
                elif name.endswith("std_scale"):
                    buffer.copy_(1.0 + torch.rand(buffer.shape, generator=g))
            model.lm_head.weight[240:].zero_()   # no reply writes a placeholder or the tokens around it
        path = cls.save(model, root)
        (path / "preprocessor_config.json").write_text(json.dumps(PROCESSOR), encoding="utf-8")
        return path

    def text(self, seed, length):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(3, 240, (length,), generator=g).tolist()

    def cases(self):
        """[(ids with a placeholder an image, the images)]: an image first, inside the prompt and last, a wide and
        a tall one, and two images in one prompt."""
        return [(self.text(1, 9) + [IMAGE] + self.text(2, 14), [picture(11, 50, 80)]),
                ([2, IMAGE] + self.text(3, 21), [picture(12, 33, 200)]),
                (self.text(4, 40) + [IMAGE] + self.text(5, 6) + [IMAGE] + self.text(6, 5),
                 [picture(13, 64, 64), picture(14, 120, 30)]),
                (self.text(7, 12) + [IMAGE], [picture(15, 16, 16)])]

    def reference_logits(self, ids, inputs):
        """transformers' logits of the prepared prompt over the same patches, padded as its processor pads them."""
        most = PROCESSOR["max_soft_tokens"] * PROCESSOR["pooling_kernel_size"] ** 2
        pixels = torch.zeros(len(inputs), most, inputs[0]["pixels"].shape[1])
        places = torch.full((len(inputs), most, 2), -1, dtype=torch.int64)
        for i, image in enumerate(inputs):
            count = image["pixels"].shape[0]
            pixels[i, :count], places[i, :count] = image["pixels"], image["places"]
        with torch.no_grad():
            return self.reference(input_ids=torch.tensor([ids], device=self.device),
                                  pixel_values=pixels.to(self.device),
                                  image_position_ids=places.to(self.device)).logits[0].float()

    def reply(self, engine, ids, images, tokens=12):
        """(the prepared ids, its inputs, the greedy reply, each reply token's ALTERNATIVES most likely tokens with
        their log-probabilities)."""
        prepared, inputs = engine.prepare(ids, images)
        top = []
        found, _ = engine.generate(prepared, tokens, stop_tokens=[], sampling=GREEDY, inputs=inputs,
                                   logprobs=ALTERNATIVES, on_tokens=lambda _, rows: top.extend(r[1] for r in rows))
        return prepared, inputs, found, top

    def gap(self, prepared, tokens, top, logits):
        """How far the reply's distributions lie from the reference's (`logits` of the prompt and the reply): the
        engine's most likely tokens' log-probabilities against the reference's of the same tokens, on average."""
        want = logits[len(prepared) - 1:len(prepared) - 1 + len(tokens)].log_softmax(-1)
        gaps = [abs(value - float(want[i][token])) for i, row in enumerate(top) for token, value in row]
        return sum(gaps) / len(gaps)

    def assertFollows(self, engine, ids, images):
        prepared, inputs, tokens, top = self.reply(engine, ids, images)
        logits = self.reference_logits(prepared + tokens, inputs)
        rows = logits[len(prepared) - 1:len(prepared) - 1 + len(tokens)]
        for i, token in enumerate(tokens):   # the reference's choice, unless two logits tie within BF16's step
            self.assertGreater(float(rows[i][token]), float(rows[i].max()) - 0.25, (i, tokens))
        self.assertLess(self.gap(prepared, tokens, top, logits), LIMIT)
        return prepared, inputs, tokens, top

    def test_the_checkpoint_declares_its_images_and_the_layout_composes_the_encoder(self):
        from crit_core.engine import architecture_facts, takes_images
        from crit_plugins.assemble import Registry
        manifest = Registry.discover(self.package / "plugins")[self.model_id]
        self.assertTrue(takes_images(manifest, architecture_facts(self.model)))
        self.assertFalse(takes_images(manifest, ["model_type:gemma4_text", "section:text_config"]))
        model = self.engine.model
        self.assertEqual(type(model.images).__name__, "ImageRows")
        self.assertEqual(self.engine.info()["image_rows"], {"rows": 70, "patch": 4, "kernel": 2, "layers": 2,
                                                            "width": 32})
        self.assertIsNone(model.facts()["images_refused"])

    def test_an_images_placeholder_becomes_the_positions_its_rows_take(self):
        ids, images = self.cases()[0]
        prepared, inputs = self.engine.prepare(ids, images)
        # 50x80 pixels fit 280 patches of 4 pixels as 48x80: 12x20 patches, 6x10 pooled rows
        self.assertEqual(prepared, ids[:9] + [BEGIN] + [IMAGE] * 60 + [END] + ids[10:])
        self.assertEqual((inputs[0]["rows"], inputs[0]["at"], tuple(inputs[0]["pixels"].shape)), (60, 10, (240, 48)))
        with self.assertRaisesRegex(Exception, "more image placeholders than the request has images"):
            self.engine.prepare(ids + [IMAGE], images)
        with self.assertRaisesRegex(Exception, "an image without its placeholder"):
            self.engine.prepare(ids, images + images)

    def test_replies_over_images_are_transformers_choices(self):
        for ids, images in self.cases():
            with self.subTest(prompt=len(ids), images=len(images)):
                self.assertFollows(self.engine, ids, images)

    def test_the_reply_follows_the_image_not_its_placeholders(self):
        # Two images of one size take the same placeholders: the prompts' ids are the same, and only the rows
        # differ. The engine follows the reference on each. Held to the reference over the other image, or to the
        # reference that reads the placeholders as tokens, the same reply's distributions lie several times further
        # away than a reply's may (LIMIT, 0.08 nat): an engine that read another image's rows, or the placeholders' own,
        # would not pass.
        ids = self.text(8, 30) + [IMAGE] + self.text(9, 3)
        first, second = picture(21, 40, 40), picture(22, 40, 40)
        a_ids, a_inputs, a, a_top = self.assertFollows(self.engine, ids, [first])
        b_ids, b_inputs, b, b_top = self.assertFollows(self.engine, ids, [second])
        self.assertEqual(a_ids, b_ids)
        found = [self.gap(a_ids, a, a_top, self.reference_logits(a_ids + a, a_inputs)),
                 self.gap(a_ids, a, a_top, self.reference_logits(a_ids + a, b_inputs)),
                 self.gap(b_ids, b, b_top, self.reference_logits(b_ids + b, a_inputs)),
                 self.gap(a_ids, a, a_top, self.logits(a_ids + a))]
        self.assertLess(found[0], LIMIT, found)
        self.assertGreater(min(found[1:]), 0.2, found)   # (measured: 0.02 against 0.28, 0.31 and 0.41)
        # The second request was not answered from the first one's prompt (a prompt with images is neither kept
        # nor resumed), and the first image's reply stands when asked again.
        self.assertEqual(self.reply(self.engine, ids, [first])[2], a)

    def test_requests_with_images_decode_together_what_each_decodes_alone(self):
        cases = self.cases()
        alone = [self.reply(self.engine, ids, images)[2] for ids, images in cases]
        with ThreadPoolExecutor(len(cases)) as pool:
            together = list(pool.map(lambda case: self.reply(self.engine, *case)[2], cases))
        self.assertEqual(together, alone)

    def test_a_prompt_without_images_scores_as_before(self):
        (ids,) = self.prompts(1, 90)
        self.assertScores(self.engine, [min(token, 240) for token in ids])


# A release's own spelling of the checkpoint (test_device.py's, with the decoder beside an encoder under names of its
# own), and the names rules a layout serving it would carry to map it back.
RELEASE_SPELLING = [["^model\\.language_model\\.layers\\.(\\d+)\\.", "lm.layer.\\1.", 1],
                    ["^model\\.language_model\\.", "lm."], ["^lm_head\\.", "lm.logits."],
                    ["^model\\.vision_tower\\.encoder\\.layers\\.(\\d+)\\.", "eye.block.\\1.", 1],
                    ["^model\\.vision_tower\\.patch_embedder\\.", "eye.patches."], ["^model\\.vision_tower\\.", "eye."],
                    ["^model\\.embed_vision\\.embedding_projection\\.", "eye.out."],
                    ["\\.self_attn\\.", ".attention."], ["_feedforward_layernorm", "_ffw_norm"],
                    ["\\.layer_scalar$", ".output_scale"]]
RELEASE_NAMES = [["\\.output_scale$", ".layer_scalar"], ["_ffw_norm", "_feedforward_layernorm"],
                 ["\\.attention\\.", ".self_attn."],
                 ["^eye\\.out\\.", "model.embed_vision.embedding_projection."],
                 ["^eye\\.patches\\.", "model.vision_tower.patch_embedder."],
                 ["^eye\\.block\\.(\\d+)\\.", "model.vision_tower.encoder.layers.\\1.", -1],
                 ["^eye\\.", "model.vision_tower."],
                 ["^lm\\.logits\\.", "lm_head."], ["^lm\\.layer\\.(\\d+)\\.", "model.language_model.layers.\\1.", -1],
                 ["^lm\\.", "model.language_model."]]


@unittest.skipIf(torch is None, "torch")
class RespelledImageTests(t.Respelled, ImageTests):
    """The checkpoint and its image encoder under a release's own tensor names (RELEASE_SPELLING), which names
    rules map back (RELEASE_NAMES): image-rows reads its tensors through the layout, so the engine keeps the
    reference."""
    spelling, names = RELEASE_SPELLING, RELEASE_NAMES

    @classmethod
    def checkpoint(cls, root):
        path = super().checkpoint(root)
        if path is not None:   # (the respelling rewrote the weights; the processor config stands beside them)
            assert (path / "preprocessor_config.json").is_file()
        return path


if __name__ == "__main__":
    unittest.main()
