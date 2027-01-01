"""diffusion-gemma-model as a whole engine (crit_models.testing): a DiffusionGemma checkpoint against transformers'
logits of the same canvases, pass by pass, and the serving contracts of a model that writes canvases."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import unittest

from crit_core.canvas import PATH, canvases, noised
from crit_core.draws import USER, uniform
from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY
LENGTH, PASSES = 16, 5


@unittest.skipIf(torch is None, "torch")
class CanvasTests(t.Layout):
    """A DiffusionGemma checkpoint: a prompt and each finished canvas read causally, a canvas's tokens seeing each
    other, its passes conditioned on the one before, a scalar a layer for each of the two, its BF16 weights computed
    by transformers in FP32. The window is shorter than the prompts and a canvas is shorter than the replies."""
    plugin, score_path = HERE, PATH
    library = t.BASE + ["topk-router", "experts-reference", "expert-tensors"]
    use = {**t.USE, **t.MOE}
    plugin_options = {"topk-router": {"score_before_selection": True, "renormalize": True}}

    @classmethod
    def checkpoint(cls, root):
        if not hasattr(transformers, "DiffusionGemmaForBlockDiffusion"):
            return None
        text = transformers.DiffusionGemmaTextConfig(
            vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, global_head_dim=64, num_global_key_value_heads=1, sliding_window=24,
            layer_types=["sliding_attention", "full_attention"] * 2, num_experts=8, top_k_experts=2,
            moe_intermediate_size=64, max_position_embeddings=2048, rms_norm_eps=1e-6, pad_token_id=0,
            eos_token_id=1, bos_token_id=2,
            rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
                                                "rope_type": "proportional"},
                             "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}})
        vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=2, head_dim=16, position_embedding_size=64)
        model = transformers.DiffusionGemmaForBlockDiffusion(transformers.DiffusionGemmaConfig(
            text_config=text, vision_config=vision, canvas_length=LENGTH))
        g = torch.Generator().manual_seed(5)

        def drawn(parameter, mean, spread):
            parameter.copy_(mean + torch.randn(parameter.shape, generator=g) * spread)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "vision" in name:
                    continue
                if name.endswith("embed_tokens.weight"):
                    drawn(parameter, 0.0, 0.1)   # the head too
                elif name.endswith(("experts.gate_up_proj", "experts.down_proj")):
                    drawn(parameter, 0.0, 0.08)
                elif "self_conditioning" in name and name.endswith("_proj.weight"):
                    drawn(parameter, 0.0, 0.1)   # as large as the embedding rows it is added to
                elif name.endswith("router.proj.weight"):
                    drawn(parameter, 0.0, 2.0)   # routes no rounding flips
                elif name.endswith(("q_norm.weight", "k_norm.weight")):
                    drawn(parameter, 0.35, 0.03)
                elif "post_" in name and name.endswith(".weight"):
                    drawn(parameter, 0.4, 0.04)   # a block adds a part of the stream's size: BF16's rounding with it
                elif name.endswith(("router.scale", "router.per_expert_scale")) or (
                        "norm" in name and name.endswith(".weight")):
                    drawn(parameter, 1.0, 0.1)
            for name, buffer in model.named_buffers():
                if name.endswith("layer_scalar"):   # a scalar a layer, a canvas's apart from the prompt's
                    buffer.fill_((0.7 if ".decoder." in name else 0.5) + 0.25 * int(name.split(".")[-2]))
        model.to(torch.bfloat16)
        cls.model = root / "model"
        model.save_pretrained(cls.model, safe_serialization=True)
        (cls.model / "generation_config.json").write_text(json.dumps(
            {"eos_token_id": [1], "max_denoising_steps": PASSES, "t_min": 0.4, "t_max": 0.8, "stability_threshold": 1,
             "confidence_threshold": 0.005, "sampler_config": {"_cls_name": "EntropyBoundSamplerConfig",
                                                               "entropy_bound": 0.1}}), encoding="utf-8")
        cls.reference = model.float().to(cls.device).eval()
        return cls.model

    def reference_logits(self, before, canvas, conditioning=None):
        """transformers' logits of a canvas after the text `before`, given the pass before's processed logits."""
        with torch.no_grad():
            found = self.reference(input_ids=torch.tensor([before], device=self.device),
                                   decoder_input_ids=canvas[None],
                                   self_conditioning_logits=None if conditioning is None else conditioning[None])
        return found.logits[0].float()

    def passes(self, prompt, tokens, sampling=GREEDY):
        """(reply, [(first output, pass, the ids it read, its logits)]) of a request, tapped where a pass runs."""
        model, seen = self.engine.model, []
        passes, rule = model.canvas_passes, model.canvas
        run = passes.run

        def tapped(key):   # every pass, also one started before its step: what it reads is in the rule's buffers
            (_, position, number), ids = rule.keys.tolist(), rule.ids.clone()
            h = run(key)
            seen.append((position, number, ids, torch.cat([rows for _, rows in model.canvas_logits(h)])))
            return h
        passes.run = tapped
        try:
            reply, facts = self.engine.generate(prompt, tokens, stop_tokens=[], sampling=sampling)
        finally:
            del passes.run
        return reply, seen, facts

    def gap(self, found, expected):
        """How far logits' log-probabilities are from the reference's, on average over its law, a position."""
        a, b = found.log_softmax(-1), expected.log_softmax(-1)
        return float((b.exp() * (a - b).abs()).sum(-1).mean())

    def test_the_layout_composes_the_decoder_with_a_scalar_for_each_way_it_reads(self):
        model = self.engine.model
        shapes = [(layer.mixer.kv_heads, layer.mixer.head_dim, layer.mixer.window) for layer in model.decoder]
        self.assertEqual(shapes, [(2, 32, 24), (1, 64, 0), (2, 32, 24), (1, 64, 0)])
        self.assertEqual([type(layer.ffn).__name__ for layer in model.decoder], ["ParallelMoE"] * 4)
        self.assertEqual([tuple(round(v, 1) for v in layer.res[4:]) for layer in model.decoder],
                         [(0.5, 0.7), (0.8, 0.9), (1.0, 1.2), (1.2, 1.5)])
        info = model.info()
        self.assertEqual((info["max_row_tokens"], info["decode_pass_steps"]), (LENGTH, PASSES - 1))

    def test_greedy_continuations_are_transformers_choices(self):
        # The harness's check as canvases have it: every pass of every canvas reads transformers' logits, and the last
        # one's most likely tokens (within BF16's step) are the reply.
        (prompt,) = self.prompts(1, 61)
        for sampling in (GREEDY, {"temperature": 1.0, "seed": 3}):
            reply, seen, _ = self.passes(prompt, 2 * LENGTH + 5, sampling)
            self.assertEqual(len(reply), 2 * LENGTH + 5)
            self.assertEqual(sorted({at for at, *_ in seen}), [0, LENGTH, 2 * LENGTH])
            before, gaps, missed = None, [], 0
            for at, number, ids, logits in seen:
                expected = self.reference_logits(prompt + reply[:at], ids, None if number == 1 else before)
                gaps.append(self.gap(logits, expected))
                if [k for k, *_ in seen[len(gaps):len(gaps) + 1]] != [at]:   # the canvas's last pass
                    row = expected[:len(reply) - at]
                    given = row[torch.arange(len(row)), torch.tensor(reply[at:at + len(row)])]
                    missed += int((given < row.amax(-1) - 0.25).sum())
                before = logits / (0.4 + 0.4 * (PASSES - number + 1) / PASSES)
            # BF16's rounding gives about 0.03 a pass; a window one position short 0.09, a pass without its
            # conditioning 1.4, a prompt's scalars in place of the canvas's 1.0
            self.assertLess(sum(gaps) / len(gaps), 0.05, gaps)
            self.assertLess(max(gaps), 0.2, gaps)
            self.assertLessEqual(missed, 1)

    def test_canvases_are_kept_renoised_and_settled_by_transformers_rule(self):
        # The engine's own logits through the reference's temperature schedule, sampler and stopping criteria
        from transformers.models.diffusion_gemma import generation_diffusion_gemma as g
        (prompt,) = self.prompts(1, 40)
        reply, seen, facts = self.passes(prompt, 3 * LENGTH)
        schedule = g.LinearTemperatureScheduleLogitsProcessor(t_min=0.4, t_max=0.8, max_denoising_steps=PASSES)
        sampler = g.EntropyBoundSampler(g.EntropyBoundSamplerConfig(entropy_bound=0.1), LENGTH, 256, PASSES)
        kept = 0
        for i, (at, number, _, logits) in enumerate(seen):
            if number == 1:
                stops = g.StableAndConfidentStoppingCriteria(stability_threshold=1, confidence_threshold=0.005)
            step = PASSES - number + 1
            processed, best = schedule(None, logits[None], cur_step=step), logits.argmax(-1)
            settled = bool(stops(best[None], processed)) or step == 1
            ended = i + 1 == len(seen) or seen[i + 1][1] == 1
            self.assertEqual(settled, ended, (at, number))
            if ended:
                self.assertEqual(best.tolist(), reply[at:at + LENGTH])
                continue
            sampler.accept_canvas(best[None], best[None], processed, step)
            accepted, following = sampler.accepted_token_mask[0], seen[i + 1][2]
            noise = [int(uniform(0, at + j, number, USER) * 256) for j in range(LENGTH)]
            self.assertEqual(following.tolist(), [int(best[j]) if accepted[j] else noise[j] for j in range(LENGTH)])
            kept += int(accepted.sum())
        self.assertTrue(0 < kept < LENGTH * (len(seen) - 3), kept)   # some accepted, some noise again
        self.assertEqual(sum(facts["passes"]), len(seen))

    def test_scores_follow_transformers_log_probabilities(self):
        (ids,) = self.prompts(1, 75)
        for first in (1, 40):
            scored = self.engine.score(ids, first, PATH, top_k=1)
            self.assertEqual(len(scored.target), len(ids) - first)
            for start, targets in canvases(first, len(ids), LENGTH):
                shown = torch.tensor(noised(ids, start, LENGTH, 256), device=self.device)
                logp = self.reference_logits(ids[:start], shown).log_softmax(-1)[:targets]
                want = logp[torch.arange(targets), torch.tensor(ids[start:start + targets])].tolist()
                gaps = [abs(a - b) for a, b in zip(scored.target[start - first:], want)]
                self.assertLess(sum(gaps) / len(gaps), 0.1, (first, start, gaps))

    def test_a_replay_with_log_probabilities_scores_the_text_it_replays(self):
        (ids,) = self.prompts(1, 60)
        found = []
        tokens, _ = self.engine.generate(ids[:21], len(ids) - 21, stop_tokens=[], replay=ids[21:], sampling=GREEDY,
                                         logprobs=2, on_tokens=lambda _tokens, values: found.extend(values))
        self.assertEqual(tokens, ids[21:])
        scored = self.engine.score(ids, 21, PATH, top_k=2)
        self.assertEqual([value for value, _ in found], scored.target)
        self.assertEqual([[tuple(pair) for pair in top] for _, top in found],
                         [[tuple(pair) for pair in top] for top in scored.top])

    def test_a_timed_replay_denoises_as_a_request_does(self):
        (ids,) = self.prompts(1, 50)
        tokens, facts = self.engine.generate(ids[:20], 30, stop_tokens=[], replay=ids[20:], sampling=GREEDY)
        self.assertEqual((tokens, len(facts["passes"])), (ids[20:], 2))
        self.assertGreater(min(facts["passes"]), 1)

    def test_log_probabilities_are_the_settling_passes(self):
        (prompt,) = self.prompts(1, 30)
        found = []
        reply, _ = self.engine.generate(prompt, 20, stop_tokens=[], sampling=GREEDY, logprobs=3,
                                        on_tokens=lambda _tokens, values: found.extend(values))
        self.assertEqual(len(found), 20)
        self.assertEqual([top[0][0] for _, top in found], reply)
        self.assertEqual([top[0][1] for _, top in found], [value for value, _ in found])

    def test_requests_in_flight_together_write_what_each_writes_alone(self):
        for sampling in (GREEDY, {"temperature": 1.0, "top_p": 0.9, "seed": 7}):
            prompts = self.prompts(6, 9)
            alone = [self.engine.generate(p, 24, stop_tokens=[], sampling=sampling)[0] for p in prompts]
            with ThreadPoolExecutor(6) as pool:
                together = list(pool.map(
                    lambda p: self.engine.generate(p, 24, stop_tokens=[], sampling=sampling)[0], prompts))
            self.assertEqual(together, alone)
            self.assertEqual(self.engine.generate(prompts[0], 24, stop_tokens=[], sampling=sampling)[0], alone[0])

    def test_a_canvas_ends_at_a_stop_token(self):
        (prompt,) = self.prompts(1, 12)
        reply, _ = self.engine.generate(prompt, 40, stop_tokens=[], sampling=GREEDY)
        stop = reply[20]
        cut, _ = self.engine.generate(prompt, 40, stop_tokens=[stop], sampling=GREEDY)
        self.assertEqual(cut, reply[:reply.index(stop) + len(cut) - reply.index(stop)])
        self.assertLessEqual(reply.index(stop), len(cut))

    def test_a_prompt_the_cache_holds_and_one_in_passes_write_the_same_canvases(self):
        (prompt,) = self.prompts(1, 70)
        want = self.engine.generate(prompt, 20, stop_tokens=[], sampling=GREEDY, prompt_cache=True)[0]
        again, facts = self.engine.generate(prompt, 20, stop_tokens=[], sampling=GREEDY, prompt_cache=True)
        self.assertEqual(again, want)
        short = self.load(prefill_chunk=16, span_seconds=1e-6, passes="on")   # and a finished canvas in short chunks
        self.assertEqual(short.generate(prompt, 40, stop_tokens=[], sampling=GREEDY)[0][:20], want)

    def test_decode_runs_in_rounds(self):   # a canvas's passes are steps, none a captured round
        self.assertIsNone(self.engine.model.facts()["rounds"])

    def test_what_a_canvas_cannot_follow_is_refused(self):
        with self.assertRaisesRegex(Exception, "constraint"):
            self.engine.generate([5, 6, 7], 4, stop_tokens=[], sampling=GREEDY,
                                 constraint={"type": "tokens", "tokens": [9]})
        with self.assertRaisesRegex(Exception, "admission"):
            self.load(admission="replay")


# A release's own spelling of the checkpoint (other prefixes for the two readings, its layers numbered from 1, other
# part names), and the names rules a layout serving it would carry to map it back (the test's layout: Respelled).
RELEASE_SPELLING = [["^model\\.decoder\\.layers\\.(\\d+)\\.", "denoiser.block.\\1.", 1], ["^model\\.decoder\\.", "denoiser."],
                    ["^model\\.encoder\\.language_model\\.layers\\.(\\d+)\\.", "context.block.\\1.", 1],
                    ["\\.self_attn\\.", ".attention."], ["\\.router\\.", ".gating."], ["\\.experts\\.", ".moe."],
                    ["_feedforward_layernorm", "_ffw_norm"], ["\\.layer_scalar$", ".output_scale"],
                    ["\\.self_conditioning\\.", ".feedback."]]
RELEASE_NAMES = [["\\.feedback\\.", ".self_conditioning."], ["\\.output_scale$", ".layer_scalar"],
                 ["_ffw_norm", "_feedforward_layernorm"], ["\\.moe\\.", ".experts."], ["\\.gating\\.", ".router."],
                 ["\\.attention\\.", ".self_attn."],
                 ["^context\\.block\\.(\\d+)\\.", "model.encoder.language_model.layers.\\1.", -1],
                 ["^denoiser\\.block\\.(\\d+)\\.", "model.decoder.layers.\\1.", -1],
                 ["^denoiser\\.", "model.decoder."]]


@unittest.skipIf(torch is None, "torch")
class RespelledCanvasTests(t.Respelled, CanvasTests):
    """The DiffusionGemma checkpoint under a release's own tensor names (RELEASE_SPELLING), which names rules map back
    (RELEASE_NAMES): every technique reads its tensors through the layout, so the engine keeps the reference. Its
    config.json states the full layers' heads as the released one does, by keys of their own (transformers saves them
    layer by layer, per_layer_config)."""
    spelling, names = RELEASE_SPELLING, RELEASE_NAMES

    @classmethod
    def checkpoint(cls, root):
        path = super().checkpoint(root)
        if path is not None:
            file = path / "config.json"
            config = json.loads(file.read_text(encoding="utf-8"))
            text = config["text_config"]
            (full,) = {tuple(sorted(layer.items())) for layer in text.pop("per_layer_config").values()}
            full = dict(full)
            text.update(global_head_dim=full["head_dim"], num_global_key_value_heads=full["num_key_value_heads"])
            file.write_text(json.dumps(config), encoding="utf-8")
        return path


if __name__ == "__main__":
    unittest.main()
