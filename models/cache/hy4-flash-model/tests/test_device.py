"""hy4-flash-model as a whole engine (crit_models.testing): small random Hy4.1-flash checkpoints against transformers'
log-probabilities and greedy choices of the same checkpoint (transformers' hy_v4_flash, eager attention). The
checkpoints have every part of the release's decoder: indexed layers over groups of four positions and sliding layers
with more heads, attention sinks and output gates, four streams that keep themselves, a dense MLP then clamped experts
of a latent width with a shared expert, and the n-gram memory at two layers; and a small image encoder, which the engine
leaves unread."""
import json
from pathlib import Path
import re
import types
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY

# config.json's text section under the release's own keys
HY4 = dict(model_type="hy_v4_flash", vocab_size=256, hidden_size=128, intermediate_size=192, moe_intermediate_size=64,
           routed_expert_hidden_size=96, num_hidden_layers=5, first_k_dense_replace=1, num_attention_heads=4,
           num_key_value_heads=4, swa_num_attention_heads=8, q_lora_rank=64, kv_lora_rank=64, qk_nope_head_dim=32,
           qk_rope_head_dim=16, v_head_dim=32, head_dim=16, sliding_window=24, n_routed_experts=8, n_shared_experts=1,
           num_experts_per_tok=2, routed_scaling_factor=2.5, norm_topk_prob=True, n_group=1, topk_group=1,
           swiglu_limit=1.0, hidden_act="silu", rms_norm_eps=1e-5, max_position_embeddings=4096, pad_token_id=0,
           bos_token_id=1, eos_token_id=2, tie_word_embeddings=False, attention_bias=False,
           layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention",
                        "sliding_attention", "deepseek_sparse_attention"],
           mlp_layer_types=["dense", "sparse", "sparse", "sparse", "sparse"], indexer_types=["full"] * 5,
           index_head_dim=64, index_n_heads=16, compressed_indexer_compress_ratio=4,
           hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0,
           rope_parameters={"deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 1e7,
                                                          "mrope_section": [4, 2, 2]},
                            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4,
                                                  "mrope_section": [4, 2, 2]}},
           engram_layer_ids=[2, 4], engram_max_ngram_size=3, engram_n_head_per_ngram=2, engram_n_embed_per_ngram=64,
           engram_layer_head_vocab_sizes={"2": [[101, 103], [107, 109]], "4": [[113, 127], [131, 137]]},
           engram_pad_id=0, engram_seed=0)
VISION = dict(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=1, out_hidden_size=128)
WORDS = 250   # the ids the normalized vocabulary's map covers: the last six read as the pad id


class Hy4Tests(t.Layout):
    """The release's names and layout at a small size, its BF16 weights computed by transformers in FP32. The indexer's
    budget is past the engine's context here, so its layers read every position (SparseHy4Tests picks)."""
    plugin = HERE
    library = t.BASE + ["topk-router", "experts-reference", "expert-tensors"]
    use = {**t.USE, **t.MOE}
    plugin_options = {"topk-router": {"scoring": "sigmoid", "score_before_selection": True, "renormalize": True,
                                      "scaling": 2.5}}
    reference_fp32 = on_average = sharp_routes = True
    budget = 8192
    flips = 0.06   # a route or a pick within BF16's rounding

    @classmethod
    def checkpoint(cls, root):
        text = {**HY4, "index_topk": cls.budget}
        try:
            from transformers import HYV4FlashConfig, HYV4FlashForConditionalGeneration
        except ImportError:
            return None
        special = dict(image_token_id=251, video_token_id=252, vision_start_token_id=253, vision_end_token_id=254)
        config = HYV4FlashConfig(text_config={**{k: v for k, v in text.items() if k != "model_type"},
                                              "engram_lookup_table_size": WORDS}, vision_config=VISION, **special)
        config._attn_implementation = "eager"
        model = HYV4FlashForConditionalGeneration(config)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if re.search(r"(norm|norms\.\d+|norm_key\.\d|norm_query\.\d)\.weight$", name):
                    parameter.copy_(1.0 + torch.randn_like(parameter) * 0.1)
                if "_hc." in name or ".hc_head." in name:
                    parameter.normal_(0.0, 0.1 if name.endswith("fn") else 0.5)
                if name.endswith(("sinks", "position_bias", "e_score_correction_bias")):
                    parameter.normal_(0.0, 0.5)
                if name.endswith("key_compressor.gate_proj.weight"):
                    parameter.normal_(0.0, 0.3)
                if name.endswith("multi_head_embedding.embedding.weight"):
                    parameter.normal_(0.0, 1.0)
                if "unified_pre_gamma" in name or "unified_per_hc_scales" in name:
                    parameter.normal_(0.0, 0.3)
                if name.endswith("selector.weights_proj.weight"):
                    parameter.abs_()
                if ".engram_layer." in name and name.endswith(".bias"):
                    parameter.normal_(0.0, 0.1)
            words = torch.randperm(WORDS)   # every layer's map; its largest value, WORDS - 1, gives the multipliers
            for name, buffer in model.named_buffers():
                if name.endswith("lookup_table"):
                    buffer.copy_(words.to(buffer.dtype))
                if name.endswith("e_score_correction_bias"):
                    buffer.normal_(0.0, 0.5)
        path = cls.save(model, root)
        (path / "config.json").write_text(json.dumps({
            "architectures": ["HYV4FlashForConditionalGeneration"], "model_type": "hy_v4_flash", **special,
            "text_config": text, "vision_config": {**VISION, "model_type": "hy_v4_flash"}}), encoding="utf-8")
        return path

    def test_the_layout_composes_the_release_s_blocks(self):
        model = self.engine.model
        self.assertEqual((model.residual.count, model.residual.join), (4, "independent"))
        self.assertIsNotNone(model.residual.last)
        self.assertEqual([type(layer.mixer).__name__ for layer in model.decoder],
                         ["IndexedLatentAttention", "IndexedLatentAttention", "LatentAttention", "LatentAttention",
                          "IndexedLatentAttention"])
        self.assertEqual([layer.mixer.heads for layer in model.decoder], [4, 4, 8, 8, 4])
        self.assertEqual([len(layer.before) for layer in model.decoder], [0, 1, 0, 1, 0])
        self.assertEqual(model.decoder[0].mixer.sparse, model.kv_tokens // 4 > self.budget // 4)
        self.assertEqual("index" in model.pools, model.decoder[0].mixer.sparse)

    def test_a_prompt_in_chunks_scores_what_the_reference_does(self):
        # A chunk reads the earlier chunks' latents, window and ids (and, past the indexer's budget, the groups' keys of
        # its earlier positions). A prompt row is repeatable here, not exact: chunks of another size round apart.
        chunked = self.load(prefill_chunk=16)
        self.assertScores(chunked, self.prompts(1, 90)[0])
        chunked.close()
        self.engines.remove(chunked)

    def test_pad_tokens_and_ids_past_the_map_read_what_the_reference_reads(self):
        ids = self.prompts(1, 30)[0]
        ids[4], ids[11], ids[12] = 0, 255, 250   # the pad id, and two the vocabulary's map does not cover
        self.assertScores(self.engine, ids)


class SparseHy4Tests(Hy4Tests):
    """The indexer's budget at 32 positions, eight groups of which a token's own is one: prompts past it read the groups
    the indexer picks, whose keys are written as they complete. A pick flips where two groups' scores are within
    rounding, so the picks are checked on their own too."""
    budget = 32
    mean_limit = 0.4
    flips = 0.1

    def test_the_indexer_picks_transformers_groups(self):
        model, reference = self.engine.model, self.reference
        mixer = model.decoder[0].mixer   # its inputs are transformers' own up to BF16 rounding
        picks, theirs = [], []
        select = type(mixer)._select

        def recorded(own, q, ctx, weights=None):
            out = select(own, q, ctx, weights)
            if own is mixer:
                picks.extend(zip(ctx.positions.tolist(), out.tolist()))
            return out
        hook = reference.model.language_model.layers[0].self_attn.indexer.register_forward_hook(
            lambda module, args, out: theirs.append(out))
        type(mixer)._select = recorded
        try:
            (ids,) = self.prompts(1, 150)
            self.engine.score(ids, 1, "prefill", top_k=1)
            self.logits(ids)
        finally:
            type(mixer)._select = select
            hook.remove()
        self.assertEqual(sorted(p for p, _ in picks), list(range(len(picks))))
        rows = theirs[-1].reshape(-1, len(ids), theirs[-1].shape[-1])[0].tolist()
        differ = [p for p, own in picks if sorted(b for b in own if b >= 0)
                  != sorted({i // 4 for i in rows[p] if 0 <= i <= p})]
        self.assertLessEqual(len(differ), 6, differ)
        self.assertTrue(all(p // 4 in own for p, own in picks))


# Another spelling of the checkpoint (a decoder prefix of its own, its layers numbered from 1, other mixer and MLP part
# names), and the names rules a layout serving it would carry to map it back (the test's layout: Respelled).
OTHER_SPELLING = [["^model\\.layers\\.(\\d+)\\.", "transformer.h.\\1.", 1], ["^model\\.", "transformer."],
                  ["^lm_head\\.", "transformer.out."], ["\\.self_attn\\.", ".mixer."], ["\\.mlp\\.", ".ffn."]]
OTHER_NAMES = [["\\.ffn\\.", ".mlp."], ["\\.mixer\\.", ".self_attn."], ["^transformer\\.out\\.", "lm_head."],
               ["^transformer\\.h\\.(\\d+)\\.", "model.layers.\\1.", -1], ["^transformer\\.", "model."]]


class RespelledHy4Tests(t.Respelled, Hy4Tests):
    """The checkpoint under other tensor names (OTHER_SPELLING), which names rules map back (OTHER_NAMES) ahead of the
    layout's own."""
    spelling, names = OTHER_SPELLING, OTHER_NAMES


def canonical(name, rules):
    """A tensor's name as the plugin's blocks read it, from the release's or transformers' own (the reference's
    parameters)."""
    name = name.replace("model.language_model.", "model.")
    for own, read in ((".attn_hc.", ".hc_attn_"), (".ffn_hc.", ".hc_ffn_"), (".hc_head.hc_head_", ".hc_head_"), (".hc_head.hc_", ".hc_head_"),
                      (".mlp.post_experts_norm.", ".post_mlp_layernorm."), (".selector.weights_proj.", ".weights_proj.")):
        name = name.replace(own, read)
    for pattern, replacement in rules:
        name = pattern.sub(replacement, name)
    return name


class GgufHy4Tests(t.GgufEngines, Hy4Tests):
    """The checkpoint written as GGUF (architecture hy_v4_flash), as the release's GGUFs are: one n-gram table for every
    layer with the hashes' numbers in the metadata, the memory's projections joined and each key norm multiplied into its
    query norm, kv_b_proj split into its key and value halves a head."""
    arch = "hy_v4_flash"
    library = Hy4Tests.library + ["gguf-projections"]
    use = {**Hy4Tests.use, "projections": "gguf-projections"}
    dense = ("norm_key_query.weight", "stream_scales.weight", "lookup_norms.weight", "position_bias", "_fn",
             "mlp.gate.weight", "indexer.weights_proj.weight", "key_compressor.gate_proj.weight",
             "key_compressor.value_proj.weight", "engram.embedding.weight")

    @classmethod
    def checkpoint(cls, root):
        from crit_models.testing import gguf_checkpoint as fixture
        from safetensors.torch import load_file, save_file
        path = Hy4Tests.checkpoint.__func__(cls, root)
        if path is None:
            return None
        layout = json.loads((HERE / "layout.json").read_text(encoding="utf-8"))
        rules = [(re.compile(a), b) for a, b in layout["names"]]
        tensors = {}
        for file in sorted(path.glob("*.safetensors")):
            tensors.update({canonical(n, rules): w for n, w in load_file(str(file)).items()
                            if not re.match(r"(model\.)?(vit|visual)\.", n)})
        joined = cls.joined(tensors)
        folder = root / "joined"
        folder.mkdir()
        save_file(joined, str(folder / "model.safetensors"))
        (folder / "config.json").write_text((path / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
        gguf, values = fixture.write_gguf(folder, root / "gguf", cls.arch, dense=cls.dense, layout=layout)
        names = {canonical(n, rules): n for n, _ in cls.reference.named_parameters()}
        stored = {}
        for name, value in values.items():
            base, _, rest = name.partition(":")
            if ".engram_layer.key_value." in base:   # its rows: every stream's key projection, then the value's
                at, width = base.split("key_value.")[0], HY4["hidden_size"]
                for i, part in enumerate([f"key_projs.{s}" for s in range(4)] + ["value_proj"]):
                    stored[names[f"{at}{part}.weight"]] = value[i * width:(i + 1) * width]
            else:
                stored[names[base] + (":" + rest if rest else "")] = value
        fixture.stored_reference(cls.reference, stored)
        cls.model = gguf.parent
        return cls.model

    @staticmethod
    def joined(tensors):
        """The release's tensors with the n-gram memory's as its converter joins them."""
        import numpy as np
        out = {n: w.contiguous() for n, w in tensors.items() if ".engram_layer." not in n}
        tables, factors, sizes, offsets, start = [], [], [], [], 0
        for layer in HY4["engram_layer_ids"]:
            at = f"model.layers.{layer - 1}.engram_layer."
            each = lambda name, n: torch.stack([tensors[at + name.format(i)].float() for i in range(n)])  # noqa: E731
            names = [f"{at}key_projs.{s}" for s in range(4)] + [at + "value_proj"]
            out[at + "key_value.weight"] = torch.cat([tensors[n + ".weight"] for n in names]).contiguous()
            out[at + "key_value.bias"] = torch.stack([tensors[n + ".bias"] for n in names])
            out[at + "norm_key_query.weight"] = each("norm_key.{}.weight", 4) * each("norm_query.{}.weight", 4)
            out[at + "stream_scales.weight"] = each("unified_per_hc_scales.{}", 4)
            out[at + "lookup_norms.weight"] = each("lookup_per_head_norms.{}.weight", 4)
            out[at + "unified_pre_gamma"] = tensors[at + "unified_pre_gamma"].clone()
            words = tensors[at + "lookup_table"].long()
            bound = np.iinfo(np.int64).max // (int(words.max()) + 1) // 2
            factors += (np.random.default_rng(10007 * layer).integers(0, bound, size=3) * 2 + 1).tolist()
            for size in (n for order in HY4["engram_layer_head_vocab_sizes"][str(layer)] for n in order):
                sizes.append(size)
                offsets.append(start)
                start += size
            tables.append(tensors[at + "multi_head_embedding.embedding.weight"])
            out["model.engram.token_map"] = words
        out["model.engram.embedding.weight"] = torch.cat(tables).contiguous()
        for name, found in (("layer_multipliers", factors), ("head_vocab_sizes", sizes), ("head_offsets", offsets)):
            out["model.engram." + name] = torch.tensor(found, dtype=torch.int64)
        return out

    def test_a_decode_step_reads_every_layers_rows_at_once(self):
        first, second = (self.engine.model.decoder[i].before[0] for i in (1, 3))
        self.assertIs(first.table, second.table)
        lookups, lookup = [], first.table.lookup
        windows = torch.randint(1, 200, (1, self.engine.model.window_tokens), device=first.vocabulary.device)
        first.table.lookup = lambda ids: lookups.append(len(ids)) or lookup(ids)
        try:
            rows = {}
            for prompt in (False, True):   # a prompt chunk's layers read their own rows
                step = types.SimpleNamespace(windows=windows, shared={}, prompt=prompt)
                rows[prompt] = [memory.embedded(step).clone() for memory in (first, second)]
        finally:
            del first.table.lookup
        self.assertEqual(lookups, [2 * first.heads, first.heads, first.heads])
        for ahead, own in zip(rows[False], rows[True]):
            self.assertTrue(torch.equal(ahead, own))


if __name__ == "__main__":
    unittest.main()
