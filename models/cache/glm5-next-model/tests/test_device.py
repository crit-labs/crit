"""glm5-next-model as a whole engine (crit_models.testing): small random GLM-5.3-Flash checkpoints against
transformers' log-probabilities and greedy choices of the same checkpoint (transformers' glm5_next_text, eager
attention). The checkpoints have every part the release ships but its MTP layer (which the engine does not read yet):
KDA layers with a lower-bounded decay a channel, latent attention without positions whose indexer pools four
positions, dense clamped MLPs then routed clamped experts with a shared expert, four hyper-connected streams."""
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY


GLM5 = dict(vocab_size=256, hidden_size=128, intermediate_size=192, moe_intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1, n_routed_experts=8,
            num_experts_per_tok=2, routed_scaling_factor=2.5, kv_lora_rank=64, q_lora_rank=48, qk_rope_head_dim=0,
            v_head_dim=32, qk_nope_head_dim=32, n_group=1, topk_group=1, norm_topk_prob=True,
            max_position_embeddings=4096, rms_norm_eps=1e-5, pad_token_id=0, eos_token_id=2, tie_word_embeddings=False,
            layer_types=["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"], indexer_types=["full", "full", "full", "full"],
            index_head_dim=64, index_n_heads=2, index_kpool=4, index_kpool_always_select_tail=True,
            swiglu_limit=7.0, linear_head_dim=32, linear_num_heads=4, linear_conv_kernel_dim=4,
            linear_lower_bound=-5.0, hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20, first_k_dense_replace=1)


def causal_lm(config):
    """transformers' glm5_next_text decoder (Glm5NextTextModel) with an output head: transformers has no causal-LM class
    of the text model alone, which the release's language model is (its MTP layer aside)."""
    from transformers.modeling_outputs import CausalLMOutput
    from transformers.models.glm5_next import modeling_glm5_next as glm

    class Glm5NextTextForCausalLM(glm.Glm5NextPreTrainedModel):
        config_class = type(config)

        def __init__(self, config):
            super().__init__(config)
            self.model = glm.Glm5NextTextModel(config)
            self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.post_init()

        def forward(self, input_ids=None, **kwargs):
            return CausalLMOutput(logits=self.lm_head(self.model(input_ids=input_ids, **kwargs).last_hidden_state))
    return Glm5NextTextForCausalLM(config)


class Glm5Tests(t.Layout):
    """The release's layout at a small size, its BF16 weights computed by transformers in FP32. The indexer's budget
    (index_topk) is past the engine's context here, so its attention reads every position (SparseGlm5Tests picks)."""
    plugin = HERE
    library = t.BASE + ["recurrent-state-recovery", "topk-router", "experts-reference", "expert-tensors"]
    use = {**t.USE, **t.MOE, "recurrence": "recurrent-state-recovery"}
    plugin_options = {"topk-router": {"scoring": "sigmoid", "score_before_selection": True, "renormalize": True,
                                      "scaling": 2.5}}
    reference_fp32 = on_average = sharp_routes = True
    budget = 8192
    index_heads = 2
    # A route may flip where two experts' choice scores are within BF16's rounding: on an RTX 5090 two of the 36
    # greedy tokens took another expert, where transformers' FP32 margin between the 2nd and 3rd choice was 1.4e-3 and
    # 1.6e-4 (the smallest of their texts), and moved their logits by up to 5 nats; the CPU's rounding flips none.
    flips = 0.06

    @classmethod
    def checkpoint(cls, root):
        try:
            config = transformers.AutoConfig.for_model("glm5_next_text", **{**GLM5, "index_topk": cls.budget,
                                                                            "index_n_heads": cls.index_heads})
        except (KeyError, ValueError):
            return None
        config._attn_implementation = "eager"
        model = causal_lm(config)
        with torch.no_grad():
            for name, parameter in [*model.named_parameters(), *model.named_buffers()]:
                if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                    parameter.copy_(1.0 + torch.randn_like(parameter) * 0.1)
                if name.endswith("A_log"):
                    parameter.copy_(torch.empty_like(parameter).uniform_(0.05, 1.0).log())
                if name.endswith("dt_bias"):
                    parameter.normal_(0.0, 0.5)
                if "_hc." in name:
                    parameter.normal_(0.0, 0.1 if name.endswith(".fn") else 0.5)
                if "index_kpool_compress" in name or name.endswith("k_norm.bias"):
                    parameter.normal_(0.0, 0.5)
                if name.endswith("e_score_correction_bias"):
                    # the sharpened router (sharp_routes) saturates the sigmoid scores, where two experts tie within
                    # BF16's step: the selection's bias keeps them apart
                    parameter.normal_(0.0, 0.5)
                if name.endswith("indexer.weights_proj.weight"):
                    parameter.abs_()
        path = cls.save(model, root)
        cls.draft_layer(path, config)
        return path

    @classmethod
    def draft_layer(cls, path, config):
        """An MTP layer in the release's layout (transformers runs none for this architecture): its decoder layer a
        copy of the last (indexed attention, routed experts) without its hyper-connections, its input map and norms
        random."""
        from safetensors.torch import load_file, save_file
        (shard,) = sorted(path.glob("*.safetensors"))
        tensors = load_file(str(shard))
        g = torch.Generator().manual_seed(3)
        last, hidden = config.num_hidden_layers - 1, config.hidden_size
        for name in [n for n in tensors if n.startswith(f"model.layers.{last}.") and ".hc_" not in n]:
            tensors["mtp.layers.0." + name[len(f"model.layers.{last}."):]] = tensors[name].clone()
        tensors["mtp.eh_proj.weight"] = (torch.randn(hidden, 2 * hidden, generator=g) * 0.05).to(torch.bfloat16)
        for name in ("enorm", "hnorm", "shared_head.norm"):
            tensors[f"mtp.{name}.weight"] = (1.0 + torch.randn(hidden, generator=g) * 0.1).to(torch.bfloat16)
        save_file(tensors, str(shard), metadata={"format": "pt"})

    def test_the_layout_composes_kda_latent_attention_and_hyper_streams(self):
        model = self.engine.model
        self.assertEqual(model.residual.count, 4)
        self.assertEqual([type(layer.mixer).__name__ for layer in model.decoder],
                         ["KimiDelta", "LatentIndexed", "KimiDelta", "LatentIndexed"])
        mixer = model.decoder[1].mixer
        self.assertEqual((mixer.block, mixer.top), (4, self.budget // 4))
        self.assertEqual(mixer.sparse, model.kv_tokens // 4 > self.budget // 4)
        self.assertEqual("index" in model.pools, mixer.sparse)
        self.assertTrue(model.recurrence.decay_keys)

    def test_drafting_from_the_mtp_layer_decodes_what_plain_decoding_does(self):
        # The draft layer (latent attention over its own pool, the routed experts, eh_proj from the next token's
        # embedding and the target's row) proposes tokens the target verifies: greedy replies are the plain engine's,
        # short and past the indexer's budget (a random draft layer's drafts are rarely accepted: the replies, not
        # the acceptance, are checked here).
        drafting = self.load({"drafter": "greedy-head-drafter"}, mtp=True)
        self.assertIsNotNone(drafting.model.mtp_layer)
        self.assertEqual(drafting.model.pools["mtp"].kv_heads, 1)   # the latent's one head, as the target's
        for prompt in [*self.prompts(2, 9), *self.prompts(1, 60)]:
            expected, _ = self.engine.generate(prompt, 12, stop_tokens=[], sampling=GREEDY)
            found, _ = drafting.generate(prompt, 12, stop_tokens=[], sampling=GREEDY)
            self.assertEqual(found, expected, len(prompt))
        drafting.close()
        self.engines.remove(drafting)

    def test_a_prompt_in_chunks_decodes_as_whole(self):
        # A chunk reads the earlier chunks' latents, recurrent state and streams (and, past the indexer's budget, the
        # pools' keys of its earlier positions): chunks of 16 tokens decode what chunks of 64 decode.
        (prompt,) = self.prompts(1, 90)
        expected, _ = self.engine.generate(prompt, 10, stop_tokens=[], sampling=GREEDY)
        chunked = self.load(prefill_chunk=16)
        found, _ = chunked.generate(prompt, 10, stop_tokens=[], sampling=GREEDY)
        self.assertEqual(found, expected)
        chunked.close()
        self.engines.remove(chunked)



class SparseGlm5Tests(Glm5Tests):
    """The indexer's budget at 16 positions (four pools of four): prompts past it read the pools the indexer picks,
    the pooled keys written as their pools complete. A pool's score is a positive mix of its heads' ReLUs: with 16
    heads hardly any pool scores 0 with all of them, where transformers' torch.topk would break the tie its own way.
    A pick still flips where two pools' scores are within rounding, and this small model's later positions follow
    their picks closely: transformers' own BF16 pass lands 0.38 on average from its FP32 scores over the 150 tokens,
    and flips 4 positions' picks, so the scores and greedy choices here are held to what that rounding allows
    (mean_limit, and a choice in twelve that a flipped pick may change: flips), and the picks are checked on their own
    (test_the_indexer_picks_transformers_pools)."""
    budget = 16
    index_heads = 16
    mean_limit = 0.6
    flips = 0.1   # the CPU's rounding misses up to 11 positions of 150, an RTX 5090's BF16 kernels 13

    def test_the_indexer_picks_transformers_pools(self):
        # The first indexed layer reads transformers' own inputs up to BF16 rounding (a dense layer before it): its
        # picks at every position of a 150-token prompt, as pools, are transformers' but for near-ties (a few in a
        # hundred, as many as transformers' BF16 pass flips).
        model, reference = self.engine.model, self.reference
        mixer = model.decoder[1].mixer
        picks, theirs = [], []
        select = type(mixer)._select

        def recorded(own, q, ctx, weights=None):
            out = select(own, q, ctx, weights)
            if own is mixer:
                picks.extend(zip(ctx.positions.tolist(), out.tolist()))
            return out
        hook = reference.model.layers[1].self_attn.indexer.register_forward_hook(
            lambda module, args, out: theirs.append(out[0].tolist()))
        type(mixer)._select = recorded
        try:
            (ids,) = self.prompts(1, 150)
            self.engine.score(ids, 1, "prefill", top_k=1)
            self.logits(ids)
        finally:
            type(mixer)._select = select
            hook.remove()
        self.assertEqual(sorted(p for p, _ in picks), list(range(len(picks))))
        differ = [p for p, own in picks if sorted(b for b in own if b >= 0)
                  != sorted({i // 4 for i in theirs[-1][p] if i >= 0})]
        self.assertLessEqual(len(differ), 6, differ)


class GgufGlm5Tests(t.GgufEngines, Glm5Tests):
    """The checkpoint written as GGUF (architecture glm5-next, as GLM-5.3-Flash's GGUFs are): the hyper-connections
    renamed, the KDA parts under ssm_ names with A_log stored -exp(A_log), the latent's kv_b_proj split into its key
    and value halves a head, the indexer renamed, served through gguf-projections."""
    arch = "glm5-next"
    library = Glm5Tests.library + ["gguf-projections"]
    use = {**Glm5Tests.use, "projections": "gguf-projections"}



# A release's own spelling of the checkpoint (another decoder prefix, its layers numbered from 1, other mixer and MLP
# part names), and the names rules a layout serving it would carry to map it back (the test's layout: Respelled).
RELEASE_SPELLING = [["^model\\.layers\\.(\\d+)\\.", "transformer.h.\\1.", 1], ["^model\\.", "transformer."],
                    ["^lm_head\\.", "transformer.out."], ["\\.self_attn\\.", ".mixer."], ["\\.mlp\\.", ".ffn."]]
RELEASE_NAMES = [["\\.ffn\\.", ".mlp."], ["\\.mixer\\.", ".self_attn."], ["^transformer\\.out\\.", "lm_head."],
                 ["^transformer\\.h\\.(\\d+)\\.", "model.layers.\\1.", -1], ["^transformer\\.", "model."]]


class RespelledGlm5Tests(t.Respelled, Glm5Tests):
    """The checkpoint under a release's own tensor names (RELEASE_SPELLING), which names rules map back
    (RELEASE_NAMES): every technique reads its tensors through the layout, so the engine keeps the reference."""
    spelling, names = RELEASE_SPELLING, RELEASE_NAMES


if __name__ == "__main__":
    unittest.main()
