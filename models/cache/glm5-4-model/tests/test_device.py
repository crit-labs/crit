"""glm5-4-model as whole engines (crit_models.testing): a small GLM-5.4 checkpoint against the log-probabilities and
greedy choices of the release's rule over transformers' decoder layers."""
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers = t.torch, t.transformers


CONFIG = dict(vocab_size=256, hidden_size=128, intermediate_size=192, moe_intermediate_size=64, num_hidden_layers=5,
              num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1, n_routed_experts=8,
              num_experts_per_tok=2, routed_scaling_factor=2.5, kv_lora_rank=32, q_lora_rank=40, qk_rope_head_dim=16,
              v_head_dim=32, qk_nope_head_dim=32, n_group=1, topk_group=1, norm_topk_prob=True,
              max_position_embeddings=4096, rms_norm_eps=1e-5, pad_token_id=0, eos_token_id=2,
              tie_word_embeddings=False, first_k_dense_replace=1, index_head_dim=32,
              indexer_types=["full", "shared", "full", "shared", "shared"], rope_interleave=True,
              loop_prelude_layers=1, loop_layers=3, loop_cycles=2, loop_coda_layers=1, loop_swa_window=12)


def damped_cycles(model, x, layer):
    """The layers before the loop, its cycles, the layers after it. A layer with an indexer picks its positions, the
    others read the last picks; a later cycle's layers read what their first cycle kept, at the first cycle's picks,
    and their own last positions, all in one softmax; every cycle is damped by its gate."""
    F, config, length = torch.nn.functional, model.config, x.shape[1]
    at = torch.arange(length, device=x.device)[None]
    cos, sin = (v[..., : v.shape[-1] // 2] for v in model.rotary_emb(x, at))
    rope = config.qk_rope_head_dim
    causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
    window = causal & ~causal.tril(-config.loop_swa_window)

    def turned(v):   # [heads or 1][tokens][dim], the first values in adjacent pairs
        a, b = v[..., 0:rope:2], v[..., 1:rope:2]
        return torch.cat([a * cos - b * sin, b * cos + a * sin, v[..., rope:]], dim=-1)

    def picks(own, h, low):
        index = own.indexer
        q = turned(index.wq_b(low).view(length, index.n_heads, index.head_dim).transpose(0, 1))
        k = turned(index.k_norm(index.wk(h)))[0]
        scores = torch.relu(torch.einsum("htd,nd->thn", q.float(), k.float()) * index.head_dim ** -0.5)
        total = torch.einsum("th,thn->tn", index.weights_proj(h)[0].float() * index.n_heads ** -0.5, scores)
        best = total.masked_fill(~causal, float("-inf")).topk(min(config.index_topk, length), dim=-1).indices
        return causal & torch.zeros_like(causal).scatter(-1, best, True)

    def attention(own, h, seen, first):
        low = own.q_a_layernorm(own.q_a_proj(h))
        q = own.q_b_proj(low).view(length, own.num_heads, own.qk_head_dim).transpose(0, 1)
        plain, rotary = q.split([own.qk_nope_head_dim, rope], dim=-1)
        latent, key = own.kv_a_proj_with_mqa(h).split([own.kv_lora_rank, rope], dim=-1)
        kept = (own.kv_a_layernorm(latent), turned(key))
        if first is None and own.indexer is not None:
            seen = picks(own, h, low)
            own.picked = seen.cpu()   # on the host: an engine's close counts what the device holds since its load

        def bank(latent, key):
            up = own.kv_b_proj(latent).view(length, own.num_heads, -1).transpose(0, 1)
            k, v = up.split([own.qk_nope_head_dim, own.v_head_dim], dim=-1)
            return torch.cat([k, key.expand(own.num_heads, -1, -1)], dim=-1), v
        banks, masks = ([bank(*kept)], [seen]) if first is None else ([bank(*first), bank(*kept)], [seen, window])
        k, v = (torch.cat([b[part] for b in banks], dim=1) for part in (0, 1))
        s = torch.cat([plain, turned(rotary)], dim=-1) @ k.transpose(1, 2) * own.scaling
        p = F.softmax(s.masked_fill(~torch.cat(masks, dim=-1), float("-inf")), dim=-1, dtype=torch.float32).to(v.dtype)
        return own.o_proj((p @ v).transpose(0, 1).reshape(1, length, -1)), seen, kept

    def run(block, x, seen, first=None):
        found, seen, kept = attention(block.self_attn, block.input_layernorm(x), seen, first)
        x = x + found
        return x + block.mlp(block.post_attention_layernorm(x)), seen, kept
    start, stop, seen = config.loop_prelude_layers, config.loop_prelude_layers + config.loop_layers, None
    for block in model.layers[:start]:
        x, seen, _ = run(block, x, seen)
    firsts = []
    for cycle in range(config.loop_cycles):
        before = x
        share = torch.sigmoid(model.loop_damp_gates[cycle](F.rms_norm(before, before.shape[-1:])))
        for i, block in enumerate(model.layers[start:stop]):
            if cycle:
                x, _, _ = run(block, x, *firsts[i])
            else:
                x, seen, kept = run(block, x, seen)
                firsts.append((seen, kept))
        x = before + share * (x - before)
    for block in model.layers[stop:]:
        x, seen, _ = run(block, x, seen)
    return model.norm(x)


@unittest.skipIf(torch is None, "torch")
class DampedTests(t.Layout):
    """A layer before the loop, three run twice, one after it; the budget past the context, so a first pass reads
    every position (PickedTests picks)."""
    plugin = HERE
    library = t.BASE + ["topk-router", "experts-reference", "expert-tensors"]
    use = {**t.USE, **t.MOE}
    plugin_options = {"topk-router": {"scoring": "sigmoid", "score_before_selection": True, "renormalize": True,
                                      "scaling": 2.5}}
    reference_fp32 = on_average = sharp_routes = True
    flips = 0.06   # a route flips where two experts score within BF16's rounding, over eight layer applications
    budget, index_heads = 8192, 2

    @classmethod
    def checkpoint(cls, root):
        if not hasattr(transformers, "GlmMoeDsaForCausalLM"):
            return None
        model = t.looped("GlmMoeDsa", "glm_loop_text", damped_cycles, **CONFIG, index_topk=cls.budget,
                         index_n_heads=cls.index_heads)
        model.model.loop_damp_gates = torch.nn.ModuleList(torch.nn.Linear(128, 1) for _ in range(2))
        with torch.no_grad():
            for block in model.model.layers:
                if block.self_attn.indexer is not None:   # the release keeps the head weights beside the indexer's own
                    index = block.self_attn.indexer
                    if hasattr(index, "selector"):   # a transformers that keeps them in a module of their own
                        index.weights_proj = index.selector.weights_proj
                        del index.selector
                    index.weights_proj.weight.abs_()
                    index.k_norm.bias.normal_(0.0, 0.5)
            for gate in model.model.loop_damp_gates:
                gate.weight.normal_(0.0, 0.05)
                gate.bias.normal_(0.0, 0.5)
            for name, buffer in model.named_buffers():
                if name.endswith("e_score_correction_bias"):
                    buffer.normal_(0.0, 0.5)
        return cls.save(model, root)

    def test_later_passes_read_the_first_ones_rows_and_picks(self):
        model = self.engine.model
        self.assertEqual(model.sources, (0, 1, 2, 3, 1, 2, 3, 4))
        self.assertEqual(sorted(model.pools["latent"].layers), [0, 1, 2, 3, 7])
        self.assertEqual(sorted(model.pools[("latent", 12)].layers), [4, 5, 6])
        self.assertEqual([layer.mixer.first for layer in model.decoder], [0, 1, 2, 3, 1, 2, 3, 7])
        self.assertEqual([(pool.value_dim, pool.sliding) for pool in (model.pools["latent"], model.pools[("latent", 12)])],
                         [(0, 0), (0, 12)])   # a row a position, no values beside it
        sparse = model.kv_tokens > self.budget
        self.assertEqual(sorted(model.pools["index"].layers) if "index" in model.pools else None,
                         [0, 2] if sparse else None)
        if sparse:
            self.assertEqual([layer.mixer.picker for layer in model.decoder], [0, 0, 2, 2, 0, 2, 2, 2])
            self.assertEqual([model.decoder[i].mixer.until for i in (0, 2)], [4, 7])
            self.assertEqual(model.left_bytes, 2 * 4 * (self.budget + 1))


@unittest.skipIf(torch is None, "torch")
class PickedTests(DampedTests):
    """The budget at 16 positions: a token past them reads what its indexer picks. With 16 index heads hardly any
    position scores 0 with all of them, where torch.topk breaks the tie its own way."""
    budget, index_heads = 16, 16
    mean_limit = 0.6   # a pick flips where two positions score within rounding (glm5-next-model's tests say more)
    flips = 0.1   # transformers' modules in BF16 land 0.43 on average from their FP32 scores here, this engine 0.50

    def test_the_first_indexer_picks_the_references_positions(self):
        # Layer 0 reads the reference's own inputs up to BF16 rounding: its picks at each position of a 150-token
        # prompt are the reference's but for near-ties, a position or two of the 16 in a few tokens' lists.
        mixer = self.engine.model.decoder[0].mixer
        found, select = {}, type(mixer)._select

        def recorded(own, q, ctx, weights=None):
            out = select(own, q, ctx, weights)
            if own is mixer:
                found.update(zip(ctx.positions.tolist(), out.tolist()))
            return out
        type(mixer)._select = recorded
        try:
            (ids,) = self.prompts(1, 150)
            self.engine.score(ids, 1, "prefill", top_k=1)
            self.logits(ids)
        finally:
            type(mixer)._select = select
        theirs = self.reference.model.layers[0].self_attn.picked.cpu()
        self.assertGreaterEqual(len(found), 149)
        missed = {p: len(set(theirs[p].nonzero()[:, 0].tolist()) ^ {b for b in own if b >= 0})
                  for p, own in found.items()}
        self.assertEqual({p: n for p, n in missed.items() if p < 16 and n}, {})   # within the budget: every position
        self.assertLessEqual(sum(1 for n in missed.values() if n), 10, missed)
        self.assertLessEqual(max(missed.values()), 4, missed)


# The checkpoint under another decoder prefix, its layers numbered from 1, other part names, and the names rules a
# layout serving such a release would carry to map it back (t.Respelled).
SPELLING = [["^model\\.layers\\.(\\d+)\\.", "decoder.block_\\1.", 1], ["^model\\.", "decoder."], ["^lm_head\\.", "output_head."],
            ["\\.self_attn\\.", ".attention."]]
NAMES = [["\\.attention\\.", ".self_attn."], ["^output_head\\.", "lm_head."],
         ["^decoder\\.block_(\\d+)\\.", "model.layers.\\1.", -1], ["^decoder\\.", "model."]]


@unittest.skipIf(torch is None, "torch")
class RespelledDampedTests(t.Respelled, DampedTests):
    """The same checkpoint under a release's own tensor names (SPELLING), which names rules map back (NAMES)."""
    spelling, names = SPELLING, NAMES


if __name__ == "__main__":
    unittest.main()
