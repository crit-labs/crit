"""solospec-drafter on an engine (llama-qwen3-model, the CPU or a GPU): a tiny random Qwen3 target and beside it a
random PEFT LoRA adapter on every layer's o_proj, in SoloSpec's release layout (adapter_config.json and
adapter_model.safetensors under PEFT's names), in two checkpoint layouts of the target (transformers names, and a
release's own names that the layout's names rules map back).

Everywhere: option draft_folder makes the adapter the draft head, the facts name it, and every layer's o_proj matrix
carries its low-rank term, as stored and scaled by lora_alpha / r. On a GPU (the draft pass is a captured round's
batch): an engine drafting from it replies the plain greedy tokens, its rounds' accepted drafts and bonus tokens
adding up to what it emitted. The draft pass's arithmetic (the visible read, the carry) has its own tests: the
paged-kv-attention kernel's and solospec-drafter's."""
import json
from pathlib import Path
import unittest

from crit_models import testing as t

LLAMA = Path(__file__).resolve().parents[1]   # the model plugin these engines serve
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY

TARGET = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, rms_norm_eps=1e-6,
              tie_word_embeddings=False)
RANK, ALPHA, MASK, WIDTH, PROMPT = 8, 16, 250, 4, 20
# A release's own tensor names (the target's) and the names rules that map them back
SPELLING = [["^model\\.layers\\.(\\d+)\\.", "decoder.block_\\1.", 1], ["^model\\.", "decoder."],
            ["^lm_head\\.", "output_head."], ["\\.self_attn\\.", ".attention."], ["layernorm", "ln"],
            ["_proj\\.weight$", "_w"]]
NAMES = [["_w$", "_proj.weight"], ["(?<=_)ln(?=[._])", "layernorm"], ["\\.attention\\.", ".self_attn."],
         ["^output_head\\.", "lm_head."], ["^decoder\\.block_(\\d+)\\.", "model.layers.\\1.", -1], ["^decoder\\.", "model."]]


def adapter(folder, seed=5):
    """The adapter folder and its tensors {layer: (A [r][in], B [out][r])} as stored (BF16)."""
    from safetensors.torch import save_file
    folder.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    inner = TARGET["num_attention_heads"] * TARGET["head_dim"]
    found, tensors = {}, {}
    for i in range(TARGET["num_hidden_layers"]):
        a = (torch.randn(RANK, inner, generator=g) * inner ** -0.5).to(torch.bfloat16)
        b = (torch.randn(TARGET["hidden_size"], RANK, generator=g) * 0.5).to(torch.bfloat16)
        base = f"base_model.model.model.layers.{i}.self_attn.o_proj."
        tensors[base + "lora_A.weight"], tensors[base + "lora_B.weight"] = a, b
        found[i] = (a, b)
    save_file(tensors, str(folder / "adapter_model.safetensors"), metadata={"format": "pt"})
    (folder / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": RANK, "lora_alpha": ALPHA, "target_modules": ["o_proj"],
        "base_model_name_or_path": "tiny/qwen3", "task_type": "CAUSAL_LM"}), encoding="utf-8")
    return found


@unittest.skipIf(torch is None or transformers is None, "torch and transformers")
class EngineTests(t.Engines):
    """A Qwen3 target served by llama-qwen3-model with a SoloSpec adapter as its draft head (option draft_folder)."""
    plugin = LLAMA
    library = t.BASE + ["hidden-state-drafters"]
    reference_fp32 = True

    @classmethod
    def checkpoint(cls, root):
        path = cls.save(transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**TARGET)), root)
        # the adapter's mask token, which the drafter finds in the target's tokenizer
        (Path(path) / "tokenizer.json").write_text(json.dumps(
            {"added_tokens": [{"id": MASK, "content": "<|fim_pad|>", "special": True}]}), encoding="utf-8")
        cls.folder = root / "solospec"
        cls.lora = adapter(cls.folder)
        return path

    def drafting(self):
        return self.load(use={"drafter": "hidden-state-drafters"}, draft_folder=str(self.folder), width=WIDTH,
                         rounds=self.device == "cuda")

    def test_the_adapter_is_the_draft_head_on_every_o_proj(self):
        engine = self.drafting()
        model, head = engine.model, engine.model.feature_head
        self.assertEqual(model.info()["drafter_kind"], "SoloSpec LoRA draft pass")
        self.assertEqual(model.info()["drafts_per_pass"], model.width)   # one pass of the target drafts the block
        self.assertGreater(model.info()["draft_bytes_per_step"], model.draft_block.weight_bytes(None, 0))
        self.assertEqual(head.mask, MASK)
        self.assertEqual(sorted(head.batch.lora), sorted(id(layer.mixer.o) for layer in model.decoder))
        for i, layer in enumerate(model.decoder):
            a, b = head.batch.lora[id(layer.mixer.o)]
            want_a, want_b = self.lora[i]
            self.assertTrue(torch.equal(a.cpu(), want_a.t()))
            torch.testing.assert_close(b.float().cpu(), (want_b.float() * ALPHA / RANK).t(), atol=0, rtol=1e-2)
        engine.close()
        self.engines.remove(engine)

    def test_drafted_greedy_replies_are_the_plain_ones(self):
        if self.device != "cuda":
            self.skipTest("drafting runs in Core's captured rounds, on a GPU")
        prompts = self.prompts(3, 30)
        plain = [self.engine.generate(p, 24, stop_tokens=[], sampling=GREEDY)[0] for p in prompts]
        engine = self.drafting()
        found = [engine.generate(p, 24, stop_tokens=[], sampling=GREEDY) for p in prompts]
        self.assertEqual([tokens for tokens, _ in found], plain)
        for tokens, result in found:
            self.assertEqual(sum(result["accepted"]) + result["rounds"], len(tokens) - 1)
        engine.close()
        self.engines.remove(engine)


@unittest.skipIf(torch is None or transformers is None, "torch and transformers")
class RespelledEngineTests(t.Respelled, EngineTests):
    """The same engines over the target under a release's own tensor names, which the layout's names rules map back:
    the adapter finds each layer's o_proj through the model's blocks, whatever the checkpoint calls them."""
    spelling, names = SPELLING, NAMES


if __name__ == "__main__":
    unittest.main()
