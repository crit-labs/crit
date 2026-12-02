"""nemotron-h-model as whole engines (crit_models.testing): a Nemotron-H checkpoint of every layer kind its releases
have (Mamba-2 mixers, latent relu^2 experts with a shared relu^2 MLP, attention without rotary positions), against
transformers' log-probabilities and greedy choices of the same checkpoint; on a GPU also its experts through
expert-offload (on the device, and in host memory behind a device cache), stored as NVFP4 W4A4, and its MTP layer
drafting in captured rounds (the plain greedy replies)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY

ROUTER = {"topk-router": {"scoring": "sigmoid", "score_before_selection": True, "renormalize": True,
                          "scaling": 2.5}}
TYPES = ("mamba", "moe", "mamba", "attention", "moe", "mamba", "moe")


def nemotron_h(root, cls, types=TYPES, latent=64, inter=64):
    if not hasattr(transformers, "NemotronHForCausalLM"):
        return None
    config = transformers.NemotronHConfig(
        vocab_size=256, hidden_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        layers_block_type=list(types), mamba_num_heads=8, mamba_head_dim=16, ssm_state_size=32, n_groups=2,
        conv_kernel=4, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=inter,
        moe_shared_expert_intermediate_size=128, moe_latent_size=latent, mlp_hidden_act="relu2",
        routed_scaling_factor=2.5, norm_topk_prob=True, n_group=1, topk_group=1, max_position_embeddings=4096,
        layer_norm_epsilon=1e-5, tie_word_embeddings=False)
    model = transformers.NemotronHForCausalLM(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.copy_(1.0 + 0.1 * torch.randn_like(parameter))
            if name.endswith("A_log"):   # milder decays than the init's 1 .. heads
                parameter.copy_(torch.empty_like(parameter).uniform_(0.05, 1.0).log())
            if name.endswith("dt_bias"):
                parameter.copy_(torch.empty_like(parameter).uniform_(-3.0, 0.0))
            if name.endswith("mixer.gate.weight"):   # sharp routes: a near-tie route no rounding flips
                parameter.mul_(20)
            if name.endswith("e_score_correction_bias"):
                parameter.copy_(0.05 * torch.randn_like(parameter))
    return cls.save(model, root)


def _tensors(path):
    from safetensors.torch import load_file
    (shard,) = sorted(path.glob("*.safetensors"))
    return shard, load_file(str(shard))


def add_mtp(path, attention=3, experts=4):
    """An MTP layer as Nemotron-H releases store it (mtp.layers.0: eh_proj, enorm, hnorm and an attention sublayer;
    mtp.layers.1: an experts sublayer and final_layernorm), its sublayers copies of the decoder's layers `attention`
    and `experts`, eh_proj and the norms random."""
    from safetensors.torch import save_file
    shard, tensors = _tensors(path)
    g = torch.Generator().manual_seed(3)
    for at, layer in ((0, attention), (1, experts)):
        prefix = f"backbone.layers.{layer}."
        for name in [n for n in tensors if n.startswith(prefix)]:
            tensors[f"mtp.layers.{at}." + name[len(prefix):]] = tensors[name].clone()
    hidden = tensors["backbone.norm_f.weight"].shape[0]
    tensors["mtp.layers.0.eh_proj.weight"] = (torch.randn(hidden, 2 * hidden, generator=g) * 0.05).to(torch.bfloat16)
    for name in ("layers.0.enorm", "layers.0.hnorm", "layers.1.final_layernorm"):
        tensors[f"mtp.{name}.weight"] = (1.0 + torch.randn(hidden, generator=g) * 0.1).to(torch.bfloat16)
    save_file(tensors, str(shard), metadata={"format": "pt"})


E4M3_MAX, E2M1_MAX, BLOCK = 448.0, 6.0, 16


def _e2m1_codes(x):
    """4-bit codes (bit 3 the sign) of x rounded to the nearest E2M1 value, ties to the even code, saturating at 6."""
    m = x.abs()
    index = ((m > 0.25).to(torch.uint8) + (m >= 0.75) + (m > 1.25) + (m >= 1.75) + (m > 2.5) + (m >= 3.5) + (m > 5.0))
    return index.to(torch.uint8) | (((x < 0) & (index > 0)).to(torch.uint8) << 3)


def nvfp4(matrix):
    """{weight_packed, weight_scale (E4M3FN), weight_global_scale} of a [rows][cols] matrix in ModelOpt's NVFP4 layout:
    global scale 6 * 448 / amax, an E4M3 scale a 16-value block, E2M1 codes two a byte (the even element low)."""
    matrix = matrix.float()
    rows, cols = matrix.shape
    amax = matrix.abs().amax()
    g = torch.where(amax > 0, (E2M1_MAX * E4M3_MAX) / amax, torch.ones_like(amax))
    blocks = matrix.reshape(rows, cols // BLOCK, BLOCK)
    scales = (blocks.abs().amax(dim=-1) * g / E2M1_MAX).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    decoded = scales.float()[..., None]
    codes = _e2m1_codes(torch.where(decoded > 0, blocks * g / torch.where(decoded > 0, decoded, 1.0), 0.0))
    codes = codes.reshape(rows, cols)
    return {"weight_packed": (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous(),
            "weight_scale": scales.contiguous(), "weight_global_scale": g.reshape(1).contiguous()}


def nvfp4_experts(path, input_scale=0.004):
    """The routed experts stored again as NVFP4 in ModelOpt's layout (a matrix per expert, a static input scale
    each: W4A4), as the released checkpoints store them."""
    from safetensors.torch import save_file
    shard, tensors = _tensors(path)
    for name in [n for n in tensors if ".mixer.experts." in n and n.endswith("_proj.weight")]:
        found, at = nvfp4(tensors.pop(name)), name[:-len("weight")]
        tensors[at + "weight"] = found["weight_packed"]
        tensors[at + "weight_scale"] = found["weight_scale"]
        tensors[at + "weight_scale_2"] = (1.0 / found["weight_global_scale"]).reshape(())
        tensors[at + "input_scale"] = torch.tensor(input_scale)
    save_file(tensors, str(shard), metadata={"format": "pt"})


@unittest.skipIf(torch is None, "torch")
class NemotronHTests(t.Layout):
    """Every Nemotron-H layer kind, its BF16 weights computed by transformers in FP32."""
    plugin = HERE
    library = t.BASE + ["sequential-recurrence", "topk-router", "experts-reference", "expert-tensors"]
    use = {**t.USE, **t.MOE, "recurrence": "sequential-recurrence"}
    plugin_options = ROUTER
    reference_fp32 = on_average = True

    @classmethod
    def checkpoint(cls, root):
        return nemotron_h(root, cls)


@unittest.skipIf(torch is None, "torch")
class RespelledNemotronHTests(t.Respelled, NemotronHTests):
    """The same checkpoint under the omni release's own names (the language model's tensors under language_model.:
    language_model.backbone.embeddings, language_model.lm_head), which the layout's own names rules map back."""
    spelling = (["^", "language_model."],)


@unittest.skipIf(torch is None, "torch")
class NemotronHManifestTests(t.Manifest):
    plugin = HERE


@unittest.skipIf(torch is None, "torch")
class NemotronHOffloadTests(NemotronHTests):
    """The same engine with expert-offload in the experts slot, every expert on the device: its ungated relu^2 bundles
    (the up rows alone) through grouped-experts' tensor arithmetic."""
    library = t.BASE + ["sequential-recurrence", "topk-router", "expert-offload", "expert-tensors"]
    use = {**NemotronHTests.use, "experts": "expert-offload"}
    devices = ("cuda",)
    plugin_options = {**ROUTER, "expert-offload": {"tier": "device", "misses": "link"}}

    def test_the_experts_plugin_placed_the_experts(self):
        facts = self.engine.facts["expert_offload"]
        self.assertEqual(facts["tier"], "device")


@unittest.skipIf(torch is None, "torch")
class NemotronHHostTierTests(NemotronHTests):
    """NVFP4 W4A4 experts in host memory (expert-offload's ram tier) behind a device cache that holds most of them, the
    misses over the link (the CPU tier computes SwiGLU blocks alone): decode rows plan through the cache in captured
    rounds, each counting its expert reads and hits."""
    library = t.BASE + ["sequential-recurrence", "topk-router", "expert-offload", "expert-tensors"]
    use = {**NemotronHTests.use, "experts": "expert-offload"}
    devices = ("cuda",)
    plugin_options = {**ROUTER, "expert-offload": {"tier": "ram", "settings": "offload.json"}}
    mean_limit = 0.3   # W4A4 experts against the reference's BF16 values of the same codes

    @classmethod
    def checkpoint(cls, root):
        (root / "package").mkdir(parents=True, exist_ok=True)
        (root / "package" / "offload.json").write_text('{"options": {"expert-offload": {"slots": 18}}}',
                                                       encoding="utf-8")
        path = nemotron_h(root, cls, latent=128, inter=128)
        if path is not None:
            nvfp4_experts(path)
        return path

    def test_the_experts_plugin_placed_the_experts(self):
        facts = self.engine.facts["expert_offload"]
        self.assertEqual((facts["tier"], facts["misses"], facts["slots"]), ("ram", "link", 18))
        self.assertEqual(self.engine.model.facts()["rounds"]["problems"], [])

    def test_rounds_count_each_requests_expert_reads_and_hits(self):
        (prompt,) = self.prompts(1, 21)
        _, facts = self.engine.generate(prompt, 12, stop_tokens=[], sampling=GREEDY)
        self.assertGreater(facts["expert_reads"], 0, facts)
        self.assertLessEqual(facts["expert_hits"], facts["expert_reads"])


@unittest.skipIf(torch is None, "torch")
class NemotronHCpuTierTests(NemotronHHostTierTests):
    """The same W4A4 experts behind the same device cache, their misses computed on the CPU tier (host-expert-tier's
    relu2 rows, the declared integer order) while the device rows take the same declared order: the engine answers
    as transformers does, and its rounds count reads and hits."""
    plugin_options = {**ROUTER, "expert-offload": {"tier": "ram", "misses": "cpu", "settings": "offload.json"}}

    def test_the_experts_plugin_placed_the_experts(self):
        facts = self.engine.facts["expert_offload"]
        self.assertEqual((facts["tier"], facts["misses"], facts["slots"]), ("ram", "cpu", 18), facts)
        self.assertEqual(facts["decode_arithmetic"], "declared")
        self.assertEqual(self.engine.model.facts()["rounds"]["problems"], [])


@unittest.skipIf(torch is None, "torch")
class NemotronHDraftTests(NemotronHTests):
    """The checkpoint with an MTP layer (an attention sublayer, then an experts sublayer), whose engine drafts in
    captured rounds: greedy drafted replies are the plain engine's, each round counting its drafts."""
    library = t.BASE + ["sequential-recurrence", "topk-router", "experts-reference", "expert-tensors",
                        "greedy-head-drafter"]
    devices = ("cuda",)   # drafting runs in captured rounds

    @classmethod
    def checkpoint(cls, root):
        path = nemotron_h(root, cls)
        if path is not None:
            add_mtp(path)
        return path

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.drafting = cls.load(use={"drafter": "greedy-head-drafter"}, mtp=True, width=2)

    def test_drafted_greedy_replies_are_the_plain_ones(self):
        info = self.drafting.info()
        self.assertTrue(info["speculative"])
        self.assertEqual(info["draft_width"], 2)
        prompts = self.prompts(3, 13)
        plain = [self.engine.generate(p, 20, stop_tokens=[], sampling=GREEDY)[0] for p in prompts]
        found = [self.drafting.generate(p, 20, stop_tokens=[], sampling=GREEDY) for p in prompts]
        self.assertEqual([tokens for tokens, _ in found], plain)
        for tokens, result in found:
            self.assertEqual(result["drafted"], [2] * result["rounds"])
            self.assertEqual(sum(result["accepted"]) + result["rounds"], len(tokens) - 1)
        with ThreadPoolExecutor(3) as pool:
            together = list(pool.map(lambda p: self.drafting.generate(p, 20, stop_tokens=[], sampling=GREEDY)[0],
                                     prompts))
        self.assertEqual(together, plain)


if __name__ == "__main__":
    unittest.main()
