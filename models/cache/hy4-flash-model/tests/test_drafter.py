"""The companion DFly drafter (techniques/dfly-drafter) against a plain FP32 transcription of its published arithmetic
(vLLM's hy_v4 speculator: HYV4DFlyModel's fusion, decoder layers and logit correction, which transformers does not
have), on tiny random checkpoints: a Hy4.1-flash target of test_device.py and a drafter of two layers beside it under
the release's names, and the same drafter as GGUF."""
import json
from pathlib import Path
import sys
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tests"))
import test_device as d  # noqa: E402

torch, GREEDY = t.torch, t.GREEDY
SLOTS, RANK, MASK, SOURCES = 3, 16, 250, [1, 4]
DFLY = dict(num_hidden_layers=2, target_kv_layers=SOURCES, target_index_layer=SOURCES, mask_token_id=MASK,
            logit_correction_num_slots=SLOTS, logit_correction_rank=RANK, logit_correction_intermediate_size=48,
            mtp_fusion="fuse012", mlp_type="dense", attn_causal=True, sample_from_anchor=True, has_own_lm_head=False,
            enable_logit_correction=True, enable_hidden_correction=False, context_local_window=None)
C = d.HY4
HIDDEN, HEADS, PLAIN, ROTARY = C["hidden_size"], C["num_attention_heads"], C["qk_nope_head_dim"], C["qk_rope_head_dim"]
VALUES, LATENT, LOW = C["v_head_dim"], C["kv_lora_rank"], C["q_lora_rank"]


def config():
    text = {k: v for k, v in C.items() if k not in ("layer_types", "mlp_layer_types", "indexer_types")}
    return {**text, "index_topk": 32, "model_type": "hy_v4_dfly", "architectures": ["HYV4DFlyModel"],
            "layer_types": ["indexed_attention"] * 2, **DFLY}


def tensors(seed=11):
    """A drafter's tensors under the release's names, FP32 values of BF16."""
    g, out = torch.Generator().manual_seed(seed), {}

    def matrix(name, rows, columns, scale=1.0):
        out[name + ".weight"] = torch.randn(rows, columns, generator=g) * columns ** -0.5 * scale

    def norm(name, width, scale=1.0):
        out[name + ".weight"] = scale * (1.0 + torch.randn(width, generator=g) * 0.1)
    for i in range(2):
        at = f"model.dfly_layers.{i}."
        norm(at + "input_layernorm", HIDDEN), norm(at + "post_attention_layernorm", HIDDEN)
        norm(at + "self_attn.post_proj_norm", HIDDEN, 0.5)
        matrix(at + "self_attn.q_a_proj", LOW, HIDDEN), norm(at + "self_attn.q_a_layernorm", LOW)
        matrix(at + "self_attn.q_b_proj", HEADS * (PLAIN + ROTARY), LOW)
        matrix(at + "self_attn.kv_a_proj_with_mqa", LATENT + ROTARY, HIDDEN)
        norm(at + "self_attn.kv_a_layernorm", LATENT)
        matrix(at + "self_attn.kv_b_proj", HEADS * (PLAIN + VALUES), LATENT)
        matrix(at + "self_attn.linear_gate", HEADS * VALUES, HIDDEN)
        matrix(at + "self_attn.o_proj", HIDDEN, HEADS * VALUES)
        out[at + "self_attn.learnable_sink_param"] = torch.randn(HEADS, generator=g) * 0.5
        matrix(at + "mlp.gate_proj", 96, HIDDEN), matrix(at + "mlp.up_proj", 96, HIDDEN)
        matrix(at + "mlp.down_proj", HIDDEN, 96)
    at = "model.dfly_layers."
    norm(at + "final_norm", HIDDEN), norm(at + "mtp_fusion.enorm", HIDDEN), norm(at + "mtp_fusion.hnorm", HIDDEN)
    matrix(at + "mtp_fusion.eh_proj", HIDDEN, 2 * HIDDEN)
    for i, name in enumerate(("gate", "gate1", "gate2")):
        out[at + "mtp_fusion." + name] = 0.6 / (i + 1) + torch.randn(HIDDEN, generator=g) * 0.1
    norm(at + "logit_correction.hidden_norm", HIDDEN), norm(at + "logit_correction.embed_norm", HIDDEN)
    matrix(at + "logit_correction.gate_proj", 48, 2 * HIDDEN), matrix(at + "logit_correction.up_proj", 48, 2 * HIDDEN)
    matrix(at + "logit_correction.down_proj", RANK, 48), matrix(at + "logit_correction.out_proj", 256, RANK)
    out[at + "logit_correction.slot_scale"] = 1.0 + torch.randn(SLOTS, generator=g) * 0.2
    matrix(at + "confidence_head.proj", 1, HIDDEN + RANK)
    out[at + "confidence_head.proj.bias"] = torch.zeros(1)
    return {n: w.to(torch.bfloat16).contiguous() for n, w in out.items()}


def save(folder, found):
    from safetensors.torch import save_file
    folder.mkdir(parents=True)
    save_file(found, str(folder / "model.safetensors"), metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(config()), encoding="utf-8")
    return folder


def rms(x, weight):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weight.float()


def turned(x, positions):
    """x [n][...][P] rotated at positions [n], its pairs interleaved (theta 1e7, the indexed layers')."""
    freqs = 1e7 ** (-torch.arange(0, ROTARY, 2).double() / ROTARY)
    angles = (positions.double()[:, None] * freqs).float()
    cos, sin = (f(angles).reshape(len(positions), *[1] * (x.dim() - 2), -1) for f in (torch.cos, torch.sin))
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Official:
    """The published drafter over FP32 tensors under the release's names."""

    def __init__(self, found, embed, head):
        self.w, self.embed, self.head = {n: w.float() for n, w in found.items()}, embed.float(), head.float()

    def mm(self, name, x):
        return x @ self.w[f"model.dfly_layers.{name}.weight"].T

    def norm(self, name, x):
        return rms(x, self.w[f"model.dfly_layers.{name}.weight"])

    def attention(self, i, h, cache, allowed, position):
        """h [n][hidden] at position ..: cache = the target's (latents [P][R], rotated keys [P][rotary]) of the layer
        it reads; allowed: the positions before the block it may see."""
        at, n = f"{i}.self_attn.", h.shape[0]
        places = position + torch.arange(n)
        row = self.mm(at + "kv_a_proj_with_mqa", h)
        latents = torch.cat([cache[0][allowed], self.norm(at + "kv_a_layernorm", row[:, :LATENT])])
        keys = torch.cat([cache[1][allowed], turned(row[:, LATENT:], places)])
        both = self.mm(at + "kv_b_proj", latents).view(-1, HEADS, PLAIN + VALUES)
        key = torch.cat([both[..., :PLAIN], keys[:, None].expand(-1, HEADS, -1)], dim=-1)
        q = self.mm(at + "q_b_proj", self.norm(at + "q_a_layernorm", self.mm(at + "q_a_proj", h)))
        q = q.view(n, HEADS, PLAIN + ROTARY)
        q = torch.cat([q[..., :PLAIN], turned(q[..., PLAIN:], places)], dim=-1)
        scores = torch.einsum("nhd,phd->nhp", q, key) * (PLAIN + ROTARY) ** -0.5
        later = torch.arange(len(latents))[None] - len(allowed) > torch.arange(n)[:, None]
        scores = scores.masked_fill(later[:, None], float("-inf"))
        sinks = self.w[f"model.dfly_layers.{at}learnable_sink_param"][None, :, None].expand(n, -1, 1)
        weights = torch.cat([scores, sinks], dim=-1).softmax(-1)[..., :-1]
        out = torch.einsum("nhp,phd->nhd", weights, both[..., PLAIN:]).reshape(n, -1)
        return self.mm(at + "o_proj", self.mm(at + "linear_gate", h).sigmoid() * out)

    def drafts(self, pending, h, caches, allowed, position, n):
        """(the drafts of a greedy chain, each draft's logits)."""
        silu = torch.nn.functional.silu
        x = self.embed[torch.tensor([pending] + [MASK] * (n - 1))].clone()
        fused = self.mm("mtp_fusion.eh_proj", torch.cat([self.norm("mtp_fusion.enorm", x[0]),
                                                         self.norm("mtp_fusion.hnorm", h.float())]))
        for i, gate in enumerate(("gate", "gate1", "gate2")[:n]):
            x[i] += self.w["model.dfly_layers.mtp_fusion." + gate] * fused
        for i in range(2):
            x = x + self.norm(f"{i}.self_attn.post_proj_norm", self.attention(
                i, self.norm(f"{i}.input_layernorm", x), caches[i], allowed[i], position))
            y = self.norm(f"{i}.post_attention_layernorm", x)
            x = x + self.mm(f"{i}.mlp.down_proj", silu(self.mm(f"{i}.mlp.gate_proj", y)) * self.mm(f"{i}.mlp.up_proj", y))
        x, token, found, logits = self.norm("final_norm", x), pending, [], []
        for s in range(n):
            at = "logit_correction."
            c = torch.cat([self.norm(at + "hidden_norm", x[s]), self.norm(at + "embed_norm", self.embed[token])])
            low = self.mm(at + "down_proj", silu(self.mm(at + "gate_proj", c)) * self.mm(at + "up_proj", c))
            low = low * self.w["model.dfly_layers." + at + "slot_scale"][s]
            logits.append(x[s] @ self.head.T + self.mm(at + "out_proj", low))
            token = int(logits[-1].argmax())
            found.append(token)
        return found, logits


class DflyTests(t.Engines):
    """A target whose indexed layers read every position of these prompts (the indexer's budget past the context)."""
    plugin, library, use = HERE, d.Hy4Tests.library + ["greedy-head-drafter"], d.Hy4Tests.use
    plugin_options, reference_fp32 = d.Hy4Tests.plugin_options, True
    budget = 8192

    @classmethod
    def checkpoint(cls, root):
        path = d.Hy4Tests.checkpoint.__func__(cls, root)
        if path is not None:
            cls.found = tensors()
            cls.folder = save(root / "dfly", cls.found)
        return path

    def drafting(self, folder=None, **options):
        return self.load(use={**self.use, "drafter": "greedy-head-drafter"}, mtp=True, width=SLOTS, mtp_encode="bf16",
                         draft_folder=str(folder or self.folder), **options)

    def official(self, ids, position):
        """(the published drafter, the target's final-normed row at position - 1, its caches of the layers read)."""
        text, kept = self.reference.model.language_model, {}
        hooks = [text.layers[i].self_attn.kv_a_proj_with_mqa.register_forward_hook(
            lambda module, args, out, i=i: kept.__setitem__(i, out[0].float().cpu())) for i in SOURCES]
        hooks.append(text.norm.register_forward_hook(
            lambda module, args, out: kept.__setitem__("final", out[0].float().cpu())))
        try:
            with torch.no_grad():
                self.reference(torch.tensor([ids[:position]], device=self.device))
        finally:
            for hook in hooks:
                hook.remove()
        caches = []
        for i in SOURCES:
            norm = text.layers[i].self_attn.kv_a_layernorm.weight.float().cpu()
            caches.append((rms(kept[i][:, :LATENT], norm), turned(kept[i][:, LATENT:], torch.arange(position))))
        head = self.reference.lm_head.weight.float().cpu()
        return Official(self.found, text.embed_tokens.weight.float().cpu(), head), kept["final"][-1], caches

    def cached(self, model, ids):
        """`ids` as a fresh prompt whose rows stay in the pools, bound to round slot 0."""
        from crit_plugins.device import PREFILL, StepBatch
        sequence = ("drafter-test", 0)
        for key, pool in model.pools.items():
            pool.open(sequence)
        for start in range(0, len(ids), model.chunk):
            part = ids[start:start + model.chunk]
            batch = StepBatch.build([(sequence, start, len(part), PREFILL)], model.device)
            with torch.no_grad():
                model._hidden(torch.tensor(part, dtype=torch.int64, device=model.device), batch, feature=True,
                              windows=model._windows([(ids[max(0, start - model.window_tokens):start], part)]))
            for pool in model.kv_pools:
                pool.keep(sequence, start + len(part))
        if self.device == "cuda":
            model.pools[model.feature_head.pool].bind(0, sequence, len(ids) + SLOTS + 2)
        else:   # a round's attention is a GPU's kernel: the block pass as a step's window row, the same arithmetic
            model.feature_head.batch = StepRounds(sequence, model.device)
        return sequence

    def release(self, model, sequence):
        if self.device == "cuda":
            model.pools[model.feature_head.pool].unbind(0)
        for pool in model.pools.values():
            pool.close(sequence)
        model.step_plan.release(model.device)

    def assertDrafts(self, engine, position, picks=None):
        """The device head's chain at `position` against the published drafter's; picks: the groups of four each layer's
        verify picked for the last token, its own last (none: every position)."""
        model, head = engine.model, engine.model.feature_head
        ids = self.prompts(1, position)[0]
        official, h, caches = self.official(ids, position)
        allowed = [torch.tensor([p for p in range(position) if picks is None or p // 4 in picks[k]]) for k in range(2)]
        pending = 17
        want, theirs = official.drafts(pending, h, caches, allowed, position, SLOTS)
        sequence = self.cached(model, ids)
        try:
            view = types_view(position, model.device)
            head.seed_feature(0, h.to(model.device, torch.bfloat16))
            head.seed_session(0, None)
            if picks is not None:
                head.fresh[0] = False
                for k in range(2):
                    row = picks[k] + [-1] * (head.top + 1 - len(picks[k]))
                    head.picks[k, 0, 0].copy_(torch.tensor(row, dtype=torch.int32))
            tokens, found = torch.tensor([pending], device=model.device), []
            with torch.no_grad():
                for depth in range(SLOTS):
                    logits = head.logits(depth, tokens, view)[0].float().cpu()
                    spread = float(theirs[depth].std())
                    self.assertLess(float((logits - theirs[depth][:len(logits)]).abs().max()), 0.1 * spread,
                                    (position, depth))
                    found.append(int(logits.argmax()))
                    tokens = torch.tensor([want[depth]], device=model.device)
        finally:
            self.release(model, sequence)
        return found, want

    def test_the_device_head_drafts_what_the_published_drafter_does(self):
        engine = self.drafting(rounds=self.device == "cuda")
        info = engine.model.info()
        self.assertEqual(info["drafter_kind"], "companion DFly drafter (hy_v4_dfly)")
        self.assertEqual(info["draft_width"], SLOTS)
        self.assertEqual(info["drafts_per_pass"], SLOTS)   # a block a pass
        for position in (29, 32, 47):
            with self.subTest(position=position):
                found, want = self.assertDrafts(engine, position)
                self.assertEqual(found, want)

    def test_drafted_greedy_replies_are_the_plain_ones(self):
        if self.device != "cuda":
            self.skipTest("drafting runs in Core's captured rounds, on a GPU")
        engine, prompts = self.drafting(rounds=True), self.prompts(3, 60)
        plain = [self.engine.generate(p, 24, stop_tokens=[], sampling=GREEDY)[0] for p in prompts]
        found = [engine.generate(p, 24, stop_tokens=[], sampling=GREEDY) for p in prompts]
        self.assertEqual([tokens for tokens, _ in found], plain)
        for tokens, result in found:
            self.assertEqual(sum(result["accepted"]) + result["rounds"], len(tokens) - 1)


class SparseDflyTests(DflyTests):
    """The indexer's budget at 32 positions: the drafter reads the groups the target's layers picked."""
    budget = 32

    def test_the_device_head_drafts_what_the_published_drafter_does(self):
        engine = self.drafting(rounds=self.device == "cuda")
        for position in (61, 64, 75):   # a last token inside its group, ending it, and in between
            own = (position - 1) // 4
            with self.subTest(position=position):
                found, want = self.assertDrafts(engine, position, [[0, 3, 4, 9, own], [1, 2, 5, 6, 8, 11, 12, own]])
                self.assertEqual(found, want)
            with self.subTest(position=position, first=True):   # no verify yet: the latest groups
                head = engine.model.feature_head
                head.seed_session(0, None)
                frontier = torch.tensor([position], device=engine.model.device)
                lists = head.lists(0, torch.zeros_like(frontier), frontier, SLOTS).tolist()
                for c, row in enumerate(lists):
                    self.assertEqual(sorted(b for b in row if b >= 0),
                                     list(range(max(0, own - head.top), (position + c) // 4 + 1)))


class CompanionTests(unittest.TestCase):
    """The drafter's folder: which tensors it is read from in either format, and which targets it fits."""

    @unittest.skipIf(torch is None, "torch")
    def test_a_gguf_of_the_drafter_reads_as_the_release_does(self):
        import tempfile
        from crit_models.testing import gguf_checkpoint as fixture
        from safetensors.torch import save_file
        companion = t.package_module(HERE, "core.template.companion").Companion
        spec = json.loads((HERE / "layout.json").read_text(encoding="utf-8"))["draft"]
        with tempfile.TemporaryDirectory() as temp:
            root, found = Path(temp), tensors()
            release = companion(save(root / "release", found), spec["names"], spec["gguf"])
            named = {n: release.ck.get(n, "cpu").float() for n in release.ck.names()}
            self.assertEqual(len(named), len(found))
            (root / "named").mkdir()
            save_file({n: w.contiguous() for n, w in named.items()}, str(root / "named" / "model.safetensors"))
            (root / "named" / "config.json").write_text(json.dumps(config()), encoding="utf-8")
            path, stored = fixture.write_gguf(root / "named", root / "gguf", "hy_v4_next_dfly", quantize=False,
                                         layout={"gguf": spec["gguf"]})
            other = companion(path.parent, spec["names"], spec["gguf"])
            self.assertEqual(sorted(other.ck.names()), sorted(named))
            for name, want in named.items():
                if name in stored:   # the fixture writes a matrix split by heads as Q8_0
                    want = torch.from_numpy(stored[name])
                self.assertTrue(torch.equal(other.ck.get(name, "cpu").float(), want), name)
            release.close(), other.close()

    def test_the_drafter_fits_the_target_it_was_made_for(self):
        fits = t.package_module(HERE, "dfly_drafter.dfly_drafter").DflyDrafter.fits

        class Shape:
            hidden, vocabulary, types = HIDDEN, 256, ("full", "full", "sliding_attention", "sliding_attention", "full")
        self.assertIsNone(fits(config(), Shape))
        self.assertIn("wide", fits({**config(), "hidden_size": 64}, Shape))
        self.assertIn("layer 2", fits({**config(), "target_kv_layers": [2, 4], "target_index_layer": [2, 4]}, Shape))
        self.assertIn("has_own_lm_head", fits({**config(), "has_own_lm_head": True}, Shape))
        self.assertIn("mask_token_id", fits({k: v for k, v in config().items() if k != "mask_token_id"}, Shape))


class StepRounds:
    """A block pass's round batch as the step batch of one window row."""

    def __init__(self, sequence, device):
        self.sequence, self.device = sequence, device

    def fill(self, rows, width, frontier, columns):
        from crit_plugins.device import DECODE, StepBatch
        batch = StepBatch.build([(self.sequence, int(frontier[0]), width + 1, DECODE)], self.device)
        batch.tokens_t, batch.release = columns.reshape(-1), lambda: None
        return batch


def types_view(position, device):
    from types import SimpleNamespace
    return SimpleNamespace(rows=1, width=SLOTS, frontier=torch.tensor([position], device=device),
                           catch_up_count=torch.tensor([0], device=device))


if __name__ == "__main__":
    unittest.main()
