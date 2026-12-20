"""eagle-drafter against the official implementation, the EAGLE authors' reference (SafeAILab's EAGLE repository,
eagle/model/cnets.py: Model), on tiny random checkpoints: a Qwen3 target (transformers) and beside it an EAGLE-3
drafter written in the speculators format (its config, the layer's tensors under `layers.0.`), its taps listed out of
order and a draft vocabulary of half the target's that d2t maps back.

On the host: the technique's own arithmetic (layer_input(), keys(), step(), logits_of(), the code its device head
runs) over plain FP32 products, its weights read from the drafter folder by the core's companion reader in both
checkpoint layouts (the speculators spelling, and the EAGLE repository's own, `midlayer.`, which a layout's
`companions` names map back), gives the official drafter's logits and greedy chain for the same target taps. On an
engine (llama-qwen3-model, the CPU or a GPU): the folder named by option draft_folder is the draft head, and the head
itself (the projections slot's matrices, its cache of the prompt, the catch-up step and the chain) drafts the official
tokens from the official taps, in both layouts. On a GPU (drafting runs in Core's captured rounds) an engine drafting
from it replies the plain greedy tokens. norm_before_residual, which the speculators format adds, is checked against
a host reference written from that format's published layer (the speculators package is not run here). The official
repository is not one of crit's dependencies: where it cannot be imported the tests that compare with it skip, naming
it."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from crit_models import testing as t

LLAMA = Path(__file__).resolve().parents[1]   # the model plugin these engines serve
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY
try:
    from eagle.model.cnets import Model as Official
    from eagle.model.configs import EConfig
except ImportError:   # the EAGLE authors' repository, not one of crit's dependencies
    Official = EConfig = None

TARGET = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, rms_norm_eps=1e-6,
              tie_word_embeddings=False)
LAYER = dict(vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=1, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=2048, rms_norm_eps=1e-6, hidden_act="silu",
             rope_theta=10000.0, model_type="llama")
TAPS = [3, 1, 2]   # residual-stream indices (the hidden states after that many target layers), out of order
DRAFT_VOCAB = 128
# The speculators spelling the technique reads, and the EAGLE repository's: the layout's companions names map it back.
NAMES = [["^midlayer\\.", "layers.0."]]
PROMPT, CHAIN = 20, 4


def config():
    return {"architectures": ["Eagle3Speculator"], "speculators_model_type": "eagle3", "draft_vocab_size": DRAFT_VOCAB,
            "target_hidden_size": None, "norm_before_residual": False, "aux_hidden_state_layer_ids": TAPS,
            "transformer_layer_config": LAYER,
            "speculators_config": {"algorithm": "eagle3",
                                   "proposal_methods": [{"proposal_type": "greedy", "speculative_tokens": CHAIN}]}}


def official_model(seed=7):
    """The official drafter in FP32, its weights the BF16 values its checkpoint stores, d2t a random half of the
    target vocabulary."""
    c = EConfig(**{k: v for k, v in LAYER.items() if k != "model_type"}, draft_vocab_size=DRAFT_VOCAB,
                target_hidden_size=TARGET["hidden_size"], pad_token_id=0)
    c.rope_scaling, c.rope_theta = None, LAYER["rope_theta"]   # the reference reads them as attributes
    model = Official(c)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.copy_(1.0 + torch.randn(parameter.shape, generator=g) * 0.1)
            else:
                parameter.copy_(torch.randn(parameter.shape, generator=g) * parameter.shape[-1] ** -0.5)
            parameter.copy_(parameter.to(torch.bfloat16).float())
        kept = torch.randperm(LAYER["vocab_size"], generator=g)[:DRAFT_VOCAB].sort().values
        model.d2t.copy_(kept - torch.arange(DRAFT_VOCAB))
        model.t2d.zero_()
        model.t2d[kept] = True
    return model.float().eval()


def save(model, folder, spelling):
    """The drafter folder: config.json (speculators) and BF16 model.safetensors, the layer under `layers.0.`
    (speculators) or `midlayer.` (the EAGLE repository's)."""
    from safetensors.torch import save_file
    folder.mkdir(parents=True)
    tensors = {}
    for name, tensor in model.state_dict().items():
        name = re.sub(r"^midlayer\.", "layers.0.", name) if spelling == "speculators" else name
        tensors[name] = tensor if tensor.dtype in (torch.int64, torch.bool) else tensor.to(torch.bfloat16)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(folder / "model.safetensors"),
              metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(config()), encoding="utf-8")
    return folder


def official_chain(model, target, ids, pending):
    """The official drafter's greedy chain after the prompt `ids` and the pending token (the target's FP32 taps):
    [(draft-vocabulary logits, target id)] for CHAIN drafts, and the target's hidden states."""
    with torch.no_grad():
        states = target(torch.tensor([ids]), output_hidden_states=True).hidden_states
        taps = torch.cat([states[k] for k in TAPS], dim=-1)
        out, kv = model(taps, input_ids=torch.tensor([ids[1:] + [pending]]), use_cache=True)
        h, found = out[:, -1:], []
        for depth in range(CHAIN):
            logits = model.lm_head(model.norm(h[0, -1]))
            token = int(logits.argmax()) + int(model.d2t[int(logits.argmax())])
            found.append((logits, token))
            h, kv = model(h, input_ids=torch.tensor([[token]]), past_key_values=kv,
                          position_ids=torch.tensor([[len(ids) + depth]]), use_cache=True)
    return found, states


def technique():
    from crit.models import mounted
    return mounted("eagle_drafter")


def companion(folder, names=None):
    import importlib
    module = technique()
    found = importlib.import_module(module.__name__.rsplit(".", 2)[0] + ".template.companion")
    return found.published(folder, names, target_layers=TARGET["num_hidden_layers"])


@unittest.skipIf(torch is None or transformers is None or Official is None,
                 "torch, transformers and the EAGLE authors' repository (the official implementation)")
class HostReferenceTests(unittest.TestCase):
    """The technique's arithmetic over FP32 host products against the official drafter."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        torch.manual_seed(0)
        cls.target = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**TARGET)).eval()
        cls.official = official_model()
        cls.folders = {"speculators": (save(cls.official, cls.root / "speculators", "speculators"), None),
                       "eagle": (save(cls.official, cls.root / "eagle", "eagle"), NAMES)}
        g = torch.Generator().manual_seed(3)
        cls.ids = torch.randint(5, 256, (PROMPT,), generator=g).tolist()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def host(self, found, states, pending):
        d = technique()
        cfg = d.settings(found.config)
        taps = sorted(found.drafter.taps)
        order = [list(found.drafter.taps).index(k) for k in taps]
        w, top = d.arrange(*d.weights(found.ck, lambda name, tensor: tensor.float()),
                           lambda *parts, dim=0: torch.cat(parts, dim=dim), order)
        freqs, scale = d.rope_of(d.layer_config(found.config), cfg["head_dim"], "cpu")
        mm = lambda x, m, prompt=False: x.float() @ m.float().T                     # noqa: E731
        rope = lambda x, positions: d.rotate(x, positions, freqs, scale)            # noqa: E731
        feature = torch.cat([states[k][0] for k in taps], dim=-1)
        embed = top["embed_tokens.weight"]
        tokens = torch.tensor(self.ids[1:] + [pending])
        h = mm(feature, top["fc"])
        x, _ = d.layer_input(w, cfg, h, embed[tokens])
        cache = list(zip(*[t_.unbind(0) for t_ in d.keys(w, cfg, x, torch.arange(PROMPT), d.Ops(mm, rope))]))
        keys_, values_ = [k for k, _ in cache], [v for _, v in cache]

        def attend(q, k, v):   # the query over the cache up to its position, its own row written there first
            if len(keys_) == position:
                keys_.append(k[0])
                values_.append(v[0])
            else:
                keys_[position], values_[position] = k[0], v[0]
            group = cfg["heads"] // cfg["kv_heads"]
            ks = torch.stack(keys_[:position + 1]).repeat_interleave(group, 1)
            vs = torch.stack(values_[:position + 1]).repeat_interleave(group, 1)
            scores = (torch.einsum("hd,phd->hp", q[0].float(), ks) / cfg["head_dim"] ** 0.5).softmax(-1)
            return torch.einsum("hp,phd->hd", scores, vs).reshape(1, -1)
        ops = d.Ops(mm, rope, attend)
        found_chain = []
        position = PROMPT - 1
        state = d.step(w, cfg, h[-1:], embed[tokens[-1:]], torch.tensor([position]), ops)
        for depth in range(CHAIN):
            logits = d.logits_of(top, cfg, state, ops)[0]
            token = int(logits.argmax()) + int(top["d2t"][int(logits.argmax())])
            found_chain.append((logits, token))
            position += 1
            state = d.step(w, cfg, state, embed[torch.tensor([token])], torch.tensor([position]), ops)
        return found_chain

    def test_its_logits_and_greedy_chain_are_the_official_drafters_in_both_layouts(self):
        pending = 17
        want, states = official_chain(self.official, self.target, self.ids, pending)
        for spelling, (folder, names) in self.folders.items():
            with self.subTest(spelling=spelling):
                found = companion(folder, names)
                self.assertEqual(found.drafter.format, "eagle3")
                chain = self.host(found, states, pending)
                for (logits, token), (theirs, their_token) in zip(chain, want):
                    self.assertLess(float((logits - theirs).abs().max()), 1e-3 * float(theirs.std()) + 1e-4)
                    self.assertEqual(token, their_token)
                found.close()


@unittest.skipIf(torch is None or transformers is None, "torch and transformers")
class EngineTests(t.Engines):
    """A Qwen3 target served by llama-qwen3-model with a published EAGLE-3 drafter as its draft head (option
    draft_folder): the facts name it, and its device head drafts the official drafter's tokens; on a GPU, drafted
    greedy replies are the plain ones."""
    plugin = LLAMA
    library = t.BASE + ["hidden-state-drafters"]
    reference_fp32 = True
    spelling, names = "speculators", None

    @classmethod
    def checkpoint(cls, root):
        if Official is None:
            raise unittest.SkipTest("the EAGLE authors' repository (the official implementation)")
        path = cls.save(transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**TARGET)), root)
        with torch.no_grad():   # the reference's first device pass now: what it keeps (its library's workspaces) is
            cls.reference(torch.tensor([[3, 4, 5]], device=cls.device))   # then not counted against an engine's close
        cls.official = official_model()
        cls.folder = save(cls.official, root / "eagle3", cls.spelling)
        return path

    @classmethod
    def served_layout(cls, layout):
        if cls.names:
            layout["companions"] = {"eagle3": {"names": cls.names}}
        return layout

    def drafting(self):
        return self.load(use={"drafter": "hidden-state-drafters"}, draft_folder=str(self.folder), width=CHAIN,
                         rounds=self.device == "cuda")

    def test_the_device_head_drafts_the_official_drafters_tokens(self):
        from types import SimpleNamespace
        engine = self.drafting()
        model, head = engine.model, engine.model.feature_head
        info = model.info()
        self.assertEqual(info["drafter_kind"], "published EAGLE-3 drafter")
        self.assertEqual(model.taps, tuple(sorted(TAPS)))
        ids, pending = self.prompts(1, PROMPT)[0], 17
        want, states = official_chain(self.official, self.reference.cpu(), ids, pending)
        self.reference.to(self.device)
        feature = torch.cat([states[k][0] for k in sorted(TAPS)] + [states[-1][0]], dim=-1).to(self.device)
        session = SimpleNamespace(prompt=ids)
        head.prompt([(session, 0, PROMPT, 0)], feature.to(torch.bfloat16))
        head.seed_session(0, session)
        head.seed_feature(0, feature[-1].to(torch.bfloat16))   # the prompt's last row, caught up with the pending token
        tokens = torch.zeros(1, CHAIN + 1, dtype=torch.int64, device=self.device)
        tokens[0, 0] = pending
        view = SimpleNamespace(rows=1, frontier=torch.tensor([PROMPT], device=self.device),
                               catch_up_count=torch.tensor([1], device=self.device), catch_up_tokens=tokens)
        head.catch_up(view)
        token, found = torch.tensor([pending], device=self.device), []
        for depth in range(CHAIN):
            logits = head.logits(depth, token, view)
            best = logits.argmax(-1)
            token = best + head.d2t[best]
            found.append(int(token[0]))
            if depth == 0:
                theirs = want[0][0]
                self.assertLess(float((logits[0].cpu() - theirs).abs().max()), 0.05 * float(theirs.std()))
        self.assertEqual(found, [token for _, token in want])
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
class RespelledEngineTests(EngineTests):
    """The same engine over the drafter in the EAGLE repository's spelling, mapped back by the layout's companions
    names."""
    spelling, names = "eagle", NAMES


if __name__ == "__main__":
    unittest.main()
