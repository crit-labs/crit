"""dflash-drafter against the official implementation, the publishers' `dflash` package (z-lab, DFlashDraftModel and
DFlash2DraftModel), on tiny random checkpoints: a Qwen3 target (transformers) and beside it a DFlash drafter (a sliding
causal layer and a full one), a DFlash 2 drafter (sliding non-causal layers, dynamic convolutions, the candidate
selector, an input scale, an output multiplier and a cap, its taps listed out of order) and a DSpine drafter (causal
DFlash layers with a code bridge after each, its refinement of the last write by the exact sender).

DSpine's own implementation runs on SGLang's CUDA kernels alone, so its reference here is composed from published
parts: the official DFlash layers (z-lab's package) run one at a time with DSpine's own plain-torch references between
them (DSpine's tests/ref_utils.py, importable as dspine_ref_utils: ref_bridge_forward, the reference its fused bridge
kernels are tested against, and ref_refine_table, its refinement table), its greedy drafts the serial chain over that
table, as DSpine's greedy chain walks it.

On the host: the technique's own arithmetic (context(), block(), candidates() and select(), the code its device head
runs) over plain FP32 products, its weights read from the drafter folder by the core's companion reader in both
checkpoint layouts (the drafter as published, and under another spelling a layout's `companions` names map back),
gives the official drafter's block rows, logits and greedy drafts for the same target taps. On an engine (llama-qwen3-
model, the CPU or a GPU): the folder named by option draft_folder is the draft head; the rows the target's prompt keeps
at the drafter's taps are transformers' hidden states there (taps:hidden-states); the head itself (the projections
slot's matrices, its cache of the prompt, its block attention) drafts the official drafter's tokens from the official
taps, in both layouts. On a GPU (drafting runs in Core's captured rounds) an engine drafting from it replies the plain
greedy tokens. The official package is not one of crit's dependencies: where it cannot be imported the tests that
compare with it skip, naming it, and the others draft from random tensors of the published names (parameters())."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from crit_models import testing as t

LLAMA = Path(__file__).resolve().parents[1]   # the model plugin these engines serve
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY
try:
    from dflash import model as official
except ImportError:   # the publishers' package, not one of crit's dependencies
    official = None
try:
    import dspine_ref_utils as spine_reference
except ImportError:   # DSpine's published plain-torch references (its tests/ref_utils.py)
    spine_reference = None

TARGET = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, rms_norm_eps=1e-6,
              tie_word_embeddings=False)
COMMON = dict(vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, rms_norm_eps=1e-6,
              rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}, num_target_layers=4,
              use_sliding_window=True, max_window_layers=2)
FORMATS = {
    "dflash": dict(COMMON, architectures=["DFlashDraftModel"], layer_types=["sliding_attention", "full_attention"],
                   sliding_window=6, dflash_config={"block_size": 4, "mask_token_id": 3, "target_layer_ids": [0, 2]}),
    "dflash2": dict(COMMON, architectures=["DFlash2DraftModel"], layer_types=["sliding_attention"] * 2,
                    sliding_window=5, is_causal=False,
                    dflash_config={"block_size": 5, "mask_token_id": 4, "target_layer_ids": [2, 0],
                                   "conv_kernel_size": 2, "conv_group_size": 8, "selector_rank": 8,
                                   "selector_top_k": 4, "input_embedding_scale": 1.25, "output_multiplier": 0.75,
                                   "final_logit_softcapping": 8.0}),
    "dspine": dict(COMMON, architectures=["DSpineDraftModel"], layer_types=["sliding_attention"] * 2,
                   sliding_window=5, is_causal=True, block_size=5,
                   code_bridge_second_pass={"mode": "serial_table", "first_exact": 1, "head_topk": 4},
                   dflash_config={"mask_token_id": 4, "target_layer_ids": [0, 2], "draft_block_causal": True,
                                  "selected_prefix_code_bridge": {"code_size": 16, "rank": 8, "eps": 1e-6,
                                                                  "kappa": 10.0},
                                  "selected_prefix_feature_layers": [1, 2], "selected_prefix_terminal": False,
                                  "selected_prefix_feature_write_mode": "independent",
                                  "selected_prefix_feature_writes": True,
                                  "selected_prefix_last_write_refine": {"head_topk": 4, "kind": "exact_sender",
                                                                        "version": 1, "weight": 1.0}}),
}
CODE, RANK, TOPK = 16, 8, 4   # the DSpine bridge's code size and rank, its refinement's candidates
# Another spelling of the drafter's tensors, and the `companions` names rules a layout serving it carries.
SPELLING = [["^layers\\.", "draft.blocks."], ["^fc\\.", "draft.fuse."], ["^candidate_selector\\.", "draft.select."],
            ["^(hidden_norm|norm)\\.", "draft.\\1."]]
NAMES = [["^draft\\.blocks\\.", "layers."], ["^draft\\.fuse\\.", "fc."], ["^draft\\.select\\.", "candidate_selector."],
         ["^draft\\.", ""]]
PROMPT = 20   # longer than the sliding windows
REFERENCES = ("the publishers' dflash package (the official implementation) and DSpine's plain-torch references "
              "(dspine_ref_utils)")


def parameters(fmt):
    """[(name, tensor)] of a drafter's parameters as the official package names them, for where it is not installed."""
    c = FORMATS[fmt]
    own, hidden, inner, vocab = c["dflash_config"], c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    q, kv = (c[n] * c["head_dim"] for n in ("num_attention_heads", "num_key_value_heads"))
    shapes = {"fc.weight": (hidden, hidden * len(own["target_layer_ids"])), "hidden_norm.weight": (hidden,),
              "norm.weight": (hidden,)}
    layer = {"input_layernorm.weight": (hidden,), "post_attention_layernorm.weight": (hidden,),
             "self_attn.q_proj.weight": (q, hidden), "self_attn.k_proj.weight": (kv, hidden),
             "self_attn.v_proj.weight": (kv, hidden), "self_attn.o_proj.weight": (hidden, q),
             "self_attn.q_norm.weight": (c["head_dim"],), "self_attn.k_norm.weight": (c["head_dim"],),
             "mlp.gate_proj.weight": (inner, hidden), "mlp.up_proj.weight": (inner, hidden),
             "mlp.down_proj.weight": (hidden, inner)}
    if fmt == "dflash2":
        taps, groups, rank = own["conv_kernel_size"], hidden // own["conv_group_size"], own["selector_rank"]
        for part in ("attention_conv", "mlp_conv"):
            layer[f"{part}.base_kernel"] = (2, taps, hidden)
            layer[f"{part}.kernel_projection.weight"] = (2 * taps * groups, hidden)
        shapes["candidate_selector.hidden_projection.weight"] = (rank, hidden)
        for side in ("predecessor", "successor"):
            shapes[f"candidate_selector.{side}_codebook.weight"] = (vocab, rank)
    for i in range(c["num_hidden_layers"]):
        shapes.update({f"layers.{i}.{name}": shape for name, shape in layer.items()})
    return [(name, torch.zeros(shape)) for name, shape in shapes.items()]


def randomize(named, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in named:
            if "norm" in name and name.endswith(".weight"):
                parameter.copy_(1.0 + torch.randn(parameter.shape, generator=g) * 0.1)
            elif name.endswith("base_kernel"):
                parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.3)
            elif "codebook" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.5)
            else:
                parameter.copy_(torch.randn(parameter.shape, generator=g) * parameter.shape[-1] ** -0.5)
            parameter.copy_(parameter.to(torch.bfloat16).float())   # the values its checkpoint stores


def drafter(fmt, root, seed=7):
    """(the official drafter in FP32, or None where its package is not installed; its folder) under root/fmt, written as
    the publisher writes it: config.json, BF16 model.safetensors (the selector's codebooks without a .weight suffix)."""
    from safetensors.torch import save_file
    model = None
    if official is not None:
        config = transformers.Qwen3Config(**{k: v for k, v in FORMATS[fmt].items() if k != "block_size"})
        model = (official.DFlash2DraftModel if fmt == "dflash2" else official.DFlashDraftModel)(config)
    named = parameters(fmt) if model is None else model.named_parameters()
    randomize(named, seed)
    folder = root / fmt
    folder.mkdir(parents=True)
    tensors = {re.sub(r"(_codebook)\.weight$", r"\1", name): tensor.to(torch.bfloat16).contiguous()
               for name, tensor in (named if model is None else model.state_dict().items())}
    if fmt == "dspine":   # the code bridge beside the DFlash layers, its versions 1 and its terminal projection zero
        g = torch.Generator().manual_seed(seed + 1)
        hidden, layers, vocab = COMMON["hidden_size"], COMMON["num_hidden_layers"], COMMON["vocab_size"]

        def rnd(*shape):
            return (torch.randn(*shape, generator=g) * shape[-1] ** -0.5).to(torch.bfloat16)
        bridge = {"codebook": rnd(vocab, CODE) * 4, "early_read_weights": rnd(layers - 1, CODE, hidden),
                  "read_weight": rnd(CODE, hidden), "feature_write_weights": rnd(layers, hidden, RANK) * 3,
                  "gate.weight": rnd(RANK, CODE), "gate.bias": rnd(RANK) * 0.1,
                  "predecessor_gate.weight": rnd(RANK, CODE), "prev.weight": rnd(RANK, CODE),
                  "out.weight": torch.zeros(CODE, RANK, dtype=torch.bfloat16)}
        if model is not None:
            model.block_size, model.bridge = FORMATS[fmt]["block_size"], bridge
        tensors.update({f"selected_prefix_bridge.{name}": t.contiguous() for name, t in bridge.items()})
        one = torch.ones((), dtype=torch.int64)
        tensors.update({"selected_prefix_bridge.independent_write_version": one,
                        "selected_prefix_bridge.terminal_disabled_version": one.clone(),
                        "draft_block_causal_version": one.clone(), "last_write_refine_version": one.clone()})
    save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(FORMATS[fmt] | {"model_type": "qwen3"}), encoding="utf-8")
    return None if model is None else model.float().eval(), folder


def respell(folder, out):
    """The drafter folder with its tensors under SPELLING."""
    import shutil
    from safetensors.torch import load_file, save_file
    shutil.copytree(folder, out)
    for file in out.glob("*.safetensors"):
        tensors = {}
        for name, tensor in load_file(str(file)).items():
            for pattern, replacement in SPELLING:
                name = re.sub(pattern, replacement, name)
            tensors[name] = tensor
        save_file(tensors, str(file), metadata={"format": "pt"})
    return out


def spine_drafts(model, target, ids, anchor, states):
    """The DSpine drafter's first block after the prompt `ids`, composed from published references: the official
    DFlash layers one at a time with DSpine's ref_bridge_forward after each writing layer, then its ref_refine_table
    and the serial chain over it. (rows, the refined logits of each draft row after the drafted token before it, the
    greedy drafts)."""
    from types import SimpleNamespace
    from transformers import DynamicCache
    cfg = FORMATS["dspine"]
    b = cfg["block_size"]
    br = {name: t.float() for name, t in model.bridge.items()}
    bridge = SimpleNamespace(block_size=b, rank=RANK, eps=1e-6, code_size=CODE, codebook=br["codebook"],
                             layer_read_weight=lambda i: br["read_weight"] if i == len(model.layers) - 1 else
                             br["early_read_weights"][i], gate=SimpleNamespace(bias=br["gate.bias"]),
                             packed_weight=torch.cat([br["gate.weight"], br["predecessor_gate.weight"],
                                                      br["prev.weight"]]),
                             feature_write_weights=br["feature_write_weights"])
    taps = official.extract_context_feature(states, model.target_layer_ids)
    block_ids = torch.tensor([[anchor] + [cfg["dflash_config"]["mask_token_id"]] * (b - 1)])
    x = target.get_input_embeddings()(block_ids)
    positions = torch.arange(len(ids) + b)[None]
    cache = DynamicCache(config=model.config)
    context = model.hidden_norm(model.fc(taps))
    embeddings = model.rotary_emb(x, positions)
    stash = {}
    for i, layer in enumerate(model.layers):
        x = layer(hidden_states=x, target_hidden=context, position_ids=positions, past_key_value=cache,
                  use_cache=True, position_embeddings=embeddings)
        last = i == len(model.layers) - 1
        norm = model.norm if last else model.layers[i + 1].input_layernorm
        normed, out = spine_reference.ref_bridge_forward(
            bridge, x[0], None, block_ids[0], i, SimpleNamespace(variance_epsilon=norm.variance_epsilon,
                                                                 weight=norm.weight), stash if last else None)
        x = normed[None] if last else out[None]
    rows = x[0, 1:]
    head = target.lm_head.weight.float()
    cand = torch.topk(rows @ head.T, TOPK, dim=-1).indices.sort(dim=-1).values
    table = spine_reference.ref_refine_table(
        stash["raw"], stash["rms"], stash["packed"][:, :RANK], torch.tensor([anchor]), cand, br["codebook"],
        br["predecessor_gate.weight"], br["prev.weight"], br["gate.bias"], br["feature_write_weights"][-1],
        model.norm.weight.float(), head, model.norm.variance_epsilon, b)
    drafts, sender, logits = [], 0, []
    for i in range(b - 1):   # the serial chain: each row read at the candidate its predecessor chose
        scores = table[i, sender]
        logits.append(scores)
        sender = int(scores.argmax())
        drafts.append(int(cand[i, sender]))
    return rows, (torch.stack(logits).float(), cand), drafts, states


def official_drafts(model, target, ids, anchor):
    """The official drafter's first block after a prompt `ids`: (block rows 1 .. B - 1 [B - 1][hidden], logits
    [B - 1][vocab], greedy drafts), its taps the target's hidden states (transformers, FP32). DSpine's: spine_drafts'."""
    from transformers import DynamicCache
    if hasattr(model, "bridge"):
        with torch.no_grad():
            states = target(torch.tensor([ids]), output_hidden_states=True).hidden_states
            return spine_drafts(model, target, ids, anchor, states)
    with torch.no_grad():
        states = target(torch.tensor([ids]), output_hidden_states=True).hidden_states
        taps = official.extract_context_feature(states, model.target_layer_ids)
        b = model.block_size
        block = torch.tensor([[anchor] + [model.mask_token_id] * (b - 1)])
        scale = float(official._draft_value(model.config, "input_embedding_scale", 1.0))
        noise = target.get_input_embeddings()(block) * scale
        cache = DynamicCache(config=model.config)
        hidden = model(target_hidden=taps, noise_embedding=noise, position_ids=torch.arange(len(ids) + b)[None],
                       past_key_values=cache, use_cache=True)[:, 1:]
        logits = model.compute_logits(hidden, target.lm_head)
        if isinstance(model, official.DFlash2DraftModel):
            drafts = model.propose(hidden, block[:, 0], target.lm_head, 0.0)[0]
        else:
            drafts = logits.argmax(-1)
    return hidden[0], logits[0], drafts[0].tolist(), states


def technique():
    from crit.models import mounted as mount
    return mount("dflash_drafter")


def companion(folder, names=None):
    from crit.models import mounted as mount
    import importlib
    module = mount("dflash_drafter")
    found = importlib.import_module(module.__name__.rsplit(".", 2)[0] + ".template.companion")
    return found.published(folder, names, target_layers=TARGET["num_hidden_layers"])


@unittest.skipIf(torch is None or transformers is None or official is None or spine_reference is None,
                 "torch, transformers, " + REFERENCES)
class HostReferenceTests(unittest.TestCase):
    """The technique's arithmetic over FP32 host products against the official drafters."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        torch.manual_seed(0)
        cls.target = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**TARGET)).eval()
        randomize(cls.target.named_parameters(), 5)
        cls.drafters = {fmt: drafter(fmt, cls.root) for fmt in FORMATS}
        g = torch.Generator().manual_seed(3)
        cls.ids = torch.randint(5, 256, (PROMPT,), generator=g).tolist()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def host(self, found, states, anchor):
        """The technique's arithmetic on the host for the block after the prompt: (rows, logits, greedy drafts)."""
        d = technique()
        cfg = d.settings(found.config)
        second = found.drafter.format == "dflash2"
        taps = sorted(found.drafter.taps)
        order = [list(found.drafter.taps).index(k) for k in taps]
        per, top = d.arrange(*d.weights(found.ck, cfg, lambda name, tensor: tensor.float(), second),
                             lambda *parts, dim=0: torch.cat(parts, dim=dim), order)
        freqs, scale = d.rope_of(found.config, cfg["head_dim"], "cpu")
        rope = lambda x, positions: d.rotate(x, positions, freqs, scale)   # noqa: E731
        ops = d.Ops(lambda x, w, prompt=False: x.float() @ w.float().T, rope)
        feature = torch.cat([states[k][0] for k in taps], dim=-1)          # the target's rows at the taps, in order
        cache = d.context(per, top, cfg, feature, torch.arange(PROMPT), ops)
        b = cfg["block"]
        positions = torch.arange(PROMPT, PROMPT + b)

        def attend(i, q, k, v):   # the reference's masks over the prompt's cache and the block's own rows
            keys = torch.cat([cache[i][0], k[0]]).float()
            values = torch.cat([cache[i][1], v[0]]).float()
            at = torch.arange(PROMPT + b)[None, :]
            query = positions[:, None]
            allowed = (at <= (query if d.causal(cfg, i) else PROMPT + b - 1)).expand(b, PROMPT + b)
            if d.window(cfg, i):
                allowed = allowed & (query - at < d.window(cfg, i))
            group = cfg["heads"] // cfg["kv_heads"]
            keys, values = keys.repeat_interleave(group, 1), values.repeat_interleave(group, 1)
            scores = torch.einsum("bhd,phd->hbp", q[0].float(), keys) / cfg["head_dim"] ** 0.5
            scores = scores.masked_fill(~allowed[None], float("-inf")).softmax(-1)
            return torch.einsum("hbp,phd->bhd", scores, values).reshape(1, b, -1)
        ops.attend = attend
        x = self.target.get_input_embeddings()(torch.tensor([[anchor] + [cfg["mask"]] * (b - 1)])) * cfg["embed_scale"]
        with torch.no_grad():
            stash = {}
            rows = d.block(per, top, cfg, x.float(), positions[None], ops, torch.tensor([anchor]), stash)[:, 1:]
            logits = d.capped(cfg, rows[0] @ self.target.lm_head.weight.float().T)
            if cfg["bridge"] is not None:   # DSpine: each draft row refined after the token before it
                raw, scale, q = stash["last"]
                ids = torch.topk(logits, cfg["bridge"]["head_topk"], dim=-1).indices.sort(dim=-1).values
                drafts, previous, found = [], torch.tensor([anchor]), []
                for depth in range(b - 1):
                    row = d.refined(top, cfg, raw[:, 1 + depth], scale[:, 1 + depth], q[:, 1 + depth], previous, ops)
                    scores = (row @ self.target.lm_head.weight.float().T)[0, ids[depth]]
                    found.append(scores)
                    previous = ids[depth, scores.argmax()][None]
                    drafts.append(int(previous))
                return rows[0], (torch.stack(found), ids), drafts
            if not second:
                return rows[0], logits, logits.argmax(-1).tolist()
            unary, ids, projected = d.candidates(top, cfg, rows, logits[None], ops)
            drafts, previous = [], torch.tensor([anchor])
            for depth in range(b - 1):
                scores = d.select(top, unary[:, depth], ids[:, depth], projected[:, depth], previous, logits.shape[-1])
                previous = scores.argmax(-1)
                drafts.append(int(previous))
        return rows[0], logits, drafts

    def test_its_block_rows_logits_and_drafts_are_the_official_drafters_in_both_layouts(self):
        anchor = 17
        for fmt, (model, folder) in self.drafters.items():
            want_rows, want_logits, want_drafts, states = official_drafts(model, self.target, self.ids, anchor)
            respelled = respell(folder, self.root / f"respelled-{fmt}")
            for where, names in ((folder, None), (respelled, NAMES)):
                with self.subTest(format=fmt, folder=where.name):
                    found = companion(where, names)
                    self.assertEqual(found.drafter.format, fmt)
                    rows, logits, drafts = self.host(found, states, anchor)
                    self.assertLess(float((rows - want_rows).abs().max()), 1e-4)
                    theirs = want_logits
                    if fmt == "dspine":   # the refined candidates' logits, and the candidates
                        (logits, ids), (theirs, their_ids) = logits, want_logits
                        self.assertTrue(torch.equal(ids, their_ids))
                    self.assertLess(float((logits - theirs).abs().max()), 1e-3 * float(theirs.std()) + 1e-4)
                    self.assertEqual(drafts, want_drafts)
                    found.close()


@unittest.skipIf(torch is None or transformers is None, "torch and transformers")
class EngineTests(t.Engines):
    """A Qwen3 target served by llama-qwen3-model with a published DFlash drafter as its draft head (option
    draft_folder): the facts name it, the prompt keeps transformers' hidden states at its taps, and its device head
    drafts the official drafter's tokens; on a GPU, drafted greedy replies are the plain ones."""
    plugin = LLAMA
    library = t.BASE + ["hidden-state-drafters"]
    reference_fp32 = True
    names = None   # the layout's companions names, where the class serves a respelled drafter

    @classmethod
    def checkpoint(cls, root):
        path = cls.save(transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**TARGET)), root)
        with torch.no_grad():   # the reference's first device pass now: what it keeps (its library's workspaces) is
            cls.reference(torch.tensor([[3, 4, 5]], device=cls.device))   # then not counted against an engine's close
        cls.drafters = {}
        for fmt in FORMATS:
            model, folder = drafter(fmt, root / "drafters")
            cls.drafters[fmt] = (model, respell(folder, root / "respelled" / fmt) if cls.names else folder)
        return path

    @classmethod
    def served_layout(cls, layout):
        if cls.names:
            layout["companions"] = {fmt: {"names": cls.names} for fmt in FORMATS}
        return layout

    def drafting(self, fmt, **options):
        b = FORMATS[fmt].get("block_size") or FORMATS[fmt]["dflash_config"]["block_size"]
        return self.load(use={"drafter": "hidden-state-drafters"}, draft_folder=str(self.drafters[fmt][1]),
                         width=b - 1, rounds=self.device == "cuda", **options)

    def test_the_folder_is_the_draft_head_and_its_taps_are_the_residual_stream(self):
        for fmt in FORMATS:
            with self.subTest(format=fmt):
                engine = self.drafting(fmt)
                model, info = engine.model, engine.model.info()
                self.assertEqual(info["drafter_kind"], {"dflash2": "published DFlash 2 drafter",
                                                        "dspine": "published DSpine drafter"}.get(
                                                            fmt, "published DFlash drafter"))
                self.assertEqual(Path(info["draft_folder"]).resolve(), self.drafters[fmt][1].resolve())
                taps = sorted(i + 1 for i in FORMATS[fmt]["dflash_config"]["target_layer_ids"])
                self.assertEqual(model.taps, tuple(taps))
                kept = []   # the prompt's feature rows, of its eager chunks and of its captured ones
                prompt, chunks = model.feature_head.prompt, model.prompts
                model.feature_head.prompt = lambda rows, hidden: (kept.append(hidden.float().cpu()),
                                                                  prompt(rows, hidden))[1]
                if chunks is not None:
                    run = chunks.run

                    def tapped(sequence, first, inputs, *args, **options):
                        found = run(sequence, first, inputs, *args, **options)
                        if found is not None and model.chunk_rows:   # else the head's prompt() reads them above
                            kept.append(found[0][:len(inputs)].float().cpu())
                        return found
                    chunks.run = tapped
                ids = self.prompts(1, PROMPT)[0]
                engine.generate(ids, 1, stop_tokens=[], sampling=GREEDY)
                model.feature_head.prompt = prompt
                if chunks is not None:
                    del chunks.run
                with torch.no_grad():
                    states = self.reference(torch.tensor([ids], device=self.device), output_hidden_states=True)
                feature = torch.cat(kept)
                width = model.hidden
                for j, k in enumerate(taps):   # BF16 rows of the engine against transformers' FP32 states
                    want = states.hidden_states[k][0].float().cpu()
                    found = feature[:, j * width:(j + 1) * width]
                    self.assertLess(float((found - want).norm() / want.norm()), 0.02, (fmt, k))
                engine.close()
                self.engines.remove(engine)

    @unittest.skipIf(official is None or spine_reference is None, REFERENCES)
    def test_the_device_head_drafts_the_official_drafters_tokens(self):
        from types import SimpleNamespace
        anchor = 17
        for fmt in FORMATS:
            with self.subTest(format=fmt):
                engine = self.drafting(fmt)
                model, head = engine.model, engine.model.feature_head
                official_model = self.drafters[fmt][0]
                ids = self.prompts(1, PROMPT)[0]
                reference = self.reference.cpu()
                want_rows, want_logits, want_drafts, states = official_drafts(official_model, reference, ids, anchor)
                self.reference.to(self.device)
                taps = sorted(model.taps)
                feature = torch.cat([states[k][0] for k in taps] + [states[-1][0]], dim=-1).to(self.device)
                session = SimpleNamespace(prompt=ids)
                head.prompt([(session, 0, PROMPT, 0)], feature.to(torch.bfloat16))
                head.seed_session(0, session)
                view = SimpleNamespace(rows=1, frontier=torch.tensor([PROMPT], device=self.device),
                                       catch_up_count=torch.tensor([0], device=self.device))
                tokens, drafts = torch.tensor([anchor], device=self.device), []
                for depth in range(len(want_drafts)):
                    logits = head.logits(depth, tokens, view)
                    if depth == 0 and fmt == "dflash":
                        spread = float(want_logits.std())
                        self.assertLess(float((head.base[0].cpu() - want_logits).abs().max()), 0.05 * spread)
                    tokens = logits.argmax(-1)
                    drafts.append(int(tokens[0]))
                self.assertEqual(drafts, want_drafts)
                engine.close()
                self.engines.remove(engine)

    def test_the_heads_fused_steps_are_the_torch_forms(self):
        # The head's elementwise steps run through the norms slot and crit's kernel row-ops (one launch each where
        # the kernels load): each is the FP32 arithmetic of the torch form the host reference runs.
        d = technique()
        g = torch.Generator().manual_seed(5)

        def rnd(*shape):
            return torch.randn(*shape, generator=g).to(self.device)

        def close(got, want):
            self.assertEqual(got.dtype, torch.float32)
            torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
        for fmt in FORMATS:
            with self.subTest(format=fmt):
                engine = self.drafting(fmt)
                head = engine.model.feature_head
                cfg, ops = head.cfg, head._ops()
                plain = d.Ops(head._mm, head._rope)
                rows, b, hidden, dim, eps = 2, cfg["block"], cfg["hidden"], cfg["head_dim"], cfg["eps"]
                x, weight = rnd(rows, b, hidden) * 3, rnd(hidden).abs() + 0.5
                close(ops.norm(x, weight, eps), plain.norm(x, weight, eps))
                packed = rnd(rows * b, (cfg["heads"] + 2 * cfg["kv_heads"]) * dim)    # a product's rows: q | k | v
                wide = cfg["heads"] * dim
                q = packed[:, :wide].reshape(-1, cfg["heads"], dim)
                k = packed[:, wide:wide + cfg["kv_heads"] * dim].reshape(-1, cfg["kv_heads"], dim)
                q_weight, k_weight = rnd(dim).abs() + 0.5, rnd(dim).abs() + 0.5
                positions = torch.arange(900, 900 + rows * b, device=self.device)
                close(ops.norm_rope(k, k_weight, eps, positions), plain.norm_rope(k, k_weight, eps, positions))
                found = ops.norm_rope_pair(q, k, q_weight, k_weight, eps, positions)
                for got, want in zip(found, plain.norm_rope_pair(q, k, q_weight, k_weight, eps, positions)):
                    close(got, want)
                if cfg["conv"]:
                    group, taps = cfg["group"], cfg["conv"]
                    dynamic = rnd(rows, b, 2 * taps * (hidden // group)).view(rows, b, 2, taps, hidden // group)
                    base = rnd(2, taps, hidden)
                    for half in (0, 1):
                        close(ops.conv(x, dynamic[:, :, half], base[half], group),
                              plain.conv(x, dynamic[:, :, half], base[half], group))
                    if self.device == "cuda" and head.ops is not None:
                        self.assertTrue(head.fused_conv)   # the kernel's convolution, not the torch form
                engine.close()
                self.engines.remove(engine)

    def test_drafted_greedy_replies_are_the_plain_ones(self):
        if self.device != "cuda":
            self.skipTest("drafting runs in Core's captured rounds, on a GPU")
        prompts = self.prompts(3, 30)
        plain = [self.engine.generate(p, 24, stop_tokens=[], sampling=GREEDY)[0] for p in prompts]
        for fmt in FORMATS:
            with self.subTest(format=fmt):
                engine = self.drafting(fmt)
                found = [engine.generate(p, 24, stop_tokens=[], sampling=GREEDY) for p in prompts]
                self.assertEqual([tokens for tokens, _ in found], plain)
                for tokens, result in found:
                    self.assertEqual(sum(result["accepted"]) + result["rounds"], len(tokens) - 1)
                engine.close()
                self.engines.remove(engine)


@unittest.skipIf(torch is None or transformers is None, "torch and transformers")
class RespelledEngineTests(EngineTests):
    """The same engines over drafters whose tensors are spelled otherwise, mapped back by the layout's companions
    names."""
    names = NAMES


if __name__ == "__main__":
    unittest.main()
