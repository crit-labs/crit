"""DFly, the drafter Tencent publishes with Hy4 models (the `dfly_layers` of a release, or a GGUF of its own beside the
checkpoint), as the model's device draft head: a few decoder layers that fill a whole block of drafts in one pass, each
reading the target's own cached rows at the positions the target's indexer picked, then a chain of low-rank corrections
that gives each draft the token before it.

Its arithmetic, as vLLM's hy_v4 speculator runs it (models/hy_v4/nvidia/dfly.py and common/dfly_speculator.py), P the
pending token's position (not yet in the target's cache), h the target's final-normed row at P - 1:

    block     rows at P .. P + n - 1 (n: the drafts of a round, `slots` at most): x = embed([pending, mask, mask, ...]);
              f = eh([enorm(x_0) | hnorm(h)]); x_i += gate_i * f for the first rows (fuse012: rows 0, 1 and 2)
    layer k   a decoder layer: x += post_norm(attention(input_norm(x))); x += down(silu(gate(y)) * up(y)),
              y = post_attention_norm(x). The attention is the target's latent attention (its sinks and output gate) with
              the drafter's own matrices; it reads the rows the target's layer target_kv_layers[k] caches, at the
              positions that layer's indexer picked for the token at P - 1, and the block's own rows up to each query,
              which it writes into the same pool at P .. (positions the target's verify writes again)
    logits    head(norm(x)_d) + out(scale_d * down(silu(gate(c)) * up(c))), c = [hnorm(norm(x)_d) | enorm(embed(t_d))],
              t_d the token before draft d (the pending token, then each draft)

The target's picks of a round are kept from its verify, a list a column. After a prompt there is none for the last
token: the first round reads the latest groups instead (every position, below the indexer's budget), which can only
change that round's drafts. The drafter only proposes: the target verifies every draft, so its precision (its matrices
through the projections slot's draft encoding, mtp_encode) and its picks change which drafts are kept, never what a
request emits. The release's confidence head is not read."""
import weakref

from ..core.latent_attention.latent_attention import LatentAttention
from ..core.template.blocks import Context

CORRECTION, FUSION = "logit_correction.", "mtp_fusion."
GATES = ("gate", "gate1", "gate2")   # fuse012's, one a row; slot0 has the first alone
ELEMENT = {"nvfp4": 0.5 + 1 / 16, "fp8": 1.0, "bf16": 2.0}   # a matrix element's bytes as the draft encoding holds it
MATRICES = ("_proj.weight", "_mqa.weight")


def settings(config):
    """The drafter's shape from its config (vLLM's derived hy_v4_dfly config: the target's text config with the
    release's dfly_* keys in place, their prefix dropped)."""
    problems = []
    for key, allowed in (("mlp_type", ("dense",)), ("mtp_fusion", ("slot0", "fuse012")), ("attn_causal", (True,)),
                         ("sample_from_anchor", (True,)), ("has_own_lm_head", (False,)),
                         ("enable_hidden_correction", (False,)), ("enable_logit_correction", (True,)),
                         ("context_local_window", (None, 0))):
        if config.get(key, allowed[0]) not in allowed:
            problems.append(f"{key} {config[key]!r}")
    found = {"layers": int(config["num_hidden_layers"]), "hidden": int(config["hidden_size"]),
             "mask": int(config["mask_token_id"]), "eps": float(config.get("rms_norm_eps") or 1e-5),
             "sources": [int(i) for i in config["target_kv_layers"]], "gates": GATES[:1],
             "slots": int(config.get("logit_correction_num_slots") or 0), "problems": problems}
    if config.get("mtp_fusion") == "fuse012":
        found["gates"] = GATES
    if list(config.get("target_index_layer") or found["sources"]) != found["sources"]:
        problems.append("picks of other layers than the ones it reads")
    if len(set(found["sources"])) != found["layers"]:
        problems.append(f"{found['layers']} layers over target layers {found['sources']}")
    if found["slots"] < 1:
        problems.append("no logit_correction_num_slots")
    return found


class _Matrices:
    """The drafter's matrices as LatentAttention asks a model for its own: read from the companion, held by the
    projections slot in the draft encoding."""

    def __init__(self, ck, hold):
        self.ck, self.hold = ck, hold

    def has(self, base):
        return base + ".weight" in self.ck

    def rows(self, base):
        return self.ck.shape(base + ".weight")[0]

    def format(self, base):
        return "bf16"

    def bias(self, bases):
        return None

    def load(self, bases, role=None):
        return self.hold([base + ".weight" for base in bases])


class _Reader:
    """The target model as a mixer reads it, with the drafter's tensors in place of the target's."""

    def __init__(self, model, ck, hold):
        self._model, self.ck, self.matrices = model, ck, _Matrices(ck, hold)

    def __getattr__(self, name):
        return getattr(self._model, name)


class DflyHead:
    """The drafter as the model's draft head over round slots 0 .. rows - 1 (draft:head-device)."""

    def __init__(self, model, companion, cfg, rows, widest):
        from crit_plugins.device import RoundBatch
        torch = self.torch = model.torch
        # The model weakly: the round driver and the drafter keep this head
        self.m, self.cfg, self.rows, self.cols = weakref.proxy(model), cfg, rows, widest + 1
        dev, ck = model.device, companion.ck
        encode = None if model.options["mtp_encode"] == "bf16" else model.options["mtp_encode"]

        def hold(names):
            stacked = torch.cat([ck.get(name, dev).to(torch.bfloat16) for name in names])
            return model.proj.load({"weight": stacked.contiguous()}, "bf16", role="draft", encode=encode)

        def norm(name):
            return ck.get(name, dev).float()
        reader = _Reader(self.m, ck, hold)
        self.per = []
        for i, source in enumerate(cfg["sources"]):
            at, target = f"model.layers.{i}.", model.decoder[source].mixer
            mixer = LatentAttention(reader, source, at + "self_attn.", {"output_gate": "sigmoid"})
            if (mixer.pool, mixer.rank, mixer.rotary) != (target.pool, target.rank, target.rotary):
                raise ValueError(f"hy4flash: the drafter's layer {i} reads other rows than layer {source} caches")
            self.per.append({"mixer": mixer, "target": weakref.proxy(target),
                             "input": norm(at + "input_layernorm.weight"),
                             "post": norm(at + "post_self_attn_layernorm.weight"),
                             "mlp": norm(at + "post_attention_layernorm.weight"),
                             "gate_up": hold([at + "mlp.gate_proj.weight", at + "mlp.up_proj.weight"]),
                             "down": hold([at + "mlp.down_proj.weight"])})
        self.pool = self.per[0]["mixer"].pool
        self.norm = norm("model.norm.weight")
        self.fuse = {"enorm": norm(FUSION + "enorm.weight"), "hnorm": norm(FUSION + "hnorm.weight"),
                     "eh": hold([FUSION + "eh_proj.weight"]),
                     "gates": [norm(FUSION + g) for g in GATES if g in cfg["gates"]]}
        self.correct = {"hnorm": norm(CORRECTION + "hidden_norm.weight"),
                        "enorm": norm(CORRECTION + "embed_norm.weight"),
                        "gate_up": hold([CORRECTION + "gate_proj.weight", CORRECTION + "up_proj.weight"]),
                        "down": hold([CORRECTION + "down_proj.weight"]), "out": hold([CORRECTION + "out_proj.weight"]),
                        "scale": norm(CORRECTION + "slot_scale")}
        self.block = min(widest, cfg["slots"])   # the rows a block pass fills: one a draft
        # Device state, allocated once (captured rounds read and write it in place).
        long = dict(dtype=torch.int64, device=dev)
        self.features = torch.zeros(rows, self.cols, model.hidden, dtype=torch.bfloat16, device=dev)
        self.drafts = torch.zeros(rows, self.block, model.hidden, dtype=torch.bfloat16, device=dev)
        self.base = torch.zeros(rows, self.block, model.vocabulary, dtype=torch.float32, device=dev)
        self.mask = torch.tensor([cfg["mask"]], **long)
        self.batch = RoundBatch(rows, max(self.block - 1, 0), dev)
        first = self.per[0]["target"]
        self.sparse = first.sparse
        if self.sparse:
            self.group, self.top = first.block, first.top
            # the picks of every verify column a target layer, its own group last; fresh: slots with no verify yet
            self.picks = torch.full((len(self.per), rows, self.cols, self.top + 1), -1, dtype=torch.int32, device=dev)
            self.fresh = torch.ones(rows, dtype=torch.bool, device=dev)
            self.latest = torch.arange(self.top + 1, **long)
            # the groups past the last token's own that a block's rows reach
            self.after = torch.arange(1, (self.block + self.group - 1) // self.group + 1, **long)
            self.place = torch.arange(self.top + 1 + self.after.shape[0], **long)
            for w in self.per:
                w["target"].keeps_picks = True

    # -- the block pass --------------------------------------------------------------------------------------------------
    def _rms(self, x, weight):
        return self.m.norms.rms_norm(x, weight, self.cfg["eps"], out_dtype=self.torch.bfloat16)

    def _swiglu(self, x, gate_up, down, ctx):
        gate, up = ctx.mm(x, gate_up).float().chunk(2, dim=-1)
        return ctx.mm((self.torch.nn.functional.silu(gate) * up).to(x.dtype), down)

    def lists(self, k, last, frontier, n):
        """Layer k's block lists of the block's rows, [rows * n][top + 1 + after] int32: the groups the target's layer
        picked for the token before the pending one, its own last (the latest groups where no verify picked any), then
        the groups the block's rows lie in up to each row's; -1 past them."""
        torch, rows = self.torch, frontier.shape[0]
        own = (frontier - 1).clamp(min=0) // self.group
        latest = (own[:, None] - self.top).clamp(min=0) + self.latest
        latest = torch.where(latest <= own[:, None], latest, -1).to(torch.int32)
        kept = self.picks[k, :rows].gather(1, last[:, None, None].expand(rows, 1, self.top + 1)).squeeze(1)
        kept = torch.where(self.fresh[:rows, None], latest, kept)
        count = (kept >= 0).sum(dim=1, keepdim=True)
        wide = torch.cat([kept, kept.new_full((rows, self.after.shape[0]), -1)], dim=1)
        # column c past the picks holds the (c - count + 1)-th group after the token's own
        further = own[:, None] + (self.place - count) + 1
        query = (frontier[:, None] + self.place[:n]) // self.group
        reached = (self.place >= count)[:, None] & (further[:, None] <= query[:, :, None])
        return torch.where(reached, further[:, None].to(torch.int32),
                           torch.where((self.place < count)[:, None], wide[:, None], -1)).reshape(rows * n, -1).contiguous()

    def _pass(self, embedded, h, last, frontier, n, ctx):
        """The block's final-normed rows, [rows * n][hidden] BF16."""
        torch, m, rows = self.torch, self.m, frontier.shape[0]
        x = embedded.float().view(rows, n, -1)
        fused = ctx.mm(torch.cat([self._rms(embedded.view(rows, n, -1)[:, 0].contiguous(), self.fuse["enorm"]),
                                  self._rms(h, self.fuse["hnorm"])], dim=-1), self.fuse["eh"]).float()
        gates = self.fuse["gates"][:n]
        head = [x[:, i:i + 1] + (gate * fused)[:, None] for i, gate in enumerate(gates)]
        x = torch.cat(head + [x[:, len(gates):]], dim=1).view(rows * n, -1)
        bf16 = torch.bfloat16
        for k, w in enumerate(self.per):
            mixer, y = w["mixer"], self._rms(x.to(bf16), w["input"])
            mixer.write(y, ctx)
            listed = {"blocks": self.lists(k, last, frontier, n), "block_size": self.group} if self.sparse else {}
            mixed = mixer.read(mixer.layer, mixer.queries(mixer.low(y, ctx), ctx), m.pools[self.pool], ctx, **listed)
            x = x + self._rms(mixer.output(mixed, y, ctx), w["post"]).float()
            x = x + self._swiglu(self._rms(x.to(bf16), w["mlp"]), w["gate_up"], w["down"], ctx).float()
        return self._rms(x.to(bf16), self.norm)

    # -- the draft head (draft:head-device) ------------------------------------------------------------------------------
    def seed_feature(self, slot, hidden):
        self.features[slot, 0].copy_(hidden)

    def seed_session(self, slot, session):
        """Nothing of a prompt's rows (the drafter reads the target's), but no verify picked for its last token yet."""
        if self.sparse:
            self.fresh[slot] = True

    def prompt(self, rows, hidden):
        """Nothing: the drafter reads the rows the prompt's chunks cached."""

    def move(self, source, target):
        self.features[target].copy_(self.features[source])
        if self.sparse:
            self.picks[:, target].copy_(self.picks[:, source])
            self.fresh[target].copy_(self.fresh[source])

    def keep_features(self, view, hidden):
        torch, rows, cols = self.torch, view.rows, view.width + 1
        held = view.hold[:rows] > 0
        self.features[:rows, :cols] = torch.where(held[:, None, None], self.features[:rows, :cols], hidden)
        if not self.sparse:
            return
        for k, w in enumerate(self.per):
            found, w["target"].picked = w["target"].picked.view(rows, cols, -1), None
            kept = self.picks[k, :rows, :cols]
            kept.copy_(torch.where(held[:, None, None], kept, found.to(torch.int32)))
        self.fresh[:rows] = self.fresh[:rows] & held

    def catch_up(self, view):
        """Nothing to write: the committed positions are in the target's pools already."""

    def logits(self, depth, tokens, view, parents=None):
        torch, m, rows = self.torch, self.m, view.rows
        bf16 = torch.bfloat16
        if depth == 0:
            n, frontier = min(self.block, max(view.width, 1)), view.frontier[:rows]
            last = (view.catch_up_count[:rows] - 1).clamp(min=0)
            h = self.features[:rows].gather(1, last[:, None, None].expand(rows, 1, m.hidden)).squeeze(1).contiguous()
            ids = torch.cat([tokens[:rows, None], self.mask.expand(rows, n - 1)], dim=1)
            batch = self.batch.fill(rows, n - 1, frontier, ids)
            ctx = Context(m, batch, m.rows.rows(rows * n), {self.pool: m.pools[self.pool].reserve(batch)})
            out = ctx.run(self._pass, m.embedded(batch.tokens_t), h, last, frontier, n, ctx)
            self.drafts[:rows, :n] = out.view(rows, n, -1)
            self.base[:rows, :n] = m.raw_logits(out).view(rows, n, -1)
            batch.release()
        c, groups = self.correct, m.rows.rows(rows)

        def mm(x, matrix):
            return m.rows.matmul(x.to(bf16).contiguous(), matrix, groups)
        x = torch.cat([self._rms(self.drafts[:rows, depth].contiguous(), c["hnorm"]),
                       self._rms(m.embedded(tokens[:rows]).to(bf16), c["enorm"])], dim=-1)
        gate, up = mm(x, c["gate_up"]).float().chunk(2, dim=-1)
        low = mm(torch.nn.functional.silu(gate) * up, c["down"]).float() * c["scale"][depth]
        return self.base[:rows, depth] + mm(low, c["out"]).float()[..., :m.vocabulary]

    def commit_round(self, view):
        """Nothing: the next round reads the kept column of its last token."""


class DflyDrafter:
    """The draft block hy4-dfly as the models core asks a drafter technique (DRAFTERS)."""
    name = "companion DFly drafter (hy_v4_dfly)"   # the facts' drafter_kind
    spare = 0   # its rows lie at positions the round's verify writes

    @staticmethod
    def stored(ck, prefix):
        """A companion drafter is stored in a folder of its own, never in the checkpoint."""
        return False

    @staticmethod
    def fits(config, shape):
        """None where the companion's config reads this model, else why not."""
        try:
            found = settings(config)
        except (KeyError, TypeError, ValueError) as error:
            return f"its config names no whole DFly drafter ({error})"
        if found["hidden"] != shape.hidden:
            return f"its rows are {found['hidden']} wide, the model's {shape.hidden}"
        if found["problems"]:
            return "its config asks what this drafter does not compute: " + "; ".join(found["problems"])
        for source in found["sources"]:
            if not 0 <= source < len(shape.types) or shape.types[source] == "sliding_attention":
                return f"it reads the target's layer {source}, which keeps no indexed rows"
        return None

    def __init__(self, model, prefix, spec):
        self.m = model
        companion = self.companion = model.draft_companion
        self.cfg = settings(companion.text)
        self.drafts_per_pass = self.cfg["slots"]   # its block's rows, a draft each

    def taps(self, applications):
        return ()   # the target's final-normed row alone

    def weight_bytes(self, ck, vocabulary):
        """The bytes a block pass reads: its matrices as the draft encoding holds them, its per-head maps in BF16,
        its norms in FP32."""
        held, total = ELEMENT.get(self.m.options.get("mtp_encode"), ELEMENT["bf16"]), 0.0
        for name in self.companion.ck.names():
            count = 1
            for size in self.companion.ck.shape(name):
                count *= size
            total += count * (2 if "kv_b_proj" in name else held if name.endswith(MATRICES) else 4)
        return int(total)

    def device_bytes(self, ck, vocabulary, rows, tokens):
        """Its weights and its round state: each slot's feature rows, block rows and their logits, and picks."""
        cfg, width = self.cfg, self.m.width
        block = min(width, cfg["slots"])
        picks = len(cfg["sources"]) * (width + 1) * 4 * int(self.m.setting("index_topk") or 0)
        return self.weight_bytes(ck, vocabulary) + rows * (
            (width + 1 + block) * cfg["hidden"] * 2 + block * vocabulary * 4 + picks)

    def head(self, taps, rows, widest, tokens, head_matrix):
        if widest > self.cfg["slots"]:
            raise ValueError(f"hy4flash: the DFly drafter fills {self.cfg['slots']} drafts a round, option width asks "
                             f"{widest}")
        return DflyHead(self.m, self.companion, self.cfg, rows, widest)


DRAFTERS = {"hy4-dfly": DflyDrafter}
