"""SoloSpec's two-pass drafting (NVIDIA): the target itself drafts a whole block in one pass, with a LoRA adapter on its
attention and linear-attention output projections, over the target's own cache.

A drafter folder holding a PEFT LoRA adapter on o_proj and out_proj (adapter_config.json, adapter_model.safetensors;
Core's reader: crit_core.model.drafters.read_adapter, format solospec), which option draft_folder names. The draft pass:

    columns      [pending, guess x width] at positions P .. P + width (P the pending token's); a guess is the verify's
                 soft prediction for its position where the last verify reached it (carry), else the mask token
                 <|fim_pad|>, the adapter's
    trunk        every decoder layer of the target with the adapter on: o_proj(x) + scaling * B(A(x)) and the same for
                 out_proj (scaling = lora_alpha / r); full-attention layers attend over the cache before P and the
                 whole block, every column seeing every column (RoundBatch.visible); gated delta-rule layers run
                 causally from the committed state, as a verify's columns do
    drafts       draft d (d = 0 .. width - 1) is column d + 1's logits through the target's head, the mask token's
                 logit set to -inf

Carry is the reference rollout's (solospec/rollout.py, blocks): after a verify that emitted n tokens, column i >= 1 of
the next block starts as the softmax-weighted sum of the embeddings of the verify's top 8 tokens (the mask token left
out) at verify column n + i - 1, the one that predicted its position, while that column is at most width - 1.

The verify that follows is the plain target over the same positions: it rewrites the block's keys and values and the
recurrence's stash, so the draft pass leaves nothing behind but its logits. The drafter only proposes; its arithmetic
changes which drafts are kept, never what a request emits."""
import json
from pathlib import Path

MASK_TOKEN = "<|fim_pad|>"
CARRY_K = 8   # the reference's carry: the verify's top 8 tokens a position, mask token excluded
TARGETS = {"o_proj": ("self_attn", "o"), "out_proj": ("linear_attn", "out")}   # adapter target: (layer part, block attribute)


def adapter_config(folder):
    return json.loads((Path(folder) / "adapter_config.json").read_text(encoding="utf-8"))


def mask_id(folder):
    """The id of the adapter's mask token in the target's tokenizer (tokenizer.json's added tokens)."""
    path = Path(folder) / "tokenizer.json"
    if path.is_file():
        for token in json.loads(path.read_text(encoding="utf-8")).get("added_tokens", []):
            if token.get("content") == MASK_TOKEN:
                return int(token["id"])
    raise ValueError(f"solospec-drafter: the target's tokenizer ({folder}) has no {MASK_TOKEN} token, the adapter's mask")


def adapted(names, layers):
    """{(layer, target): (lora_A name, lora_B name)} of an adapter's tensor names over `layers` decoder layers; a
    ValueError for a name that adapts nothing there."""
    found, left = {}, set(names)
    for name in names:
        for target, (part, _) in TARGETS.items():
            for i in range(layers):
                tail = f".layers.{i}.{part}.{target}.lora_A.weight"
                if name.endswith(tail):
                    b = name[:-len("lora_A.weight")] + "lora_B.weight"
                    if b not in left:
                        raise ValueError(f"solospec-drafter: {name} has no lora_B beside it")
                    found[(i, target)] = (name, b)
                    left -= {name, b}
    if left:
        raise ValueError(f"solospec-drafter: {len(left)} adapter tensors adapt no layer of this model "
                         f"({sorted(left)[:2]} ...)")
    return found


def carry_top(torch, logits, mask, index):
    """Each verify position's carry candidates: (ids, softmax weights) of its top CARRY_K + 1 logits with the mask
    token's weight zero, or the last candidate's where the mask is not among them (CARRY_K tokens a position either
    way). logits [rows][cols][vocabulary]; index: arange(CARRY_K + 1)."""
    values, ids = logits.topk(CARRY_K + 1, dim=-1)
    masked = ids == mask
    drop = masked | (~masked.any(-1, keepdim=True) & (index == CARRY_K))
    return ids, torch.softmax(values.float().masked_fill(drop, float("-inf")), dim=-1)


def carry_next(torch, top_ids, top_p, count, width, mask, onehot, index):
    """The next block's soft inputs (ids, weights) [rows][width + 1][CARRY_K + 1] from the last verify's carry_top and
    each row's emitted count: column i >= 1 takes verify column count + i - 1 while that is at most width - 1, every
    other column the mask token alone (column 0, the pending token, is the draft pass's own)."""
    rows, cols, k = top_ids.shape
    source = count[:, None] + index[None, :cols] - 1
    valid = (index[None, :cols] >= 1) & (source <= width - 1) & (count[:, None] >= 1)
    source = source.clamp(0, cols - 1)[:, :, None].expand(rows, cols, k)
    ids = torch.where(valid[..., None], top_ids.gather(1, source), mask)
    return ids, torch.where(valid[..., None], top_p.gather(1, source), onehot)


def _lora_bytes(folder):
    from safetensors import safe_open
    total = 0
    with safe_open(str(Path(folder) / "adapter_model.safetensors"), "pt") as f:
        for key in f.keys():
            shape = f.get_slice(key).get_shape()
            total += 2 * int(shape[0]) * int(shape[1])   # held in BF16
    return total


class SoloSpecHead:
    """The adapter's draft pass as the model's draft head (draft:head-device) over round slots 0 .. rows - 1, at up to
    `widest` drafts. Its state is each slot's next block of soft inputs (carry), which a verify's logits set
    (keep_logits, then commit_round with the round's emitted counts)."""
    trees = False
    next_token = False
    keep = None   # no prompt rows: a prompt chunk computes nothing for the drafter

    def __init__(self, model, folder, rows, widest):
        torch = self.torch = model.torch
        from crit_plugins.device import RoundBatch
        from safetensors import safe_open
        self.m, self.rows, self.widest = model, rows, widest
        cfg = adapter_config(folder)
        scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
        dev, bf16 = model.device, torch.bfloat16
        self.mask = mask_id(model.ck.folder)
        lora = {}
        with safe_open(str(Path(folder) / "adapter_model.safetensors"), "pt") as f:
            for (i, target), (a_name, b_name) in adapted(list(f.keys()), len(model.decoder)).items():
                part, attribute = TARGETS[target]
                matrix = getattr(model.decoder[i].mixer, attribute, None)
                if matrix is None:
                    raise ValueError(f"solospec-drafter: the adapter adapts layer {i}'s {part}.{target}, which the "
                                     f"layer's {type(model.decoder[i].mixer).__name__} block does not hold")
                a = f.get_tensor(a_name).to(dev, bf16)                       # [r][in]
                b = (f.get_tensor(b_name).float() * scaling).to(dev, bf16)    # [out][r]
                lora[id(matrix)] = (a.t().contiguous(), b.t().contiguous())
        self.batch = RoundBatch(rows, widest, dev)
        self.batch.visible, self.batch.lora = True, lora
        self.columns = torch.full((rows, widest + 1), self.mask, dtype=torch.int64, device=dev)
        k, cols = CARRY_K + 1, widest + 1
        # a block's columns (carry_next) and a position's carry candidates (carry_top), whichever is more
        self.index = torch.arange(max(cols, k), dtype=torch.int64, device=dev)
        self.onehot = torch.zeros(k, dtype=torch.float32, device=dev)
        self.onehot[0] = 1
        self.soft_ids = torch.full((rows, cols, k), self.mask, dtype=torch.int64, device=dev)
        self.soft_w = self.onehot.repeat(rows, cols, 1)
        self.top_ids = self.soft_ids.clone()
        self.top_p = self.soft_w.clone()
        self.drafted = torch.zeros(rows, max(widest, 1), model.vocabulary, dtype=torch.float32, device=dev)

    # -- the draft head: the trunk keeps nothing of its own between rounds but the next block's soft inputs --------------
    def seed_feature(self, slot, hidden):
        """A request's prompt ended in this slot: its first block starts from masks."""
        self.soft_ids[slot].fill_(self.mask)
        self.soft_w[slot].copy_(self.onehot.expand_as(self.soft_w[slot]))

    def seed_session(self, slot, session):
        self.seed_feature(slot, None)

    def move(self, source, target):
        self.soft_ids[target].copy_(self.soft_ids[source])
        self.soft_w[target].copy_(self.soft_w[source])

    def keep_logits(self, view, logits):
        """The verify's logits [rows][width + 1][vocabulary]: each position's carry candidates (read only)."""
        rows, cols = view.rows, view.width + 1
        ids, p = carry_top(self.torch, logits.view(rows, cols, -1), self.mask, self.index[:CARRY_K + 1])
        self.top_ids[:rows, :cols].copy_(ids)
        self.top_p[:rows, :cols].copy_(p)

    def keep_features(self, view, hidden):
        pass

    def prompt(self, prompts, hidden):
        pass

    def catch_up(self, view):
        pass

    def commit_round(self, view):
        """The next block's soft inputs from the round's emitted counts (carry_next); a held row keeps its own."""
        torch, rows, cols = self.torch, view.rows, view.width + 1
        ids, weights = carry_next(torch, self.top_ids[:rows, :cols], self.top_p[:rows, :cols], view.n_emitted[:rows],
                                  view.width, self.mask, self.onehot, self.index)
        held = (view.hold[:rows] > 0)[:, None, None]
        self.soft_ids[:rows, :cols].copy_(torch.where(held, self.soft_ids[:rows, :cols], ids))
        self.soft_w[:rows, :cols].copy_(torch.where(held, self.soft_w[:rows, :cols], weights))

    def logits(self, depth, tokens, view, parents=None):
        """The draft pass at depth 0 (every draft of the block); later depths read its logits."""
        rows = view.rows
        if parents is not None:
            raise ValueError("solospec-drafter: the draft pass drafts one chain a row")
        if depth == 0:
            width, cols = view.width, view.width + 1
            self.columns[:rows, 0].copy_(tokens[:rows])
            batch = self.batch.fill(rows, width, view.frontier[:rows], self.columns)
            self.soft_ids[:rows, 0].fill_(self.mask)   # column 0: the pending token itself
            self.soft_ids[:rows, 0, 0].copy_(tokens[:rows])
            self.soft_w[:rows, 0].copy_(self.onehot)
            batch.soft = (self.soft_ids[:rows, :cols], self.soft_w[:rows, :cols])
            try:
                h = self.m._hidden(batch.tokens_t, batch)
            finally:
                batch.soft = None
            found = self.m._logits_rows(h.view(rows, cols, -1)[:, 1:].reshape(rows * width, -1), draft=True)
            found = found.view(rows, width, -1)
            found[..., self.mask] = float("-inf")
            self.drafted[:rows, :width].copy_(found)
        return self.drafted[:rows, depth]


class SoloSpecDrafter:
    """The drafter format solospec as the models core asks a drafter technique (DRAFTERS)."""
    name = "SoloSpec LoRA draft pass"   # the facts' drafter_kind
    spare = 0   # the draft pass writes the verify's own positions

    @staticmethod
    def stored(ck, prefix):
        return False   # an adapter folder's, never the checkpoint's

    def __init__(self, model, prefix, spec):
        companion = getattr(model, "draft_companion", None)
        if companion is None:
            raise ValueError("solospec-drafter: the adapter is a drafter folder (option draft_folder)")
        self.m, self.folder = model, Path(companion.folder)

    def taps(self, applications):
        return ()

    def weight_bytes(self, ck, vocabulary):
        return _lora_bytes(self.folder)

    def device_bytes(self, ck, vocabulary, rows, tokens):
        """The adapter, the drafts' logits a round keeps, and what the draft pass takes inside a captured round beside
        the verify's own: its head rows' FP32 logits twice over (the product and its masked copy) and a MiB a column
        for the trunk's activations (a 16-column pass of a 27B model's layers takes about half that)."""
        widest = max(int(self.m.width), 1)
        logits = rows * widest * vocabulary * 4
        return self.weight_bytes(ck, vocabulary) + 3 * logits + rows * (widest + 1) * (1 << 20)

    def head(self, taps, rows, widest, tokens, head_matrix):
        return SoloSpecHead(self.m, self.folder, rows, widest)


DRAFTERS = {"solospec": SoloSpecDrafter}
