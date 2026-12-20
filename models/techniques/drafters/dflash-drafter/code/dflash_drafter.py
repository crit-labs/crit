"""The published DFlash and DFlash 2 block drafters (a drafter folder whose config Core's reader describes as format
dflash or dflash2: crit_core.model.drafters.read_drafter) as the model's device draft head: a few decoder layers that
fill a whole block of drafts in one pass over their own cache of the target's tapped rows, read with the target's
embedding and head. Any model plugin drafts from one through the folder its option draft_folder names
(models/core/model-template/code/companion.py: published).

Its arithmetic, as the publishers' reference implementation (the z-lab `dflash` package, DFlashDraftModel and
DFlash2DraftModel) runs it, with `taps` the target's rows at Core's taps (tap k: the hidden state after k layers) and
the drafter's settings read from its config's dflash_config, else from its top level:

    context   every committed position p: c_p = hidden_norm(fc([taps_p])); per layer k_p = rope(k_norm(k_proj(c_p))),
              v_p = v_proj(c_p), kept in the drafter's own cache (a layer's own k and v projections, read for the
              context rows and for the block's alike)
    block     positions P .. P + B - 1 (P: the pending token's, B: block_size): x = embed([pending, mask x (B - 1)])
              * input_embedding_scale (the target's embedding rows as stored, mask_token_id's for the masks); per
              layer, a decoder layer: h = input_layernorm(x); [DFlash 2: h = conv_a(h)]; attention of
              q = rope(q_norm(q_proj(h))) over the cache's positions before P and the block's own k, v rows; [DFlash 2:
              the output through conv_a's second half]; x += o_proj(.); h = post_attention_layernorm(x);
              [DFlash 2: conv_m]; x += down(silu(gate(h)) * up(h)) [conv_m's second half]; then norm(x)
              attention: a layer of layer_types sliding_attention sees the positions within sliding_window of each
              query; inside the block a layer is causal where the config's is_causal says so, else (no is_causal) its
              sliding layers are and its full layers are not
    logits    the target's head over the block's rows 1 .. B - 1, times output_multiplier, capped by the drafter's
              final_logit_softcapping where it states one; DFlash drafts each row's argmax (draft d: row d + 1)
    DFlash 2  conv (conv_kernel_size taps, conv_group_size channels a group): y_t = sum_o (base[o] + dyn_t[o]) *
              h_{t - o} over the block's own rows (none before its first), dyn_t[o] one value a group from
              kernel_projection(h_t) (its first half for the conv before a part, its second for the one after);
              selector: the selector_top_k best logits of each row (unary u, candidates c), and from the pending token
              on, draft d scores candidate j of row d + 1 as u_j + <pred[prev] * hidden_projection(row), succ[c_j]>,
              prev the token before it (the pending token, then each draft): logits(depth) gives those scores at the
              candidates and -inf elsewhere, so the drafter's argmax (or the sampler's draw) is the selector's.

    DSpine   DFlash layers (no convolutions, no selector), causal inside the block, with a code bridge written after
             each layer selected_prefix_feature_layers names (counted from 1): of the layer's residual stream x,
             rms = sqrt(mean(x^2)), codes = sqrt(C) * unit(read_layer(x / (rms + eps))) (row 0: the anchor's codebook
             row times sqrt(C)), [q | p | v] = [gate | predecessor_gate | prev](codes), and each row t > 0 adds
             rms * write_layer(sigmoid(q_t + p_{t-1} + b) * v_{t-1}) to x (C: the bridge's code_size, eps its eps;
             the last layer's read is read_weight, the earlier ones' early_read_weights). The block's rows are
             norm(x) after the last write. Draft d then redoes the last write with the exact code of the token before
             it (the pending token, then each draft) as the sender: refined = raw_d + rms_d *
             write_last(sigmoid(q_d + predecessor_gate(e) + b) * prev(e)), e = sqrt(C) * codebook[sender], over the
             last layer's pre-write row raw_d; logits(depth) gives head(norm(refined)) at the selected_prefix head_topk
             best candidates of the block row's own logits and -inf elsewhere, so the drafter's argmax is the
             reference's serial chain over its refinement table.

context(), block() and the selector are that arithmetic over the operations they are handed (Ops): the device head's
(the projections slot's held matrices, its cache attention, the norms slot's RMS norms with the rotary positions in
the same launch, crit's kernel row-ops for the convolutions) and the host reference's in the technique's tests (plain
FP32 products over the official model's own cache, the torch forms below), so both run the same code. The drafter
only proposes: the target verifies every draft, so its precision (its matrices through the projections slot's draft
encoding, mtp_encode; its norms and convolutions in FP32 in the order their kernels add in) changes which drafts are
kept, never what a request emits."""
import weakref

from ..template.companion import entry_taps
from ..template.draft_cache import (FeatureCache, beside, cache_bytes, columns_at, matmul, positions_of, ring, rope_of,
                                    rotate)

# Each layer's tensors, the DFlash 2 layers' convolutions and the drafter's own, under the published names (a layout's
# `companions` names map another spelling onto them).
LAYER = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
         "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
         "self_attn.k_norm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
CONV = ("attention_conv.base_kernel", "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
        "mlp_conv.kernel_projection.weight")
TOP = ("fc.weight", "hidden_norm.weight", "norm.weight")
SELECTOR = ("candidate_selector.hidden_projection.weight", "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook")
MATRICES = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "fc.weight",
            "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight",
            "candidate_selector.hidden_projection.weight")
# The bytes an element of a draft-only matrix takes in each encoding it may be held in (mtp_encode; nvfp4 with its
# E4M3 scale a 16 elements)
ELEMENT = {"nvfp4": 0.5 + 1 / 16, "fp8": 1.0, "bf16": 2.0}

# DSpine's code bridge (under selected_prefix_bridge.) and its versions, which the reference requires to be 1.
BRIDGE = ("codebook", "feature_write_weights", "gate.weight", "gate.bias", "predecessor_gate.weight", "prev.weight",
          "out.weight", "read_weight", "independent_write_version", "terminal_disabled_version")
VERSIONS = ("draft_block_causal_version", "last_write_refine_version")
SLIDING = "sliding_attention"
TINY = 1.1754943508222875e-38   # the bridge's floor of a row's mean square (FP32's smallest normal)


def settings(config):
    """The drafter's settings as its reference reads them: dflash_config's key, else the config's own, else the
    default; and its shape from the config."""
    section = config.get("dflash_config") or {}

    def value(key, default=None):
        return section.get(key, config.get(key, default))
    heads = int(config["num_attention_heads"])
    layers = int(config["num_hidden_layers"])
    types = list(config.get("layer_types") or ["full_attention"] * layers)
    cap = value("final_logit_softcapping")
    return {"hidden": int(config["hidden_size"]), "layers": layers, "heads": heads,
            "kv_heads": int(config.get("num_key_value_heads") or heads),
            "head_dim": int(config.get("head_dim") or int(config["hidden_size"]) // heads),
            "eps": float(config.get("rms_norm_eps") or 1e-6), "types": types,
            "window": int(config.get("sliding_window") or 0), "causal": config.get("is_causal"),
            "block": int(value("block_size", 16)), "mask": int(value("mask_token_id")),
            "embed_scale": float(value("input_embedding_scale", 1.0)),
            "multiplier": float(value("output_multiplier", 1.0)), "cap": float(cap) if cap else 0.0,
            "conv": int(value("conv_kernel_size") or 0), "group": int(value("conv_group_size") or 0),
            "top_k": int(value("selector_top_k") or 0), "bias": bool(config.get("attention_bias")),
            "act": config.get("hidden_act") or "silu", **bridge_settings(config, section, layers)}


def bridge_settings(config, section, layers):
    """DSpine's code bridge as its reference reads its config (empty where the config has none): code_size, rank,
    eps, the layers that write (from 0), the refinement's candidates (head_topk), and the problems that keep the
    reference from serving it."""
    bridge = section.get("selected_prefix_code_bridge")
    if not bridge:
        return {"bridge": None}
    problems = []
    if section.get("selected_prefix_terminal", True):
        problems.append("a terminal-corrected bridge (selected_prefix_terminal)")
    if section.get("selected_prefix_feature_write_mode") != "independent" or \
            section.get("selected_prefix_feature_writes") is not True:
        problems.append("writes other than independent learned ones")
    if not section.get("draft_block_causal"):
        problems.append("draft attention that is not causal (draft_block_causal)")
    if section.get("selected_prefix_feature_next_token_rows") or section.get("selected_prefix_terminal_residual_rank"):
        problems.append("next-token rows or a terminal token residual")
    active = sorted(int(i) - 1 for i in section.get("selected_prefix_feature_layers") or ())
    if not active or active[-1] != layers - 1 or active[0] < 0:
        problems.append(f"write layers {section.get('selected_prefix_feature_layers')} that are not layers 1 .. "
                        f"{layers} ending with the last")
    widths = set()
    second = config.get("code_bridge_second_pass")
    if second is not None:
        if second.get("mode") != "serial_table" or int(second.get("first_exact", -1)) != layers - 1:
            problems.append("a second pass other than the serial table over the last write")
        widths.add(int(second.get("head_topk") or 0))
    refine = section.get("selected_prefix_last_write_refine")
    if refine is not None:
        if refine.get("kind") != "exact_sender" or refine.get("version", 1) != 1:
            problems.append("a last-write refinement other than exact_sender version 1")
        widths.add(int(refine.get("head_topk") or 0))
    if len(widths) != 1 or not 2 <= min(widths) <= 64:
        problems.append(f"refinement widths {sorted(widths)} (one head_topk, 2 .. 64)")
    return {"bridge": {"code_size": int(bridge["code_size"]), "rank": int(bridge["rank"]),
                       "eps": float(bridge["eps"]), "active": tuple(active),
                       "head_topk": min(widths) if widths else 0, "problems": problems}}


class StoredMatrices:
    """A companion's matrices stored quantized (a published drafter in NVFP4, W4A16): which are, and their stored
    tensors stacked as the projections slot's load takes them (the models core's Matrices, over the companion's
    checkpoint and its own quantization config)."""

    def __init__(self, companion, projections, device):
        from ..template.checkpoint import Matrices
        config = getattr(companion, "config", None) or {}
        quant = config.get("quantization_config") or (getattr(companion, "text", None) or {}).get("quantization_config")
        self.matrices = Matrices(companion.ck, projections, quant, device)

    def quantized(self, name):
        """Whether the matrix whose weight is `name` is stored in a format other than 16 bits. A matrix stored in a
        scheme crit cannot run as stored is the checkpoint's error (SchemeError), never read as 16-bit values."""
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        return self.matrices.has(base) and self.matrices.format(base) != "bf16"

    def stacked(self, bases, columns=None):
        """(format, tensors) of matrices `bases` stacked by rows; columns: (order, blocks): the stack's columns cut
        into `blocks` equal blocks put in `order` (a row's codes and its block scales cut alike)."""
        import torch
        m = self.matrices
        fmt, tensors = m._stack([m.stored(b) for b in bases], bases)
        if columns is not None and list(columns[0]) != sorted(columns[0]):
            order, blocks = columns
            tensors = dict(tensors)
            for key in ("weight", "scale"):   # NVFP4: two codes a byte, a scale a 16 columns, both cut by blocks
                found = tensors[key]
                width = found.shape[1] // blocks
                tensors[key] = torch.cat([found[:, j * width:(j + 1) * width] for j in order], dim=1).contiguous()
        return fmt, tensors


def causal(cfg, layer):
    """Whether layer `layer` is causal inside the block (the reference: is_causal where the config states it, else
    its sliding layers)."""
    return cfg["types"][layer] == SLIDING if cfg["causal"] is None else bool(cfg["causal"])


def window(cfg, layer):
    """The positions before and at a query a layer sees (its sliding window), 0 for every position."""
    return cfg["window"] if cfg["types"][layer] == SLIDING else 0


def weights(ck, cfg, load, second):
    """(per layer {name: tensor}, {top name: tensor}) read from `ck` (the companion's checkpoint) through load(name,
    tensor); second: whether the drafter is DFlash 2 (its convolutions and selector). A DSpine drafter's bridge
    under `bridge.NAME` (its early reads where it has more than one layer), its versions checked."""
    per = [{name: load(name, ck.get(f"layers.{i}.{name}", "cpu")) for name in LAYER + (CONV if second else ())}
           for i in range(cfg["layers"])]
    top = {name: load(name, ck.get(name, "cpu")) for name in TOP + (SELECTOR if second else ())}
    if cfg["bridge"] is not None:
        names = BRIDGE + (("early_read_weights",) if cfg["layers"] > 1 else ())
        found = {name: ck.get(f"selected_prefix_bridge.{name}", "cpu") for name in names}
        versions = [found["independent_write_version"], found["terminal_disabled_version"]] + \
            [ck.get(name, "cpu") for name in VERSIONS if name in ck]
        if any(int(v.reshape(-1)[0]) != 1 for v in versions) or bool(found["out.weight"].float().abs().max() > 0):
            raise ValueError("model-template: the DSpine drafter's bridge versions are not 1, or its terminal "
                             "projection (out.weight) is not zero: the reference serves neither")
        for name in ("independent_write_version", "terminal_disabled_version", "out.weight"):
            found.pop(name)
        top.update({f"bridge.{name}": load(name, tensor) for name, tensor in found.items()})
    return per, top


def arrange(per, top, stack, order):
    """The matrices as the arithmetic reads them: a layer's qkv (q, k, v stacked) and kv (k, v: the context's), o,
    gate_up and down; fc's inputs in the order of the target's feature (`order`: for each tap the feature keeps, in
    its order, its place among the drafter's taps)."""
    for w in per:
        q, k, v = (w.pop(f"self_attn.{n}_proj.weight") for n in "qkv")
        w["qkv"], w["kv"], w["o"] = stack(q, k, v), stack(k, v), w.pop("self_attn.o_proj.weight")
        w["gate_up"] = stack(w.pop("mlp.gate_proj.weight"), w.pop("mlp.up_proj.weight"))
        w["down"] = w.pop("mlp.down_proj.weight")
    fc = top.pop("fc.weight")
    width = fc.shape[1] // len(order)
    top["fc"] = stack(*[fc[:, j * width:(j + 1) * width] for j in order], dim=1) if list(order) != sorted(order) \
        else fc
    if "bridge.codebook" in top:   # DSpine: [gate | predecessor_gate | prev] over the codes, each layer's read
        top["bridge.packed"] = stack(top.pop("bridge.gate.weight"), top.pop("bridge.predecessor_gate.weight"),
                                     top.pop("bridge.prev.weight"))
        early = top.pop("bridge.early_read_weights", None)
        reads = [] if early is None else [early[i] for i in range(early.shape[0])]
        top["bridge.reads"] = reads + [top.pop("bridge.read_weight")]
        writes = top.pop("bridge.feature_write_weights")
        top["bridge.writes"] = [writes[i] for i in range(writes.shape[0])]
    return per, top


class Ops:
    """The operations the arithmetic runs on: mm(x, matrix) -> FP32 [n][out] (x's rows any count, `prompt` a prompt
    chunk's), rope(x, positions) x [n][heads][dim] turned at positions [n], attend(layer, q, k, v) -> [rows][block]
    [heads x dim] (q, k, v [rows][block][heads or kv heads][dim], the block's own rows beside the cache's; FP32, or
    the BF16 values the product that reads them rounds them to). The elementwise steps between them, each the torch
    form below unless a fused one is given (FP32 results of the same arithmetic): norm(x, weight, eps) (rms),
    norm_rope(x, weight, eps, positions) (rope of the normed heads), norm_rope_pair(q, k, q_weight, k_weight, eps,
    positions) (a layer's queries and keys) and conv(h, dynamic, base, group) (dynamic_conv). narrow(x): FP32 rows
    as mm reads them (a head whose products round their rows to BF16: x in BF16, rounded once for the several
    products that read it); x itself unless given."""

    def __init__(self, mm, rope, attend=None, norm=None, norm_rope=None, norm_rope_pair=None, conv=None, narrow=None):
        self.mm, self.rope, self.attend = mm, rope, attend
        self.narrow = narrow or (lambda x: x)
        self.norm = norm or rms
        self.norm_rope = norm_rope or (lambda x, weight, eps, positions: rope(rms(x, weight, eps), positions))
        self.norm_rope_pair = norm_rope_pair or (lambda q, k, q_weight, k_weight, eps, positions: (
            self.norm_rope(q, q_weight, eps, positions), self.norm_rope(k, k_weight, eps, positions)))
        self.conv = conv or dynamic_conv


def rms(x, weight, eps):
    x = x.float()
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight


def context(per, top, cfg, taps, positions, ops, prompt=False):
    """Per layer (k [n][kv][dim], v [n][kv][dim]) FP32 of the committed positions' tapped rows taps [n][taps x
    hidden] at positions [n]."""
    c = ops.narrow(ops.norm(ops.mm(taps, top["fc"], prompt), top["hidden_norm.weight"], cfg["eps"]))
    n, kv, d = taps.shape[0], cfg["kv_heads"], cfg["head_dim"]
    found = []
    for w in per:
        k, v = ops.mm(c, w["kv"], prompt).view(n, 2, kv, d).unbind(1)
        found.append((ops.norm_rope(k, w["self_attn.k_norm.weight"], cfg["eps"], positions), v))
    return found


def dynamic_conv(h, dynamic, base, group):
    """The grouped dynamic causal convolution over the block's rows h [rows][block][hidden]: dynamic [rows][block]
    [taps][groups], base [taps][hidden]."""
    import torch
    rows, block, hidden = h.shape
    groups = hidden // group
    blocks = h.view(rows, block, groups, group)
    out = torch.zeros_like(blocks)
    for o in range(base.shape[0]):
        shifted = blocks if o == 0 else torch.nn.functional.pad(blocks[:, :-o], (0, 0, 0, 0, o, 0))
        out = out + (base[o].view(1, 1, groups, group).float() + dynamic[:, :, o, :, None]) * shifted
    return out.view(rows, block, hidden)


def block(per, top, cfg, x, positions, ops, anchors=None, stash=None):
    """The block pass: x [rows][block][hidden] FP32 (the scaled embeddings), positions [rows][block] -> the normed
    rows [rows][block][hidden] FP32. A DSpine drafter's bridge writes after its layers (anchors [rows]: the block's
    pending tokens); `stash` (a dict) receives the last write's (raw, rms, q)."""
    import torch
    rows, b = x.shape[:2]
    heads, kv, d, eps = cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["eps"]
    flat = positions.reshape(-1)

    def mm(t, matrix):
        return ops.mm(t.reshape(rows * b, -1), matrix).view(rows, b, -1)

    def prepare(h, w, part):
        if not cfg["conv"]:
            return h, None
        dynamic = mm(h, w[f"{part}.kernel_projection.weight"]).view(rows, b, 2, cfg["conv"], -1)
        base = w[f"{part}.base_kernel"]
        return ops.conv(h, dynamic[:, :, 0], base[0], cfg["group"]), (dynamic[:, :, 1], base[1])

    def finish(y, held):
        return y if held is None else ops.conv(y, held[0], held[1], cfg["group"])

    for i, w in enumerate(per):
        h, held = prepare(ops.norm(x, w["input_layernorm.weight"], eps), w, "attention_conv")
        qkv = mm(h, w["qkv"])
        q, k, v = qkv.split([heads * d, kv * d, kv * d], dim=-1)
        q, k = ops.norm_rope_pair(q.reshape(-1, heads, d), k.reshape(-1, kv, d), w["self_attn.q_norm.weight"],
                                  w["self_attn.k_norm.weight"], eps, flat)
        a = ops.attend(i, q.view(rows, b, heads, d), k.view(rows, b, kv, d), v.reshape(rows, b, kv, d))
        x = x + finish(mm(a, w["o"]), held)
        h, held = prepare(ops.norm(x, w["post_attention_layernorm.weight"], eps), w, "mlp_conv")
        gate, up = mm(h, w["gate_up"]).chunk(2, dim=-1)
        x = x + finish(mm(torch.nn.functional.silu(gate) * up, w["down"]), held)
        if cfg["bridge"] is not None and i in cfg["bridge"]["active"]:
            x, kept = bridge_write(top, cfg, x, i, anchors, ops)
            if stash is not None:
                stash["last"] = kept
    return ops.norm(x, top["norm.weight"], eps)


def bridge_write(top, cfg, x, layer, anchors, ops):
    """DSpine's code write after layer `layer` of the block's residual stream x [rows][block][hidden] FP32, the
    anchors [rows] its rows 0: (x after the write, (x before it, rms [rows][block], q [rows][block][rank]))."""
    import torch
    b = cfg["bridge"]
    rows, n, hidden = x.shape
    size, rank, eps = b["code_size"], b["rank"], b["eps"]
    rms_ = x.square().mean(-1).clamp_min(TINY).sqrt()
    normalized = x / (rms_[..., None] + eps)
    projected = ops.mm(normalized.reshape(rows * n, hidden), top["bridge.reads"][layer]).view(rows, n, size)
    codes = size ** 0.5 * projected / (projected.norm(dim=-1, keepdim=True) + eps)
    anchor = size ** 0.5 * top["bridge.codebook"][anchors].float()
    codes = torch.cat([anchor[:, None], codes[:, 1:]], dim=1)
    q, p, v = ops.mm(codes.reshape(rows * n, size), top["bridge.packed"]).view(rows, n, 3 * rank).split(rank, dim=-1)
    gate = torch.sigmoid(q[:, 1:] + p[:, :-1] + top["bridge.gate.bias"].float())
    message = torch.cat([torch.zeros_like(q[:, :1]), gate * v[:, :-1]], dim=1)
    delta = ops.mm(message.reshape(rows * n, rank), top["bridge.writes"][layer]).view(rows, n, hidden)
    written = torch.cat([x[:, :1], x[:, 1:] + rms_[:, 1:, None] * delta[:, 1:]], dim=1)
    return written, (x, rms_, q)


def refined(top, cfg, raw, scale, q, sender, ops):
    """DSpine's last write redone for one draft row with the exact code of the token before it: raw [rows][hidden]
    (the last layer's row before its write), scale [rows] (its rms), q [rows][rank], sender [rows] -> the normed
    rows [rows][hidden] FP32 the head scores."""
    import torch
    b = cfg["bridge"]
    rank = b["rank"]
    e = b["code_size"] ** 0.5 * top["bridge.codebook"][sender].float()
    gp = ops.mm(e, top["bridge.packed"])[:, rank:]                                   # [predecessor_gate | prev](e)
    message = torch.sigmoid(q + gp[:, :rank] + top["bridge.gate.bias"].float()) * gp[:, rank:]
    row = raw + scale[:, None] * ops.mm(message, top["bridge.writes"][-1])
    return ops.norm(row, top["norm.weight"], cfg["eps"])


def capped(cfg, logits):
    """The drafter's logits of the target's head rows: times output_multiplier, capped where it states a cap."""
    import torch
    logits = logits * cfg["multiplier"]
    return torch.tanh(logits / cfg["cap"]) * cfg["cap"] if cfg["cap"] else logits


def candidates(top, cfg, hidden, logits, ops):
    """DFlash 2's selector inputs of the block's draft rows hidden [rows][n][hidden] and their logits [rows][n][vocab]:
    (unary [rows][n][k], candidate ids [rows][n][k], projected rows [rows][n][rank])."""
    import torch
    unary, ids = torch.topk(logits, cfg["top_k"], dim=-1)
    rows, n = hidden.shape[:2]
    projected = ops.mm(hidden.reshape(rows * n, -1), top["candidate_selector.hidden_projection.weight"]).view(rows, n, -1)
    return unary, ids, projected


def successors(top, ids):
    """The selector's successor rows of candidates ids [...][k]: [...][k][rank], as stored (what select() reads in
    FP32: a block's draft rows' in one gather for all its depths)."""
    return top["candidate_selector.successor_codebook"][ids]


def select(top, unary, ids, projected, previous, vocabulary, succ=None):
    """The selector's scores of one row's candidates after `previous` [rows] (the token before it): FP32 logits
    [rows][vocabulary], -inf but at the candidates. succ: the candidates' successor rows in FP32 (successors) where
    the caller holds them."""
    import torch
    pred = top["candidate_selector.predecessor_codebook"][previous].float() * projected.float()   # [rows][rank]
    if succ is None:
        succ = successors(top, ids).float()                                                      # [rows][k][rank]
    scores = unary + (succ * pred[:, None, :]).sum(-1)
    out = torch.full((ids.shape[0], vocabulary), float("-inf"), dtype=torch.float32, device=ids.device)
    return out.scatter_(1, ids, scores)


class DFlashHead(FeatureCache):
    """The drafter as the model's draft head over round slots 0 .. rows - 1 (draft:head-device), at up to `widest`
    drafts a round (at most block_size - 1)."""

    def __init__(self, model, companion, cfg, taps, order, rows, widest, tokens):
        torch = model.torch
        self.m, self.cfg, self.second = weakref.proxy(model), cfg, companion.drafter.format == "dflash2"
        self.block, self.widest = cfg["block"], widest
        if widest > self.block - 1:
            raise ValueError(f"model-template: the DFlash drafter drafts {self.block - 1} a pass, not {widest}")
        dev = model.device
        encode = None if model.options["mtp_encode"] == "bf16" else model.options["mtp_encode"]

        stored = StoredMatrices(companion, model.proj, dev)

        def load(name, tensor):
            if name.endswith(MATRICES) and tensor.dtype == torch.uint8:   # packed codes: read as stored below
                return torch.empty(0, 0, dtype=torch.bfloat16, device=dev)
            if name.endswith(MATRICES) or name.endswith("_codebook") or name == "codebook":
                return tensor.to(dev).to(torch.bfloat16)
            return tensor.to(dev).float()

        def held(t):
            return model.proj.load({"weight": t.contiguous()}, "bf16", role="draft", encode=encode)

        def held_stored(bases, columns=None):
            """The matrices `bases` stacked by rows as the companion stores them quantized (a published W4A16 NVFP4
            drafter, say): draft-only, so they stay in their stored format (or re-encode where mtp_encode asks for
            another the slot takes); `columns`: the column blocks of the stack in their order (fc's taps)."""
            fmt, tensors = stored.stacked(bases, columns)
            return model.proj.load(tensors, fmt, role="draft", encode=fmt if fmt == "nvfp4" else encode)

        per, top = arrange(*weights(companion.ck, cfg, load, self.second),
                           lambda *parts, dim=0: torch.cat(parts, dim=dim), order)
        for i, w in enumerate(per):
            layer = f"layers.{i}."
            groups = {"qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                      "kv": ("self_attn.k_proj", "self_attn.v_proj"), "o": ("self_attn.o_proj",),
                      "gate_up": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",)}
            for name in ("qkv", "kv", "o", "gate_up", "down") + (("attention_conv.kernel_projection.weight",
                                                                   "mlp_conv.kernel_projection.weight") if self.second
                                                                  else ()):
                bases = [layer + b for b in groups.get(name, (name[:-len(".weight")],))]
                w[name] = held_stored(bases) if stored.quantized(bases[0] + ".weight") else held(w[name])
        top["fc"] = held_stored(["fc"], (order, len(order))) \
            if stored.quantized("fc.weight") else held(top["fc"])
        self.spine = cfg["bridge"] is not None
        if self.spine:   # the bridge's matrices through the projections slot, draft-only
            top["bridge.packed"] = held(top["bridge.packed"].to(torch.bfloat16))
            top["bridge.reads"] = [held(t.to(torch.bfloat16)) for t in top["bridge.reads"]]
            top["bridge.writes"] = [held(t.to(torch.bfloat16)) for t in top["bridge.writes"]]
        rank = 0
        if self.second:
            rank = top["candidate_selector.hidden_projection.weight"].shape[0]
            top["candidate_selector.hidden_projection.weight"] = held(top["candidate_selector.hidden_projection.weight"])
        self.per, self.top = per, top
        self.freqs, self.rope_scale = rope_of(companion.config, cfg["head_dim"], dev)
        self.width = (len(taps) + 1) * model.hidden
        self.taps_width = len(taps) * model.hidden
        rings = [ring(window(cfg, i), self.block, tokens) for i in range(cfg["layers"])]
        FeatureCache.__init__(self, torch, dev, rows, widest + 1, self.width, cfg["kv_heads"], cfg["head_dim"], rings,
                              tokens)
        self.offsets = torch.arange(self.block, device=dev)
        self.mask = torch.tensor([cfg["mask"]], dtype=torch.int64, device=dev)
        self.base = torch.zeros(rows, self.block - 1, model.vocabulary, dtype=torch.float32, device=dev)
        if self.second:
            k = cfg["top_k"]
            self.unary = torch.zeros(rows, self.block - 1, k, dtype=torch.float32, device=dev)
            self.ids = torch.zeros(rows, self.block - 1, k, dtype=torch.int64, device=dev)
            self.projected = torch.zeros(rows, self.block - 1, rank, dtype=torch.float32, device=dev)
            self.successors = torch.zeros(rows, self.block - 1, k, rank, dtype=torch.float32, device=dev)
        if self.spine:   # the last write's rows before it, their rms and q, and each row's candidates
            b, hidden = cfg["bridge"], cfg["hidden"]
            self.raw = torch.zeros(rows, self.block - 1, hidden, dtype=torch.float32, device=dev)
            self.scale = torch.zeros(rows, self.block - 1, dtype=torch.float32, device=dev)
            self.query = torch.zeros(rows, self.block - 1, b["rank"], dtype=torch.float32, device=dev)
            self.ids = torch.zeros(rows, self.block - 1, b["head_topk"], dtype=torch.int64, device=dev)
        # crit's kernel row-ops on CUDA (the span attention of full non-causal layers, the convolutions), None for
        # the torch forms
        self.ops = model.kernel("row-ops")
        self.fused_conv = callable(getattr(self.ops, "dynamic_conv", None))

    # -- the operations ------------------------------------------------------------------------------------------------
    def _mm(self, x, matrix, prompt=False):
        """x [n][in] times a held matrix: FP32 [n][out] (a prompt chunk's rows one prompt call, a round's in decode
        calls: draft_cache.matmul)."""
        return matmul(self.m, x, matrix, prompt)

    def _narrow(self, x):
        """x in the BF16 the products multiply (draft_cache.matmul rounds its rows to it: once here for rows that
        several products read)."""
        return x.to(self.torch.bfloat16)

    def _rope(self, x, positions):
        return rotate(x, positions, self.freqs, self.rope_scale)

    # The elementwise steps through the norms slot (on its kernel one launch each, a layer's queries and keys one
    # for both where the slot fuses pairs) and row-ops' convolution, in FP32.
    def _norm(self, x, weight, eps):
        return self.m.norms.rms_norm(x, weight, eps, out_dtype=self.torch.float32)

    def _norm_rope(self, x, weight, eps, positions):
        return self.m.norms.rms_norm_rope(x, weight, eps, positions, self.freqs, scale=self.rope_scale,
                                          out_dtype=self.torch.float32)

    def _norm_rope_pair(self, q, k, q_weight, k_weight, eps, positions):
        if not self.m.fused_norms:
            return self._norm_rope(q, q_weight, eps, positions), self._norm_rope(k, k_weight, eps, positions)
        return self.m.norms.rms_norm_rope_pair(q, k, q_weight, k_weight, eps, positions, self.freqs,
                                               scale=self.rope_scale, out_dtype=self.torch.float32)

    def _conv(self, h, dynamic, base, group):
        if not self.fused_conv:
            return dynamic_conv(h, dynamic, base, group)
        return self.ops.dynamic_conv(h, dynamic, base, group)

    def _ops(self, attend=None):
        return Ops(self._mm, self._rope, attend, self._norm, self._norm_rope, self._norm_rope_pair, self._conv,
                   self._narrow)

    def _attend(self, i, q, k, v, frontier, memo):
        """Layer i's block queries q [rows][block][heads][dim] over the slot's cache positions and the block's own rows
        k, v (written into the cache at the block's positions first): each query the positions its window and the
        block's causality leave it; the attended rows in BF16, as the next product reads them. memo: one block
        pass's dict, which keeps what the layers share (the block's last position, its columns and the slots beside
        them per ring, the positions a query does not read per ring, window and causality), so a pass builds each
        once."""
        torch, cfg, bf16 = self.torch, self.cfg, self.torch.bfloat16
        rows, b = q.shape[:2]
        r = self.rings[i]
        if "last" not in memo:
            memo["last"] = frontier + (b - 1)
        if ("block", r) not in memo:
            positions = frontier[:, None] + self.offsets
            at = columns_at(torch, r, self.tokens, positions.reshape(-1))
            memo["block", r] = positions, beside(self.slots[:rows, None].expand(rows, b).reshape(-1), at), at
        positions, slots, at = memo["block", r]
        self.put(i, slots, None, k.reshape(-1, cfg["kv_heads"], cfg["head_dim"]).to(bf16),
                 v.reshape(-1, cfg["kv_heads"], cfg["head_dim"]).to(bf16), at)
        g = cfg["heads"] // cfg["kv_heads"]
        # a kv head's queries side by side and in BF16, one copy for both
        grouped = q.view(rows, b, cfg["kv_heads"], g, cfg["head_dim"]).permute(0, 2, 3, 1, 4).to(
            bf16, memory_format=torch.contiguous_format).view(rows, cfg["kv_heads"], g * b, cfg["head_dim"])
        last = memo["last"]
        seen, causal_ = window(cfg, i), causal(cfg, i)
        keys, values = self.k[i][:rows], self.v[i][:rows]
        if self.ops is not None and not seen and not causal_:   # every query the same span: row-ops' span attention
            wide = max(16, 1 << (g * b - 1).bit_length())
            padded = grouped.new_zeros(rows, cfg["kv_heads"], wide, cfg["head_dim"])
            padded[:, :, :g * b] = grouped
            out = self.ops.span_attention(padded, keys, values, torch.zeros_like(last), last)[:, :, :g * b]
        else:
            if r:   # a ring's 2r columns: the one past them holds nothing a query reads
                keys, values = keys[:, :, :2 * r], values[:, :, :2 * r]
            count = keys.shape[2]
            if ("mask", r, seen, causal_) not in memo:
                first = (frontier - seen + 1).clamp(min=0) if seen else torch.zeros_like(frontier)
                held = positions_of(torch, r, first, last, count) if r else                     torch.arange(count, device=q.device)[None, :].expand(rows, count)
                query = positions[:, :, None]                                       # [rows][block][1]
                allowed = (held[:, None, :] >= 0) & (held[:, None, :] <= (query if causal_ else last[:, None, None]))
                if seen:
                    allowed = allowed & (query - held[:, None, :] < seen)
                memo["mask", r, seen, causal_] = (~allowed)[:, None, None].expand(rows, 1, g, b, count).reshape(
                    rows, 1, g * b, count)
            # Two products and a softmax, the scores and weights in FP32: on a GPU torch's
            # scaled_dot_product_attention is one kernel that took 300 us a layer for these few queries (measured in
            # a captured round on an RTX 5090, 1.5 ms of a 10 ms round), against 33 us for the three launches here.
            scores = torch.matmul(grouped, keys.transpose(-1, -2)).float() * (cfg["head_dim"] ** -0.5)
            scores.masked_fill_(memo["mask", r, seen, causal_], float("-inf"))
            out = torch.matmul(torch.softmax(scores, dim=-1).to(bf16), values)
        return out.reshape(rows, cfg["kv_heads"], g, b, cfg["head_dim"]).permute(0, 3, 1, 2, 4).reshape(
            rows, b, cfg["heads"] * cfg["head_dim"])

    # -- the draft head (draft:head-device) ------------------------------------------------------------------------------
    def cache_rows(self, taps, positions, prompt=False, tokens=None):
        bf16 = self.torch.bfloat16
        found = context(self.per, self.top, self.cfg, taps[:, :self.taps_width], positions, self._ops(), prompt)
        return [(k.to(bf16), v.to(bf16)) for k, v in found]

    def logits(self, depth, tokens, view, parents=None):
        torch, rows = self.torch, view.rows
        if depth == 0:
            frontier = view.frontier[:rows]
            ids = torch.cat([tokens[:rows, None], self.mask.expand(rows, self.block - 1)], dim=1)
            x = self.m.embed.lookup(ids.reshape(-1)).float().view(rows, self.block, -1) * self.cfg["embed_scale"]
            memo = {}
            ops = self._ops(lambda i, q, k, v: self._attend(i, q, k, v, frontier, memo))
            stash = {}
            hidden = block(self.per, self.top, self.cfg, x, frontier[:, None] + self.offsets, ops, tokens[:rows],
                           stash)[:, 1:]
            flat = hidden.reshape(-1, hidden.shape[-1]).to(torch.bfloat16)
            self.base[:rows] = capped(self.cfg, self.m.raw_logits(flat)).view(rows, self.block - 1, -1)
            if self.spine:   # the last write's rows and each draft row's candidates, for the refinement
                raw, scale, q = stash["last"]
                self.raw[:rows], self.scale[:rows], self.query[:rows] = raw[:, 1:], scale[:, 1:], q[:, 1:]
                self.ids[:rows] = torch.topk(self.base[:rows], self.cfg["bridge"]["head_topk"], dim=-1).indices
            if self.second:
                found = candidates(self.top, self.cfg, hidden, self.base[:rows], self._ops())
                for into, value in zip((self.unary, self.ids, self.projected), found):
                    into[:rows] = value
                self.successors[:rows] = successors(self.top, found[1])   # every depth's, widened by the copy
        if self.spine:
            row = refined(self.top, self.cfg, self.raw[:rows, depth], self.scale[:rows, depth],
                          self.query[:rows, depth], tokens[:rows], self._ops())
            scores = self.m.raw_logits(row.to(torch.bfloat16))
            ids = self.ids[:rows, depth]
            return torch.full_like(scores, float("-inf")).scatter(1, ids, scores.gather(1, ids))
        if not self.second:
            return self.base[:rows, depth]
        return select(self.top, self.unary[:rows, depth], self.ids[:rows, depth], self.projected[:rows, depth],
                      tokens[:rows], self.base.shape[-1], self.successors[:rows, depth])

    def commit_round(self, view):
        """Nothing beyond the next catch-up: it rewrites the positions the block pass wrote that were committed."""


class DFlashDrafter:
    """The draft blocks dflash and dflash2 as the models core asks a drafter technique (DRAFTERS): a published
    companion (never stored in the checkpoint), the layer applications its taps read, its device bytes, and its draft
    head (DFlashHead)."""
    spare = 0

    @staticmethod
    def stored(ck, prefix):
        """A published drafter is stored in a folder of its own, never in the checkpoint."""
        return False

    def __init__(self, model, prefix, spec):
        if not (callable(getattr(model.residual, "row", None))
                or callable(getattr(model.residual, "advance_tapped", None))):
            raise ValueError(f"model-template: a DFlash drafter reads the target's rows at its taps, and the "
                             f"{model.residual.name} residual keeps no single row (residual.py: row, or "
                             f"advance_tapped)")
        self.m, self.companion = model, model.draft_companion
        self.cfg = cfg = settings(self.companion.config)
        if cfg["bias"] or cfg["act"] not in ("silu", "swish"):
            raise ValueError("model-template: the DFlash drafter's layers compute SiLU MLPs without attention biases "
                             f"(its config: attention_bias {cfg['bias']}, hidden_act {cfg['act']})")
        if self.companion.drafter.format == "dflash2" and not (cfg["conv"] and cfg["group"] and cfg["top_k"]):
            raise ValueError("model-template: a DFlash 2 drafter's config names its conv_kernel_size, conv_group_size "
                             "and selector_top_k")
        fmt = self.companion.drafter.format
        if fmt == "dspine" and (cfg["bridge"] is None or cfg["bridge"]["problems"]):
            raise ValueError("model-template: the DSpine drafter's config is not the one its reference serves: "
                             + "; ".join((cfg["bridge"] or {}).get("problems") or ["no selected_prefix_code_bridge"]))
        if fmt != "dspine" and cfg["bridge"] is not None:
            raise ValueError(f"model-template: a {fmt} drafter's config names a DSpine code bridge")
        self.name = {"dflash2": "published DFlash 2 drafter", "dspine": "published DSpine drafter"}.get(
            fmt, "published DFlash drafter")   # the facts' drafter_kind
        self.spare = cfg["block"]   # cache positions a block pass writes from the pending token on
        self.drafter_taps = tuple(self.companion.drafter.taps)
        if len(set(self.drafter_taps)) != len(self.drafter_taps):
            raise ValueError(f"model-template: the DFlash drafter's taps {list(self.drafter_taps)} repeat a layer")

    def taps(self, applications):
        """The layer applications its taps read, in order (the core keeps them so; fc's inputs follow)."""
        return tuple(sorted(entry_taps(self.companion.drafter, applications)))

    def weight_bytes(self, ck, vocabulary):
        """The bytes a block pass reads: its matrices as the draft encoding holds them (option mtp_encode: FP8 or
        NVFP4 where it re-encodes them, BF16 otherwise), the other tensors as stored."""
        held = self.m.options.get("mtp_encode")
        held = ELEMENT.get(held, ELEMENT["bf16"])
        companion, total = self.companion.ck, 0.0
        stored = StoredMatrices(self.companion, None, "cpu")
        for name in companion.names():
            if not name.endswith(MATRICES) or stored.quantized(name):   # its codes and scales as stored
                total += companion.nbytes(name)
                continue
            count = 1
            for size in companion.shape(name):
                count *= size
            total += count * held
        return int(total)

    def device_bytes(self, ck, vocabulary, rows, tokens):
        """Its weights, every round slot's cache of `tokens` positions and its block's logits."""
        cfg = self.cfg
        rings = [ring(window(cfg, i), cfg["block"], tokens) for i in range(cfg["layers"])]
        return (self.weight_bytes(ck, vocabulary) + cache_bytes(rings, rows, tokens, cfg["kv_heads"], cfg["head_dim"])
                + rows * (cfg["block"] - 1) * vocabulary * 4)

    def head(self, taps, rows, widest, tokens, head_matrix):
        order = [self.drafter_taps.index(t) for t in sorted(self.drafter_taps)]
        return DFlashHead(self.m, self.companion, self.cfg, taps, order, rows, widest, tokens)


DRAFTERS = {"dflash": DFlashDrafter, "dflash2": DFlashDrafter, "dspine": DFlashDrafter}
