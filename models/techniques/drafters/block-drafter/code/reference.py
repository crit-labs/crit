"""block-drafter's row operations in float64: the references of its operations (operations.json), which crit's kernel
row-ops (structures span-attention, gated-step, capped-add) is held to."""
import torch


def span_attention(q, k, v, first, last):
    """[rows][kv heads][G][D]: each row's queries q [rows][kv heads][G][D] over its keys and values k, v
    [rows][kv heads][T][D] at positions first[r] .. last[r], every query seeing all of them, scaled by D^-1/2."""
    t = k.shape[2]
    at = torch.arange(t, device=q.device)[None, :]
    keep = (at >= first.long()[:, None]) & (at <= last.long()[:, None])                  # [rows][T]
    scores = torch.einsum("rkgd,rktd->rkgt", q.double(), k.double()) * q.shape[-1] ** -0.5
    scores = scores.masked_fill(~keep[:, None, None, :], float("-inf"))
    return torch.einsum("rkgt,rktd->rkgd", torch.softmax(scores, dim=-1), v.double())


def gated_step(rows, state, table, ids, w):
    """(state', tanh(out)), each [t][R]: [gate | cand | out] = rows [t][3R] + w [3R][2R] . [state, table[ids]], state' =
    g * state + (1 - g) * tanh(cand) with g = sigmoid(gate)."""
    r = table.shape[1]
    raw = rows.double() + torch.cat([state.double(), table[ids].double()], dim=-1) @ w.double().T
    g = torch.sigmoid(raw[:, :r])
    return g * state.double() + (1 - g) * torch.tanh(raw[:, r:2 * r]), torch.tanh(raw[:, 2 * r:])


def capped_add(a, b, bias, cap=0.0):
    """a + b + bias, with a cap cap * tanh(that / cap)."""
    y = a.double() + b.double() + bias.double()
    return torch.tanh(y / cap) * cap if cap else y
