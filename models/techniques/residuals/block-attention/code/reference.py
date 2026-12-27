"""block-attention's row operations in float64: the references of its operations (operations.json), which crit's
kernel row-ops (structure summary-mix) is held to: exact arithmetic on the inputs as given."""
import torch

EPS = 1e-6


def _rms(x):
    x = x.double()
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + EPS)


def summary_mix(blocks, h, query):
    """[t][Q][H]: per token, softmax over its N summaries blocks [t][N][H] and its row h [t][H] (all normed without a
    weight) of query . rms(v) / sqrt(H), for each query [Q][H], and the weighted sum of the rms(v)."""
    stacked = _rms(torch.cat([blocks.double(), h.double()[:, None, :]], dim=1))          # [t][N + 1][H]
    scores = torch.einsum("qh,tnh->tqn", query.double(), stacked) * stacked.shape[-1] ** -0.5
    return torch.einsum("tqn,tnh->tqh", torch.softmax(scores, dim=-1), stacked)
