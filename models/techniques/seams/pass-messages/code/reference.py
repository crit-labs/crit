"""pass-messages' row operations in float64: the references of its operations (operations.json), which crit's
kernel row-ops (structures pair-norm, gated-join, low-rank-gates) is held to. The roundings to BF16 that the
operations name are part of them; everything else is exact arithmetic on the inputs as given."""
import torch

EPS = 1e-6


def _rms(x):
    x = x.double()
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + EPS)


def pair_norm(x, message):
    """[t][2H]: [rms(x), rms(message)] before the output's BF16 rounding."""
    return torch.cat([_rms(x), _rms(message)], dim=-1)


def gated_join(x, message, f=None, a=None, down=None, up=None):
    """(1 - tanh(f)) * x + tanh(a) * message. Without f and a, from the low-rank gates: x and message [t][G][H],
    g = bf16(down_i . bf16([rms(x), rms(message)])) (down [G][rank][2H]), [f; a] = up_i . g (up [G][2H][rank])."""
    if f is None:
        joined = torch.cat([_rms(x), _rms(message)], dim=-1).to(torch.bfloat16).double()  # [t][G][2H]
        g = torch.einsum("grk,tgk->tgr", down.double(), joined).to(torch.bfloat16).double()
        fa = torch.einsum("gkr,tgr->tgk", up.double(), g)
        hidden = x.shape[-1]
        f, a = fa[..., :hidden], fa[..., hidden:]
    return (1.0 - torch.tanh(f.double())) * x.double() + torch.tanh(a.double()) * message.double()
