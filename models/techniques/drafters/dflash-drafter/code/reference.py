"""dflash-drafter's grouped dynamic convolution in float64: the reference of its operation (operations.json), which
crit's kernel row-ops (structure dynamic-conv) is held to."""
import torch


def dynamic_conv(h, dynamic, base, group):
    """[rows][block][hidden]: y[t] = the sum over the taps o <= t of (base[o] + dynamic[t][o][c // group]) * h[t - o]
    at every value c, over each row's block of positions h [rows][block][hidden] (none before its first); dynamic
    [rows][block][taps][hidden / group], base [taps][hidden]."""
    rows, block, hidden = h.shape
    h, dynamic, base = h.double(), dynamic.double(), base.double()
    out = torch.zeros_like(h)
    for o in range(base.shape[0]):
        kernel = base[o] + dynamic[:, :, o].repeat_interleave(group, dim=-1)        # [rows][block][hidden]
        out[:, o:] += kernel[:, o:] * h[:, :block - o]
    return out
