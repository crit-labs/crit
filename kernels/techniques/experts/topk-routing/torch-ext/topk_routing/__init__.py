"""Top-k expert routing of router logits in one kernel, a warp per token row (crit's kernel topk-routing, which crit's
topk-router plugin loads, built on this GPU with the engine's tuning or the default knobs): softmax or sigmoid scores
before or after selection, a correction bias that only changes the selection, renormalization and scaling; ties to the
lower expert id; NaN logits rank below every number (-inf included), so a row of NaN logits still picks valid distinct
experts, with weights 0. One launch, no host synchronization.

    ids, weights = route(logits, top, bias=None, softmax=True, before=False, renormalize=False, weights_dtype=None)
"""
import torch

from ._ops import ops

__all__ = ["DTYPES", "MAX_EXPERTS", "MAX_TOP", "route"]

MAX_EXPERTS, MAX_TOP = 1024, 32
DTYPES = (torch.float32, torch.bfloat16, torch.float16)   # the logits it reads; the last two also round weights
_ROUND = {None: 0, torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


def route(logits, top, bias=None, softmax=True, before=False, renormalize=False, epsilon=0.0, floor=0.0, scaling=1.0,
          ids=None, weights=None, weights_dtype=None):
    """(ids [tokens][top] int64 in selection order, weights [tokens][top] FP32) of logits [tokens][experts] FP32,
    BF16 or FP16 (read as their FP32 values: the bits of the call on logits.float()). weights_dtype BF16 or FP16:
    each weight the FP32 value of its rounding to that dtype (weights.to(dtype).float()), as a model that keeps its
    routing weights at its hidden dtype rounds them."""
    if weights_dtype not in _ROUND:
        raise ValueError(f"weights_dtype is BF16, FP16 or FP32, not {weights_dtype}")
    tokens = logits.shape[0]
    ids = torch.empty(tokens, top, dtype=torch.int64, device=logits.device) if ids is None else ids
    weights = torch.empty(tokens, top, dtype=torch.float32, device=logits.device) if weights is None else weights
    ops.route(logits, int(top), bias, bool(softmax), bool(before), bool(renormalize), float(epsilon), float(floor),
              float(scaling), ids, weights, _ROUND[weights_dtype])
    return ids, weights
