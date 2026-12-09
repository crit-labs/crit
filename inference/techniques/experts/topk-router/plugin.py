"""Expert routing in the router slot: heterogeneous-expert-dispatch's route (routing.py) under one Routing, and its
device form, the same rule over a step's router logits (FP32, ties to the lower expert and group id): one launch of
crit's kernel topk-routing (a warp per token row; built on this GPU, tuned or default knobs) where it builds and the
rule has no group limit, else torch.

The device form is capture-safe: no host synchronization, fixed shapes for a fixed token count, a bias moved to the
device once, at its first (eager) call, and kept. A row with NaN logits (a captured round's junk positions) still
routes: NaN ranks below every number, -inf included, so such a row picks valid distinct experts (the lowest ids when
the whole row is NaN) and its weights are 0. So a captured prompt chunk's padding (prompts:router) routes to valid
experts with finite weights, which the model masks to ids -1 by the batch's valid_t before the experts see them."""
from dataclasses import replace
from pathlib import Path

from .dispatch import routing

HERE = Path(__file__).resolve().parent
KERNEL = "topk-routing"
NAN_KEY, MASKED_KEY = -(1 << 31) + 1, -(1 << 31)   # selection keys: NaN below -inf, experts a group limit drops below NaN
BIASES = 256   # device copies of biases kept


def _sigmoid(torch, x):
    """sigmoid of an FP32 tensor: torch's on CUDA; on the CPU 1 / (1 + exp(-x)), since torch's CPU sigmoid computes a
    call's last few values by another formula than the rest, so a row's values would move with the row count."""
    return torch.sigmoid(x) if x.is_cuda else 1.0 / (1.0 + torch.exp(-x))


def _row_sum(values):
    """The sum over the last dimension as adds in its order, so a row's sum never follows the tensor's other
    dimensions (a reduction kernel's layout can)."""
    total = values[..., 0]
    for j in range(1, values.shape[-1]):
        total = total + values[..., j]
    return total


def order_keys(torch, values):
    """values (FP32) as int32 keys of the same order (-0 and +0 equal), NaN below every number, -inf included."""
    bits = torch.where(values == 0, torch.zeros_like(values), values).view(torch.int32)
    keys = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return torch.where(torch.isnan(values), torch.full_like(keys, NAN_KEY), keys)


class TopKRouter:
    typed = True   # select() reads logits in their dtype and takes weights_dtype (a model's probe)

    def __init__(self, options):
        options = dict(options)
        use_kernel = options.pop("kernel", True)
        self.routing = routing.Routing(**options)
        self._bias = {}
        self.kernel = None
        if use_kernel:
            try:
                import torch
                cuda = torch.cuda.is_available()
            except ImportError:
                cuda = False
            if cuda:
                from crit_plugins.kernels import load_kernel
                self.kernel = load_kernel(KERNEL, folder=HERE)

    def route(self, logits, top, bias=None):
        rule = replace(self.routing, correction_bias=bias is not None)
        return [tuple(list(part) for part in routing.route(row, top, rule, bias)) for row in logits]

    def _device_bias(self, bias, device):
        """A bias as an FP32 device tensor: one on the device as given; another tensor (a CPU one, another dtype) or a
        list converted at its first call and kept, keyed by the tensor and its version (the tensor is held, so its key
        is never reused), so a later or captured call copies nothing."""
        import torch
        if isinstance(bias, torch.Tensor):
            if bias.device == device and bias.dtype == torch.float32:
                return bias
            key = (str(device), id(bias), bias._version)
            if key not in self._bias:
                self._keep(key, (bias, bias.detach().to(device, torch.float32)))
            return self._bias[key][1]
        key = (str(device), tuple(float(b) for b in bias))
        if key not in self._bias:
            self._keep(key, (None, torch.tensor(key[1], dtype=torch.float32, device=device)))
        return self._bias[key][1]

    def _keep(self, key, value):
        self._bias[key] = value
        while len(self._bias) > BIASES:   # a model has a bias a layer: more means fresh tensors each call
            self._bias.pop(next(iter(self._bias)))

    def select(self, logits, top, bias=None, weights_dtype=None):
        """The device form: (ids [tokens][top] int64, weights [tokens][top] FP32) by route()'s rule, of logits in
        FP32, BF16 or FP16 (their FP32 values). weights_dtype BF16 or FP16: each weight the FP32 value of its rounding
        to that dtype (a model that keeps its routing weights at its hidden dtype). Where crit's kernel reads the
        logits' dtype and rounds (its DTYPES), the casts are in its launch; else torch's, around it: the same bits."""
        import torch
        if weights_dtype is torch.float32:
            weights_dtype = None
        rule = replace(self.routing, correction_bias=bias is not None)
        tokens, experts = logits.shape
        rule.validate(experts, top)
        b = self._device_bias(bias, logits.device) if bias is not None else None
        if (self.kernel is not None and logits.is_cuda and rule.selected_groups >= rule.groups
                and experts <= self.kernel.MAX_EXPERTS and top <= self.kernel.MAX_TOP):
            native = logits.dtype in getattr(self.kernel, "DTYPES", (torch.float32,))   # none: a kernel built before
            x = logits if native else logits.float()
            x = x if x.stride(-1) == 1 else x.contiguous()
            args = (x, top, b, rule.scoring == "softmax", rule.score_before_selection, rule.renormalize,
                    rule.renormalize_epsilon, rule.renormalize_floor, rule.scaling)
            if weights_dtype is None:
                return self.kernel.route(*args)
            if hasattr(self.kernel, "DTYPES"):
                return self.kernel.route(*args, weights_dtype=weights_dtype)
            ids, weights = self.kernel.route(*args)
            return ids, weights.to(weights_dtype).float()
        ids, weights = self._torch_select(logits.float(), top, b, rule)
        return ids, weights if weights_dtype is None else weights.to(weights_dtype).float()

    def device_rule(self, logits, top, bias=None, weights_dtype=None):
        """(bias, rule) where select() would run crit's kernel on these logits as they are (their dtype one the kernel
        reads, its weights rounding in its launch): the device bias (or None) and the rule as topk-routing's route
        arguments (softmax, before, renormalize, epsilon, floor, scaling, round), for a launch that routes the rows
        itself by the kernel core's routine (the experts slot's route=: the same ids and weights bit for bit). None
        where select() would take another path (a group limit, torch, a cast of the logits)."""
        import torch
        if weights_dtype is torch.float32:
            weights_dtype = None
        rule = replace(self.routing, correction_bias=bias is not None)
        tokens, experts = logits.shape
        rule.validate(experts, top)
        kernel = self.kernel
        if (kernel is None or not logits.is_cuda or rule.selected_groups < rule.groups or experts > kernel.MAX_EXPERTS
                or top > kernel.MAX_TOP or logits.dtype not in getattr(kernel, "DTYPES", ()) or logits.stride(-1) != 1
                or weights_dtype not in (None, torch.bfloat16, torch.float16)):
            return None
        b = self._device_bias(bias, logits.device) if bias is not None else None
        rounding = {None: 0, torch.bfloat16: 1, torch.float16: 2}[weights_dtype]
        return b, (rule.scoring == "softmax", rule.score_before_selection, rule.renormalize, rule.renormalize_epsilon,
                   rule.renormalize_floor, rule.scaling, rounding)

    def exactness(self):
        """The level its rows keep (crit_plugins.exactness): crit's kernel routes a token row in a warp of its own, and
        torch's select reduces along each row only (a softmax and a top-k over the row, its sums as adds in column
        order: _row_sum) and computes the CPU's sigmoid from exp (_sigmoid: one formula for every value whatever the
        row count), so a token's ids and weights are its own at any row count (row-exact) and a prompt token, through
        the same call, routes as the same token decoded (exact); the device tests hold a token alone to its bits in
        calls of other lengths."""
        return {"decode": "row-exact", "prompt": "exact"}

    def _torch_select(self, x, top, b, rule):
        """select() in torch operations: a rule with a group limit, the CPU, or no kernel."""
        import torch
        tokens, experts = x.shape
        if not rule.score_before_selection:
            scores = x
        else:
            scores = torch.softmax(x, -1) if rule.scoring == "softmax" else _sigmoid(torch, x)
        choice = scores + b if b is not None else scores
        keys = order_keys(torch, choice)   # NaN below every number, -inf included: a junk row still routes
        if rule.selected_groups < rule.groups:
            size = experts // rule.groups
            low = torch.full_like(choice, float("-inf"))
            ranked = torch.where(torch.isnan(choice), low, choice)   # a group's score counts a NaN as -inf
            rank = _row_sum(ranked.view(tokens, rule.groups, size).topk(rule.group_score_top, -1).values)
            kept = torch.sort(order_keys(torch, rank), dim=-1, descending=True, stable=True).indices
            kept = kept[:, :rule.selected_groups]
            allowed = torch.zeros(tokens, rule.groups, dtype=torch.bool, device=x.device).scatter_(1, kept, True)
            keys = keys.masked_fill(~allowed.repeat_interleave(size, 1), MASKED_KEY)
        ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :top]
        if rule.score_before_selection:
            weights = scores.gather(1, ids)
        elif rule.scoring == "softmax":
            weights = torch.softmax(x.gather(1, ids), -1)
        else:
            weights = _sigmoid(torch, x.gather(1, ids))
        if rule.renormalize:
            weights = weights / torch.clamp(_row_sum(weights)[..., None] + rule.renormalize_epsilon,
                                            min=rule.renormalize_floor)
        weights = weights * rule.scaling
        return ids, torch.where(torch.isnan(weights), torch.zeros_like(weights), weights)


def create(context, options, parts):
    return TopKRouter(options)
