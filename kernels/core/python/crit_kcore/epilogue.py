"""crit's kernel core for Triton: epilogue functions (kernels/core/README.md, "epilogue"): the activations kernels apply
to a finished FP32 value before they store it, one definition each. A kernel that fuses another's element-wise work
(a prologue that makes its operand as it loads it, an epilogue that finishes its output) calls the definition the
separate kernel calls, on the same rounded values, so the fused value has the separate kernels' bits
(kernels/TEMPLATES.md, "Kernels that fuse")."""
import triton
import triton.language as tl
from triton.language.extra import libdevice

# act(): 0 silu, 1 gelu (erf), 2 gelu_tanh, 3 sigmoid, 4 none (the value itself), 5 relu.
SILU, GELU, GELU_TANH, SIGMOID, IDENTITY, RELU = 0, 1, 2, 3, 4, 5


@triton.jit
def sigmoid(x):
    """1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def act(g, ACT: tl.constexpr):
    """The activation ACT of g (codes above); gelu_tanh as g sigmoid(2u), finite for every u."""
    if ACT == 0:
        out = g * sigmoid(g)
    elif ACT == 1:
        out = 0.5 * g * (1.0 + tl.erf(g * 0.7071067811865476))
    elif ACT == 2:
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        # 0.5 g (1 + tanh(u)) = g sigmoid(2u): finite for every u
        out = g * sigmoid(2.0 * inner)
    elif ACT == 3:
        out = sigmoid(g)
    elif ACT == 5:
        out = tl.where(g > 0.0, g, 0.0)
    else:
        out = g
    return out


@triton.jit
def act_mul(g, u, ACT: tl.constexpr):
    """A gated product's value act(g) * u in FP32 (fused-norms' act_mul_kernel, decode-gemv's act_mul prologue)."""
    return act(g, ACT) * u


@triton.jit
def sigmoid_torch(g):
    """torch's sigmoid on CUDA, bit for bit: 1 / (1 + exp(-g)) with the CUDA math library's exp and an IEEE division
    (epilogue.cuh's sigmoid_torch)."""
    return tl.math.div_rn(tl.full(g.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-g))


@triton.jit
def softplus_decay(x, bias, rate):
    """-rate * softplus(x + bias) in FP32, softplus(v) v past 20 and log1p(exp(v)) below with the CUDA math library's
    exp and log1p (the values torch's softplus gives on CUDA): a state-space or gated linear-attention layer's
    log-decay (fused-norms' softplus_decay_kernel, decode-gemv's softplus_decay epilogue)."""
    v = x + bias
    soft = tl.where(v > 20.0, v, libdevice.log1p(libdevice.exp(v)))   # exp overflowing past 88 is not chosen
    return -rate * soft


@triton.jit
def gated_add(x, y, g, m, HAS_GATE: tl.constexpr, ACT: tl.constexpr):
    """x + act(g) * y in FP32, the product rounded before the sum (selected by the mask m: never one fused multiply-
    add); ACT 3 (sigmoid) is torch's on CUDA, bit for bit: the CUDA math library's exp and an IEEE division (epilogue.cuh's
    sigmoid_torch); without a gate x + y (fused-norms' gated_add_kernel; epilogue.cuh's gated_add, the CUDA form)."""
    if HAS_GATE:
        if ACT == 3:
            y = sigmoid_torch(g) * y
        else:
            y = act(g, ACT) * y
        y = tl.where(m, y, 0.0)   # the product as its own value: a select between it and the sum, never one fma
    return x + y


@triton.jit
def silu_gates(x, inverse):
    """(sigmoid(d), d) of d = x * inverse: a low-rank mix's activation is sigmoid(d) * d, its gates sigmoid(d) *
    scale (fused-norms' silu_gates_kernel, decode-gemv's silu_gates epilogue)."""
    d = x * inverse
    return act(d, 3), d
