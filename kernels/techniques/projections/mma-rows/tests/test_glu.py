"""glu: an MLP's gate and up rows interleaved by eights (interleave_glu) in one matrix give out [M][N / 2] =
silu(gate) * up of the two projections as they are stored: against the two projections called apart and the product
applied to their 16-bit outputs, every format and instruction, with and without splits of K, in the decode tile and the
prompt tiles; each row's bits the same alone and beside others."""
import pytest
import torch

from test_mma_rows import (FORMATS, INPUT_SCALE, KINDS, activations, call, configurations, configured, dev, matrix, mr,
                           same, scratch, to_blocked)

PROMPTS = FORMATS + [kind for kind in KINDS if kind[1] in mr.CODE_STEPS]   # the FP8 MMA has no prompt tile


def interleaved(gate, up, blocked):
    """The glu matrix of two stored matrices (w, scales, row_scale), scales row major from matrix(blocked=False)."""
    w = mr.interleave_glu(gate[0], up[0])
    scales = None if gate[1] is None else mr.interleave_glu(gate[1].view(up[0].shape[0], -1), up[1].view(up[0].shape[0], -1))
    return w, to_blocked(scales) if blocked else scales, None if gate[2] is None else mr.interleave_glu(gate[2], up[2])


def stored_pair(weights, inter, k, blocked):
    gate, up = matrix(weights, inter, k, False, seed=5)[0], matrix(weights, inter, k, False, seed=6)[0]
    whole = interleaved(gate, up, blocked)
    if blocked:
        gate, up = ((w, to_blocked(scales.view(inter, -1)), row_scale) for w, scales, row_scale in (gate, up))
    return gate, up, whole


def apart(x, stored, kind, splits, prompt=False):
    if not prompt:
        return call(x, stored, *kind, dtype=torch.bfloat16, splits=splits)
    w, scales, row_scale = stored
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device=dev)
    return mr.mm_prompt(x, w, out, kind[0], scales, row_scale, kind[1], INPUT_SCALE, kind[2], splits,
                        scratch(*x.shape, kind[1]))


def fused(x, stored, kind, splits, prompt=False, module=mr):
    w, scales, row_scale = stored
    out = torch.empty(x.shape[0], w.shape[0] // 2, dtype=torch.bfloat16, device=dev)
    if not prompt:
        return call(x, stored, *kind, splits=splits, out=out, module=module, glu=True)
    return mr.mm_prompt(x, w, out, kind[0], scales, row_scale, kind[1], INPUT_SCALE, kind[2], splits,
                        scratch(*x.shape, kind[1]), glu=True, partial=torch.empty(1 << 20, dtype=torch.float32, device=dev),
                        counters=torch.zeros(1 << 14, dtype=torch.int32, device=dev))


def within_activation(got, gate, up):
    """got within one BF16 step (the activation's exp may round otherwise) of silu(gate) * up."""
    gate, up = gate.float(), up.float()
    want = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).float()
    bad = (got.float() - want).abs() > want.abs().clamp_min(1e-30) * 2.0 ** -7 + 1e-6
    assert not bad.any(), f"{int(bad.sum())} of {bad.numel()} outputs beyond one BF16 step"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("splits", [1, 3])
def test_glu_is_the_product_of_the_two_projections(kind, splits):
    gate, up, whole = stored_pair(kind[0], 136, 1024, kind[2])
    x = activations(9, 1024)
    got = fused(x, whole, kind, splits)
    within_activation(got, apart(x, gate, kind, splits), apart(x, up, kind, splits))
    assert same(fused(x[2:3].clone(), whole, kind, splits), got[2:3])


@pytest.mark.parametrize("kind", PROMPTS)
@pytest.mark.parametrize("splits", [1, 2])
def test_the_prompt_tiles_give_the_decode_tiles_glu_bits(kind, splits):
    gate, up, whole = stored_pair(kind[0], 136, 1024, kind[2])
    x = activations(150, 1024)
    got = fused(x, whole, kind, splits, True)
    within_activation(got, apart(x, gate, kind, splits, True), apart(x, up, kind, splits, True))
    for index in configurations(kind[1]):
        with configured(kind[1], index) as module:
            assert same(fused(x[:40].clone(), whole, kind, splits, module=module), got[:40]), index


def test_glu_refuses_what_it_cannot_pair():
    w, scales, row_scale = matrix("bf16", 24, 256)[0]
    x = activations(2, 256)
    with pytest.raises(RuntimeError):
        mr.mm_rows(x, w, torch.empty(2, 12, dtype=torch.bfloat16, device=dev), "bf16", glu=True)
    with pytest.raises(ValueError):
        mr.interleave_glu(torch.zeros(12, 4), torch.zeros(12, 4))
