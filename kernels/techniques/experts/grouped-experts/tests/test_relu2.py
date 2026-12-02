"""An ungated relu^2 block (activation 3, relu2: experts with no gate rows): gate_up holds the inter up rows alone, which take
the gate's place too, so the product relu(gate) * up is relu(up)^2. Its bundles are a gated bundle's up rows and its
down; the FP4 tensor cores (decode and prompt items) and the BF16 path over them against the FP64 reference, and a
route's bits the same in every item width."""
import pytest
import torch

from test_grouped_experts import Experts, dev, gx, quantize, routes

ALIGN = 16


def _up(n):
    return -(-n // ALIGN) * ALIGN


def ungated(experts):
    """(store, layout) of an ungated nvfp4 block from a gated one's bundles: each bundle's up rows (I .. 2I) and down."""
    fmt, nbytes, gu, gus, gui, dn, dns, dni, inp, H, I = experts.layout[:11]
    parts = [("gu", gu, I * (H // 2), I * (H // 2)), ("gus", gus, I * (H // 16), I * (H // 16)),
             ("gui", gui, I * 4, I * 4), ("dn", dn, 0, H * (I // 2)), ("dns", dns, 0, H * (I // 16)),
             ("dni", dni, 0, H * 4), ("inp", inp, 0, 16)]
    at, offsets = 0, {}
    for name, _, _, size in parts:
        offsets[name] = at
        at += _up(size)
    store = torch.zeros(experts.E, at, dtype=torch.uint8, device=dev)
    for name, old, skip, size in parts:
        store[:, offsets[name]:offsets[name] + size] = experts.store[:, old + skip:old + skip + size]
    layout = [fmt, at, offsets["gu"], offsets["gus"], offsets["gui"], offsets["dn"], offsets["dns"], offsets["dni"],
              offsets["inp"], H, I, 0, gx.ACTIVATIONS["relu2"]]
    return store, layout


def reference(experts, x, ids, weights):
    x = x.bfloat16().double().cpu()
    I = experts.I
    out = torch.zeros(x.shape[0], experts.H, dtype=torch.float64)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e < 0:
                continue
            xin = quantize(x[t:t + 1].float(), experts.inputs[e][0])[0] if experts.a4 else x[t]
            up = experts.gate_up[e][I:] @ xin
            h = torch.relu(up) ** 2
            h = quantize(h[None].float(), experts.inputs[e][1])[0] if experts.a4 else h.float().bfloat16().double()
            out[t] += float(weights[t, j]) * (experts.down[e] @ h)
    return out


def run(experts, store, layout, x, ids, w, arithmetic, width=None, tile=False):
    ws = gx.Workspace(ids.shape[0], ids.shape[1], experts.E, experts.H, experts.I, dev, width,
                      **({"tile": True} if tile else {}))
    if arithmetic is None:
        return gx.forward(x, ids, w, store, None, layout, ws, experts.a4)
    return gx.forward(x, ids, w, store, None, layout, ws, True, None, arithmetic)


@pytest.mark.parametrize("a4,arithmetic", [(True, "fp4"), (False, None), (True, None)])
@pytest.mark.parametrize("H,I", [(256, 128), (1024, 384)])
def test_a_relu2_block_matches_the_fp64_reference(a4, arithmetic, H, I):
    experts = Experts("nvfp4", H=H, I=I, a4=a4, seed=21)
    store, layout = ungated(experts)
    g = torch.Generator().manual_seed(22)
    x = torch.randn(17, H, generator=g).bfloat16().to(dev)
    ids, w = routes(17, 3, experts.E, g)
    out = run(experts, store, layout, x, ids, w, arithmetic).double().cpu()
    ref = reference(experts, x, ids.cpu(), w.cpu())
    scale = ref.abs().max()
    assert (out - ref).abs().max() <= (3e-2 if a4 else 5e-3) * scale, float((out - ref).abs().max() / scale)


@pytest.mark.skipif(not gx.fp4_available(), reason="the FP4 tensor cores")
def test_a_relu2_route_keeps_its_bits_in_decode_and_prompt_items():
    experts = Experts("nvfp4", E=16, H=1024, I=384, a4=True, seed=23)
    store, layout = ungated(experts)
    g = torch.Generator().manual_seed(24)
    T, top = 90, 6
    x = torch.randn(T, experts.H, generator=g).bfloat16().to(dev)
    ids, _ = routes(T, top, experts.E, g)

    def rows(x, ids, width=None, tile=False):
        ws = gx.Workspace(ids.shape[0], ids.shape[1], experts.E, experts.H, experts.I, dev, width, tile=tile)
        return gx.route_outputs(x, ids, store, None, layout, ws, True, "fp4").clone()

    full = rows(x, ids)
    valid = (ids.reshape(-1) >= 0).cpu()
    for width, tile in ((8, False), (32, False), (64, False), (64, True)):
        for first, count in ((0, 1), (17, 1), (3, 7), (T // 3, T - T // 3)):
            part = rows(x[first:first + count].clone(), ids[first:first + count].clone(), width, tile)
            sel = valid[first * top:(first + count) * top]
            assert torch.equal(part[sel], full[first * top:(first + count) * top][sel]), (width, tile, first, count)
