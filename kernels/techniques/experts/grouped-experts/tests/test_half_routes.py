"""16-bit route rows (Workspace(half=True)): the fp4 and fp8 down passes store each route's row rounded once to BF16, in
every width of items, and the combine sums those rows exactly as it sums the same values in FP32."""
import pytest
import torch

from test_grouped_experts import Experts, dev, gx, routes

HAVE = {"nvfp4": ("fp4", lambda: gx.fp4_available()), "fp8:channel": ("fp8", lambda: gx.fp8_available()),
        "fp8:block": ("fp8", lambda: gx.fp8_available())}


@pytest.mark.kernels_ci
@pytest.mark.parametrize("fmt", list(HAVE))
@pytest.mark.parametrize("tokens, top", [(2, 4), (90, 8), (600, 4)])
def test_half_routes_are_the_fp32_rows_rounded_once(fmt, tokens, top):
    arithmetic, available = HAVE[fmt]
    if not torch.cuda.is_available() or not available():
        pytest.skip(f"the {arithmetic} tensor cores")
    a4 = fmt == "nvfp4"
    experts = Experts(fmt, E=16, H=640, I=384, **({"a4": True} if a4 else {}))
    g = torch.Generator().manual_seed(5)
    x = torch.randn(tokens, experts.H, generator=g).bfloat16().to(dev)
    ids, w = routes(tokens, top, experts.E, g)
    valid = (ids.reshape(-1) >= 0)
    for width, tile in ((None, False), (8, False), (32, False)) + (((64, True),) if a4 else ()):
        full, half = (gx.Workspace(tokens, top, experts.E, experts.H, experts.I, dev, width, tile=tile, half=h)
                      for h in (False, True))
        a, b = (gx.route_outputs(x, ids, experts.store, None, experts.layout, ws, a4, arithmetic) for ws in (full, half))
        assert a.dtype == torch.float32 and b.dtype == torch.bfloat16
        assert torch.equal(b[valid], a[valid].to(torch.bfloat16)), (width, tile)
        kept = torch.where(valid[:, None], b.float(), a)
        assert torch.equal(gx.combine(b, ids, w, None, experts.E), gx.combine(kept, ids, w, None, experts.E))
        rows, gate = torch.randn(tokens, experts.H, device=dev).bfloat16(), torch.randn(tokens, 1, device=dev)
        add = (rows, gate, "sigmoid")
        assert torch.equal(gx.combine(b, ids, w, None, experts.E, add=add), gx.combine(kept, ids, w, None, experts.E, add=add))


@pytest.mark.kernels_ci
def test_half_routes_are_refused_by_the_other_arithmetics():
    experts = Experts("nvfp4", E=4, H=256, I=128, a4=True)
    x, ids = torch.zeros(2, 256, dtype=torch.bfloat16, device=dev), torch.zeros(2, 2, dtype=torch.int64, device=dev)
    ws = gx.Workspace(2, 2, 4, 256, 128, dev, half=True)
    with pytest.raises(ValueError, match="16-bit route rows"):
        gx.route_outputs(x, ids, experts.store, None, experts.layout, ws, True)
