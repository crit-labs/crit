"""The CPU tier: nvfp4 (W4A4) and int4 (W4A8) experts computed in host-expert-arithmetic's
declared integer block order, the native tier and the torch path giving the same bits, a token's result the same alone
as beside other rows, a store of bundles read in place the same as loaded experts, and within the quantization's error
of the dense FP64 block of the same weights."""
from pathlib import Path
import random
import sys
import unittest

try:
    import torch
except ImportError:  # the device form's tensors are torch's
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offload_code  # noqa: E402

HIDDEN, INTER, EXPERTS = 256, 128, 6


class Tier:
    """EXPERTS experts in a CPU tier, and a layer's routes through it."""

    def __init__(self, format, native):
        self.format, self.bundles = format, offload_code.module("cpu_bundles")
        self.tier = offload_code.module("cpu_tier").CpuTier(
            HIDDEN, INTER, format, offload_code.source("arithmetic"),
            Path(offload_code.source("quantized").__path__[0]), native=native, workers=3, pin=False)

    def load(self, expert, gate_up, down):
        self.tier.add(expert, self.bundles.pack(gate_up, down, self.format))

    def forward(self, x, ids, weights):
        flat = ids.reshape(-1)
        routes = (flat >= 0).nonzero(as_tuple=True)[0]
        y = torch.zeros(ids.numel(), HIDDEN)
        y[routes] = self.tier.compute(flat[routes], routes // ids.shape[1], x.bfloat16().float())
        return self.tier.combine(y, ids, weights)


def stored(generator, hidden, inter, format, per_row):
    """An expert's stored tensors by role: random codes, E4M3 block scales, global and input scales (divisors)."""
    def matrix(rows, cols, input_scale):
        return {"weight": torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=generator),
                "scale": torch.randint(0x28, 0x48, (rows, cols // 16), dtype=torch.uint8, generator=generator),
                "global_scale": (torch.rand(rows, generator=generator) * 100 + 50) if per_row else torch.tensor(80.0),
                "input_scale": torch.tensor(input_scale)}
    return matrix(2 * inter, hidden, 12.0), matrix(hidden, inter, 3.0)


def dense(matrix, format):
    """The FP64 weights a stored matrix means (W = value * scale / global)."""
    codes = matrix["weight"]
    low, high = (codes & 15).long(), (codes >> 4).long()
    nib = torch.stack([low, high], -1).reshape(codes.shape[0], -1)
    if format == "int4":
        values = torch.where(nib < 8, nib, nib - 16).double()
    else:
        magnitude = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
        values = torch.where(nib < 8, magnitude[nib & 7], -magnitude[nib & 7])
    table = torch.tensor([float(torch.tensor(b, dtype=torch.uint8).view(torch.float8_e4m3fn).float()) for b in range(256)],
                         dtype=torch.float64)
    scales = table[matrix["scale"].long()].repeat_interleave(16, dim=1)
    g = matrix["global_scale"].double().reshape(-1, 1)
    return values * scales / g


@unittest.skipIf(torch is None, "the device form's tensors are torch's")
class CpuTierTests(unittest.TestCase):
    def experts(self, format="nvfp4", native=None, seed=7):
        experts, generator, matrices = Tier(format, native), torch.Generator().manual_seed(seed), {}
        self.addCleanup(experts.tier.close)
        for e in range(EXPERTS):
            matrices[e] = stored(generator, HIDDEN, INTER, format, per_row=e % 2 == 0)
            experts.load(e, *matrices[e])
        return experts, matrices

    def routes(self, seed=11, tokens=5, top=4):
        rng = random.Random(seed)
        ids = torch.tensor([rng.sample(range(EXPERTS), top) for _ in range(tokens)], dtype=torch.int64)
        ids[1, 2] = -1
        weights = torch.rand(tokens, top, generator=torch.Generator().manual_seed(seed))
        x = torch.randn(tokens, HIDDEN, generator=torch.Generator().manual_seed(seed + 1)).bfloat16()
        return x, ids, weights

    def test_each_route_is_the_declared_order_and_the_sum_is_in_route_order(self):
        for format in ("nvfp4", "int4"):
            with self.subTest(format=format):
                experts, _ = self.experts(format)
                x, ids, weights = self.routes()
                out = experts.forward(x, ids, weights)
                tier = experts.tier
                y = torch.zeros(ids.numel(), HIDDEN)
                for r, e in enumerate(ids.reshape(-1).tolist()):
                    if e >= 0:
                        y[r] = tier.expert_rows(e, x[r // ids.shape[1]:r // ids.shape[1] + 1].float())[0]
                expected = tier.declared.combine(y, ids, weights)
                self.assertTrue(torch.equal(out.view(torch.int32), expected.view(torch.int32)))

    def test_the_native_tier_and_the_torch_path_give_the_same_bits(self):
        for format in ("nvfp4", "int4"):
            with self.subTest(format=format):
                native, _ = self.experts(format)
                if not native.tier.native:
                    self.skipTest("the native tier does not build here")
                fallback, _ = self.experts(format, False)
                x, ids, weights = self.routes(seed=5, tokens=7, top=6)
                self.assertTrue(torch.equal(native.forward(x, ids, weights), fallback.forward(x, ids, weights)))

    def test_interleaved_codes_give_the_rows_layouts_bits(self):
        for format in ("nvfp4", "int4"):
            with self.subTest(format=format):
                experts, _ = self.experts(format)
                tier = experts.tier
                if not tier.native:
                    self.skipTest("the native tier does not build here")
                plan, keys = tier.plan["components"], sorted(tier.entries)
                for key in keys:   # the same experts again under new keys, their codes interleaved
                    bundle = tier.entries[key][0]
                    gate_up = bundle[plan["gate_up"][0]:plan["gate_up"][0] + 2 * INTER * HIDDEN // 2]
                    down = bundle[plan["down"][0]:plan["down"][0] + HIDDEN * INTER // 2]
                    tier.add(key + 1000, bundle, (tier.interleave(gate_up, 2 * INTER, HIDDEN),
                                                  tier.interleave(down, HIDDEN, INTER)))
                x = torch.randn(4, HIDDEN, generator=torch.Generator().manual_seed(3))
                rng = random.Random(4)
                picked = [rng.choice(keys) for _ in range(12)]
                tokens = torch.tensor([rng.randrange(4) for _ in picked], dtype=torch.int32)
                rows = tier.compute(torch.tensor(picked, dtype=torch.int32), tokens, x)
                interleaved = tier.compute(torch.tensor([k + 1000 for k in picked], dtype=torch.int32), tokens, x)
                self.assertTrue(torch.equal(rows.view(torch.int32), interleaved.view(torch.int32)))

    def test_a_token_alone_gives_its_bits_beside_other_rows(self):
        # The declared order of both phases: a prompt chunk's token (beside other rows) has the bits
        # of the same token decoded alone, each route in the declared order (the test above)
        experts, _ = self.experts()
        x, ids, weights = self.routes(seed=3, tokens=8, top=6)
        batched = experts.forward(x, ids, weights)
        for t in range(8):
            alone = experts.forward(x[t:t + 1].clone(), ids[t:t + 1].clone(), weights[t:t + 1].clone())
            self.assertTrue(torch.equal(alone[0], batched[t]), f"token {t}")

    def test_fp32_or_bf16_x_give_the_same_bits(self):
        experts, _ = self.experts()
        x, ids, weights = self.routes(seed=13)
        xf = x.float() + 1e-3 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(experts.forward(xf, ids, weights), experts.forward(xf.bfloat16(), ids, weights)))

    def test_it_is_within_the_quantization_error_of_the_dense_block(self):
        for format, bound in (("nvfp4", 0.25), ("int4", 0.08)):
            with self.subTest(format=format):
                experts, matrices = self.experts(format)
                x, ids, weights = self.routes(seed=9, tokens=6, top=4)
                out = experts.forward(x, ids, weights).double()
                want = torch.zeros_like(out)
                for t in range(ids.shape[0]):
                    for j in range(ids.shape[1]):
                        e = int(ids[t, j])
                        if e < 0:
                            continue
                        gu, dn = (dense(m, format) for m in matrices[e])
                        g, u = (gu @ x[t].double()).chunk(2)
                        want[t] += float(weights[t, j]) * (dn @ (torch.nn.functional.silu(g) * u))
                error = (out - want).norm() / want.norm()
                self.assertLess(float(error), bound)

    def test_nvfp4_experts_without_input_scales_are_refused(self):
        gate_up, down = stored(torch.Generator().manual_seed(1), HIDDEN, INTER, "nvfp4", True)
        del gate_up["input_scale"]
        with self.assertRaisesRegex(ValueError, "input scales"):
            self.experts()[0].load(0, gate_up, down)


if __name__ == "__main__":
    unittest.main()
