"""attention-state's low-precision prompt attention (code/low_precision.py): its host form within the contract's
variants of exact attention (crit_kernels.contracts, paged-attention: int8-qk, int8-qk-fp8-pv, fp4-qk-fp8-pv, fp8-qk-fp8-pv,
fp8x1-qk-fp8-pv), keys'
smoothing against a shared channel bias, a row's bits following its own position only, the group holding a row's own
position in 16 bits, the quantizers' rules, and the torch fallback (FP32) beside the host form (FP64). CPU only."""
import importlib.util
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "kernels"))
_spec = importlib.util.spec_from_file_location("low_precision", Path(__file__).resolve().parents[1] / "code" /
                                               "low_precision.py")
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)
from crit_kernels import contracts  # noqa: E402

FORMS = (("int8", "16"), ("int8", "fp8"), ("fp4", "fp8"))


def exact(q, keys, values, positions):
    seen = torch.arange(keys.shape[0])[None, :] <= positions[:, None]
    return contracts.attention(q.double(), keys.double(), values.double(), seen, q.shape[-1] ** -0.5)[0]


def inputs(n=700, T=200, hq=4, hkv=2, d=64, bias=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, hq, d, generator=g).bfloat16()
    keys = (torch.randn(n, hkv, d, generator=g) + bias * torch.randn(1, hkv, d, generator=g)).bfloat16()
    values = torch.randn(n, hkv, d, generator=g).bfloat16()
    return q, keys, values, torch.arange(n - T, n)


class LowPrecisionTests(unittest.TestCase):
    def test_each_form_is_within_its_contract_variant_of_exact_attention(self):
        for d in (64, 128):
            q, keys, values, positions = inputs(d=d)
            want = exact(q, keys, values, positions)
            for qk, pv in FORMS:
                for group in lp.GROUPS:
                    with self.subTest(d=d, qk=qk, pv=pv, group=group):
                        got, _ = lp.prompt_attention(q, keys, values, positions, qk=qk, pv=pv, group=group)
                        name = lp.arithmetic(next(k for k, v in lp.FORMS.items() if v == (qk, pv)))
                        self.assertIsNone(contracts.check("paged-attention", got, want, arithmetic=name))

    def test_the_fp8_form_multiplies_stored_codes_within_its_variant_of_exact_attention(self):
        # Keys and values as fp8:row pages hold them (E4M3 codes at a row's scale)
        for d, form in ((256, "fp8"), (64, "fp8"), (128, "fp8"), (256, "fp8x1"), (128, "fp8x1")):
            q, keys, values, positions = inputs(d=d)
            stored = []
            for x in (keys, values):
                s = (x.double().abs().amax(-1) / lp.E4M3_MAX).clamp(min=lp.TINY)
                stored.append((lp._e4m3(x.double() / s[..., None]) * s[..., None], s))
            (keys, _), (values, scales) = stored
            want = exact(q, keys, values, positions)
            got, _ = lp.prompt_attention(q, keys, values, positions, qk=form, pv="fp8", value_scales=scales)
            self.assertIsNone(contracts.check("paged-attention", got, want, arithmetic=lp.arithmetic(f"{form}-fp8")))
            for rows in (slice(0, 1), slice(37, 101)):
                part, _ = lp.prompt_attention(q[rows], keys, values, positions[rows], qk=form, pv="fp8",
                                              value_scales=scales)
                self.assertLess((part - got[rows]).abs().max().item(), 1e-12)   # (FP64 products in another batch)
        with self.assertRaisesRegex(ValueError, "groups of 64"):
            lp.prompt_attention(q, keys, values, positions, qk="fp8", pv="16")
        # Its groups are the head width's own, on every GPU: 64 positions, 32 past 128-wide heads
        self.assertEqual([lp.group_of("fp8", d) for d in (64, 128, 256)], [64, 64, 32])
        self.assertEqual([lp.group_of("fp8x1", d) for d in (64, 128, 256)], [64, 64, 64])
        self.assertEqual(lp.group_of("int8", 256), 64)
        with self.assertRaisesRegex(ValueError, "groups of 64 at this width"):
            lp.prompt_attention(q, keys, values, positions, qk="fp8", pv="fp8", group=32)

    def test_smoothing_keeps_a_shared_key_bias_out_of_the_error(self):
        # Keys with a channel bias 50 times their spread: unsmoothed INT8 keys would lose the spread to the bias
        q, keys, values, positions = inputs(bias=0.0, seed=1)
        plain = (lp.prompt_attention(q, keys, values, positions, pv="16")[0] - exact(q, keys, values, positions))
        q, keys, values, positions = inputs(bias=50.0, seed=1)
        biased = (lp.prompt_attention(q, keys, values, positions, pv="16")[0] - exact(q, keys, values, positions))
        self.assertLess(biased.abs().mean().item(), 2 * plain.abs().mean().item() + 1e-4)

    def test_a_rows_bits_follow_its_own_position_only(self):
        q, keys, values, positions = inputs(seed=2)
        for qk, pv in FORMS:
            whole, whole_lse = lp.prompt_attention(q, keys, values, positions, qk=qk, pv=pv)
            for rows in (slice(0, 1), slice(37, 101), slice(150, 200)):
                with self.subTest(qk=qk, pv=pv, rows=rows):
                    part, part_lse = lp.prompt_attention(q[rows], keys, values, positions[rows], qk=qk, pv=pv)
                    self.assertTrue(torch.equal(whole[rows], part) and torch.equal(whole_lse[rows], part_lse))
            # keys past a row's position (a longer prompt) change none of its bits
            longer = torch.cat([keys, torch.randn(90, *keys.shape[1:]).bfloat16()])
            more = torch.cat([values, torch.randn(90, *values.shape[1:]).bfloat16()])
            self.assertTrue(torch.equal(whole, lp.prompt_attention(q, longer, more, positions, qk=qk, pv=pv)[0]))

    def test_the_group_holding_a_rows_position_is_read_in_16_bits(self):
        # Every row within the first group: nothing is quantized, so the forms agree with each other and with the
        # attention of the 16-bit inputs to the 16-bit probabilities' rounding
        q, keys, values, _ = inputs(n=40, T=40, seed=3)
        positions = torch.arange(40)
        outs = [lp.prompt_attention(q, keys, values, positions, qk=qk, pv=pv, group=64)[0] for qk, pv in FORMS]
        self.assertTrue(torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2]))
        self.assertLess((outs[0] - exact(q, keys, values, positions)).abs().max().item(), 1e-2)

    def test_the_quantizers_rules(self):
        codes, scale = lp.int8_rows(torch.tensor([[127.0, -63.5, 0.5, -0.5, 0.0]], dtype=torch.float64))
        self.assertEqual(codes.tolist(), [[127.0, -64.0, 1.0, -1.0, 0.0]])   # half away from zero
        self.assertEqual(scale.tolist(), [1.0])
        x = torch.randn(3, 64, dtype=torch.float64) * torch.tensor([1e-3, 1.0, 300.0], dtype=torch.float64)[:, None]
        x[1, 32:] = 0.0
        s = lp.mx_scales(x)
        self.assertTrue(torch.equal(torch.log2(s), torch.log2(s).round()))                  # powers of two
        blocks = x.unflatten(-1, (-1, 32)).abs().amax(-1)
        self.assertTrue(bool((blocks / s <= 6.0).all()) and bool(((blocks / s > 3.0) | (blocks == 0)).all()))
        self.assertEqual(s[1, 1].item(), 2.0 ** -126)                                        # a zero block
        decoded = lp.fp4_rows(x)
        # within half E2M1's widest step (4 to 6) of the scale
        self.assertTrue(bool(((decoded - x).abs() <= s.repeat_interleave(32, -1) * 1.0).all()))
        e2m1 = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
        self.assertTrue(set((decoded / s.repeat_interleave(32, -1)).abs().unique().tolist()) <= e2m1)

    def test_the_torch_fallback_in_fp32_is_the_host_form(self):
        q, keys, values, positions = inputs(seed=4)
        sinks = torch.randn(q.shape[1])
        for qk, pv in FORMS:
            with self.subTest(qk=qk, pv=pv):
                host, host_lse = lp.prompt_attention(q, keys, values, positions, qk=qk, pv=pv, sinks=sinks)
                fast, fast_lse = lp.prompt_attention(q, keys, values, positions, qk=qk, pv=pv, sinks=sinks,
                                                     work=torch.float32)
                self.assertEqual(fast.dtype, torch.float32)
                self.assertLess((fast.double() - host).abs().max().item(), 2e-2)
                # FP32 against FP64 may round a code the other way at a tie
                self.assertLess((fast_lse.double() - host_lse).abs().max().item(), 5e-3)

    def test_what_it_refuses(self):
        q, keys, values, positions = inputs(n=64, T=8)
        with self.assertRaisesRegex(ValueError, "qk is int8, fp4, fp8 or fp8x1"):
            lp.prompt_attention(q, keys, values, positions, qk="int4")
        with self.assertRaisesRegex(ValueError, "group is one of"):
            lp.prompt_attention(q, keys, values, positions, group=16)
        self.assertEqual(lp.arithmetic("int8-fp8"), "int8-qk-fp8-pv")
        self.assertEqual(lp.PRECISIONS[0], "16-bit")


if __name__ == "__main__":
    unittest.main()
