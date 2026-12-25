"""mma-rows' sweep benches (crit_kernels.sweep): the model's matrices in their format (NVFP4, FP8 with row scales,
MXFP8, BF16; AWQ's and GPTQ's INT4 as decode-gemv's repack_awq / repack_gptq leave it) with random codes and scales of
the stored layout, BF16 activations whose row i is seeded by i alone, the matrix's splits (order_splits, as a plugin
takes them), and an FP64 reference of the stored values."""
import math

import torch

from crit_kernels.gates import shared_memory_optin
from crit_kernels.weight_formats import INT4_GROUP, WEIGHTS, int4_matrix, int4_shapes, int4_values, int4_yardstick

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
INPUT_SCALE = 500.0   # NVFP4 activations' input scale: randn blocks' scales well inside E4M3's range
COUNTERS = 1 << 14    # the counters quantized-projections shares


def _activations(rows, k, device):
    return torch.stack([torch.randn(k, generator=torch.Generator().manual_seed(1000 + i)) for i in range(rows)]).to(
        device, torch.bfloat16)


def _blocked(scales):
    """[rows][blocks] scale bytes in cuBLASLt's 128 x 4 tiled layout (rows padded to 128, blocks to 4)."""
    rows, cols = scales.shape
    rt, ct = math.ceil(rows / 128), math.ceil(cols / 4)
    padded = torch.zeros(rt * 128, ct * 4, dtype=scales.dtype, device=scales.device)
    padded[:rows, :cols] = scales
    tiles = padded.view(rt, 128, ct, 4).permute(0, 2, 1, 3)
    return tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def _row_major(blocked, rows, cols):
    rt, ct = math.ceil(rows / 128), math.ceil(cols / 4)
    tiles = blocked.view(-1, 32, 4, 4).transpose(1, 2).reshape(rt, ct, 128, 4).permute(0, 2, 1, 3)
    return tiles.reshape(rt * 128, ct * 4)[:rows, :cols]


def _nvfp4_values(codes, scales, lo, hi):
    """Rows lo..hi of an NVFP4 matrix (codes [N][K / 2], row-major E4M3 scales) in FP64, without the row scale."""
    table = torch.tensor(E2M1, dtype=torch.float64, device=codes.device)
    c = codes[lo:hi].long()
    w = torch.stack((table[c & 15], table[c >> 4]), dim=-1).reshape(c.shape[0], -1)
    return (w.view(c.shape[0], -1, 16) * scales[lo:hi].double()[..., None]).reshape(c.shape[0], -1)


def _chunked(x, rows_of, n, chunk=8192):
    """(x @ W.T, |x| @ |W|.T) in FP64, the matrix's rows in chunks (rows_of(lo, hi): W[lo:hi] in FP64)."""
    xd = x.double()
    value = torch.empty(x.shape[0], n, dtype=torch.float64, device=x.device)
    magnitude = torch.empty_like(value)
    for lo in range(0, n, chunk):
        w = rows_of(lo, min(n, lo + chunk))
        value[:, lo:lo + w.shape[0]] = xd @ w.t()
        magnitude[:, lo:lo + w.shape[0]] = xd.abs() @ w.abs().t()
    return value, magnitude


class DecodeTile:
    structure = "decode-tile"
    acts = "bf16"
    blocked = False
    # TILE is a value of the launch (row_tile.cuh's launch_tile), no template argument: the configurations that differ in
    # it alone compile to the same code.
    runtime = ("TILE",)

    def valid(self, knobs):
        """The compiled knobs all their rules (0) or all values: what a rule picks is one of its knob's values, so a mix
        would time a configuration again. Calls on the prompt tile (COLS 8) are its own structure's to tune: the row
        tile's knobs move nothing there, and one configuration of them has it."""
        if knobs["COLS"] > 2:
            return (knobs["TILE"], knobs["HOIST"], knobs["READS"]) == (0, 1, 1)
        return len({value == 0 for name, value in knobs.items() if name not in self.runtime}) == 1

    def __init__(self):
        self._matrices, self._references = {}, {}

    def shapes(self, model):
        return [dict(m, weights=WEIGHTS[m["format"]]) for m in model.matrices() if m["format"] in WEIGHTS
                and m["K"] % 32 == 0] + (int4_shapes(model) if self.acts == "bf16" else [])

    def _format(self, shape):
        if "weights" not in shape:   # a shapes file may give the checkpoint's format instead of its code
            return shape["format"]
        return {code: name for name, code in WEIGHTS.items()}[int(shape["weights"])]

    def _matrix(self, shape, device):
        n, k, fmt = int(shape["N"]), int(shape["K"]), self._format(shape)
        if (fmt, n, k) not in self._matrices:   # one matrix a shape, kept for every configuration the sweep times
            g = torch.Generator(device=device).manual_seed(n * 31 + k + WEIGHTS[fmt])
            if fmt == "int4_zp":
                group = int(shape.get("group") or INT4_GROUP)
                codes, scales, zeros = int4_matrix(n, k, group, g)
                stored = (codes, scales, None, zeros, group)

                def rows_of(lo, hi):
                    return int4_values(codes, scales, zeros, group, lo, hi)
            elif fmt == "nvfp4":
                codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8, device=device)
                scales = (torch.rand(n, k // 16, generator=g, device=device) * 0.4 + 0.1).to(torch.float8_e4m3fn)
                inverse = (torch.rand(n, generator=g, device=device) + 0.5) / 64
                stored = (codes, (_blocked(scales) if self.blocked else scales).view(torch.uint8), inverse)
                rows_of = lambda lo, hi: _nvfp4_values(codes, scales, lo, hi) * inverse[lo:hi].double()[:, None]
            elif fmt in ("fp8", "mxfp8"):
                codes = torch.randint(0, 0x7E, (n, k), generator=g, dtype=torch.uint8, device=device)
                codes |= torch.randint(0, 2, (n, k), generator=g, dtype=torch.uint8, device=device) << 7
                if fmt == "fp8":
                    scale = torch.rand(n, generator=g, device=device) / 64 + 1e-3
                    stored = (codes, None, scale)
                    scales = lambda lo, hi: scale[lo:hi].double()[:, None]
                else:   # an E8M0 exponent a 32 inputs: scales of 2^-9 to 2^0
                    exponents = torch.randint(118, 128, (n, k // 32), generator=g, dtype=torch.uint8, device=device)
                    stored = (codes, exponents, None)
                    scales = lambda lo, hi: torch.exp2(exponents[lo:hi].double() - 127).repeat_interleave(32, 1)
                rows_of = lambda lo, hi: codes[lo:hi].view(torch.float8_e4m3fn).double() * scales(lo, hi)
            else:
                w = (torch.randn(n, k, generator=g, device=device) / 16).to(torch.bfloat16)
                stored = (w, None, None)
                rows_of = lambda lo, hi: w[lo:hi].double()
            self._matrices[(fmt, n, k)] = (stored, rows_of)
        return self._matrices[(fmt, n, k)]

    def inputs(self, shape, rows, device):
        n, k, fmt = int(shape["N"]), int(shape["K"]), self._format(shape)
        stored, rows_of = self._matrix(shape, device)
        extra = stored[3:] if len(stored) > 3 else (None, 0)
        return {"x": _activations(rows, k, device), "stored": stored[:3], "rows_of": rows_of, "weights": fmt,
                "zeros": extra[0], "group": extra[1],
                "out": torch.empty(rows, n, device=device, dtype=torch.bfloat16), "key": (fmt, n, k, rows)}

    def run(self, module, s):
        w, scales, row_scale = s["stored"]
        if "splits" not in s:   # once a state (the first, untimed call): the timed calls launch the kernels alone
            rows, k = s["x"].shape
            s["splits"] = module.order_splits(w.shape[0], k, s["weights"], self.acts)
            s["scratch"] = torch.empty(max(16, module.scratch_bytes(rows, k, self.acts)), dtype=torch.uint8,
                                       device=s["x"].device)
            s["partial"] = torch.empty(module.partial_elements(rows, w.shape[0], s["splits"]), device=s["x"].device)
            s["counters"] = torch.zeros(COUNTERS, dtype=torch.int32, device=s["x"].device)
        return module.mm_rows(s["x"], w, s["out"], s["weights"], scales, row_scale, self.acts, INPUT_SCALE,
                              self.blocked, splits=s["splits"], scratch=s["scratch"], partial=s["partial"],
                              counters=s["counters"], zeros=s["zeros"], group=s["group"])

    def yardstick(self, s):
        """The best library at the matrix's W*A16 arithmetic. NVFP4: flashinfer's BF16 x NVFP4 GEMM (mm_bf16_fp4,
        backend cute-dsl-native on sm_120) on the stored codes, the block scales put in its 128 x 4 layout once, the
        per-row inverse scale left out (it takes one alpha a matrix); None where flashinfer is not installed. BF16:
        cuBLAS (torch.matmul) on the same matrix. FP8: no library takes FP8 weights against BF16 activations
        (cuBLASLt's FP8 GEMMs quantize the activations too), so cuBLAS on the values times their row scales widened
        to BF16 once, what an engine without the tile runs: it reads twice the weight bytes."""
        fmt, n, k = s["weights"], s["out"].shape[1], s["x"].shape[1]
        if fmt == "int4_zp":
            return int4_yardstick(self._matrices, s["x"], s["stored"][0], s["stored"][1], s["zeros"], s["group"])
        if fmt == "nvfp4":
            try:
                import flashinfer
            except ImportError:
                return None
            codes, scales, _ = s["stored"]
            if ("blocked", n, k) not in self._matrices:
                self._matrices[("blocked", n, k)] = _blocked(scales.view(torch.float8_e4m3fn))
            sb, x = self._matrices[("blocked", n, k)], s["x"]
            return lambda: flashinfer.mm_bf16_fp4(x, codes, sb, None, backend="cute-dsl-native")
        if ("wide", fmt, n, k) not in self._matrices:
            wide = torch.empty(n, k, dtype=torch.bfloat16, device=s["x"].device)
            for lo in range(0, n, 8192):
                wide[lo:lo + 8192] = s["rows_of"](lo, min(n, lo + 8192)).to(torch.bfloat16)
            self._matrices[("wide", fmt, n, k)] = wide
        wide, x = self._matrices[("wide", fmt, n, k)], s["x"]
        return lambda: torch.matmul(x, wide.t())

    def reference(self, s):
        if s["key"] not in self._references:
            self._references[s["key"]] = _chunked(self._reference_input(s), s["rows_of"], s["out"].shape[1])
        return self._references[s["key"]]

    def _reference_input(self, s):
        return s["x"]

    def check(self, got, want, s):
        value, magnitude = want
        error = (got.double() - value).abs()
        # FP32 sums of exact products on the MMA (a relative 2e-5 of the magnitudes at most), one BF16 rounding
        bound = magnitude * 2e-5 + value.abs() * 2.0 ** -8 + 1e-6
        bad = int((error > bound).sum())
        return None if bad == 0 else f"{bad} outputs beyond FP32 accumulation and one BF16 rounding"

    def first_row(self, out):
        return out[0]

    def bytes(self, shape, rows):
        n, k, fmt = int(shape["N"]), int(shape["K"]), self._format(shape)
        group = int(shape.get("group") or INT4_GROUP)
        weights = {"nvfp4": n * k // 2 + n * k // 16 + n * 4, "fp8": n * k + n * 4, "mxfp8": n * k + n * k // 32,
                   "bf16": n * k * 2, "int4_zp": n * k // 2 + 3 * n * (k // group)}[fmt]
        return weights + rows * k * 2 + rows * n * 2

    arithmetic = "bf16"   # the tiles' MMA: weights decoded to BF16 (W*A16)

    def flops(self, shape, rows):   # crit_kernels.floors
        return 2 * rows * int(shape["N"]) * int(shape["K"]), self.arithmetic


class Fp8Tile(DecodeTile):
    """FP8 matrices times rows the call quantizes (acts fp8_mma: each row in E4M3 by its own scale), the pre-pass or
    the tile's own quantizing in the timed call; the reference multiplies the quantized rows (the quantize_fp8_rows
    op's codes and scales) in FP64. Devices without the MMA (fp8_mma() false) drop every configuration."""
    structure = "fp8-tile"
    arithmetic = "fp8"
    acts = "fp8_mma"

    def shapes(self, model):
        return [{"name": m["name"], "N": m["N"], "K": m["K"], "weights": WEIGHTS["fp8"]} for m in model.matrices()
                if m["format"] == "fp8" and m["K"] % 32 == 0]

    def _format(self, shape):
        return "fp8"

    def _quantized(self, module, x):
        codes, scale = torch.empty_like(x, dtype=torch.uint8), torch.empty(x.shape[0], device=x.device)
        module.quantize_fp8_rows(x, codes, scale)
        return codes.view(torch.float8_e4m3fn), scale

    def _reference_input(self, s):
        codes, scale = self._quantized(s["module"], s["x"])
        return codes.double() * scale.double()[:, None]

    def run(self, module, s):
        s["module"] = module
        return super().run(module, s)

    def yardstick(self, s):
        """cuBLASLt's FP8 GEMM (torch._scaled_mm on float8_e4m3fn, one scale an operand): the same W8A8 arithmetic on
        the same weight bytes. The activations are quantized once outside the timed call (random codes: the arithmetic
        does not depend on them), so the library's time leaves out the quantizing the tile's includes."""
        rows, k = s["x"].shape
        if ("acts", rows, k) not in self._matrices:
            g = torch.Generator(device=s["x"].device).manual_seed(rows * 7 + k)
            self._matrices[("acts", rows, k)] = torch.randint(
                0, 0x7E, (rows, k), generator=g, dtype=torch.uint8, device=s["x"].device).view(torch.float8_e4m3fn)
        a, b = self._matrices[("acts", rows, k)], s["stored"][0].view(torch.float8_e4m3fn)
        one = torch.ones(1, device=a.device)
        return lambda: torch._scaled_mm(a, b.t(), one, one, out_dtype=torch.bfloat16)


class Fp4Tile(DecodeTile):
    """NVFP4 matrices (K a multiple of 128) with blocked scales on the FP4 MMA, the activations quantized in the timed
    call by a pre-pass or the tile itself; the reference multiplies the quantized activations (the quantize_nvfp4 op's
    codes and scales) in FP64. Devices without the MMA (fp4_mma() false) drop every configuration."""
    structure = "fp4-tile"
    arithmetic = "nvfp4"   # W4A4 on the FP4 tensor cores
    acts = "nvfp4_mma"
    blocked = True

    def shapes(self, model):
        return [{"name": m["name"], "N": m["N"], "K": m["K"], "weights": 0} for m in model.matrices()
                if m["format"] == "nvfp4" and m["K"] % 128 == 0]

    def _format(self, shape):
        return "nvfp4"

    def _reference_input(self, s):
        x, module = s["x"], s["module"]
        rows, k = x.shape
        codes = torch.empty(rows, k // 2, dtype=torch.uint8, device=x.device)
        scales = torch.zeros(math.ceil(rows / 128) * 128 * math.ceil(k / 64) * 4, dtype=torch.uint8, device=x.device)
        module.quantize_nvfp4(x, INPUT_SCALE, codes, scales)
        values = _nvfp4_values(codes, _row_major(scales, rows, k // 16).view(torch.float8_e4m3fn), 0, rows)
        # out = (sum * row_scale) * fp32(1 / input_scale): the reference takes the activations' values over the scale
        return values * float(torch.tensor(1.0 / INPUT_SCALE, dtype=torch.float32))

    def run(self, module, s):
        s["module"] = module
        return super().run(module, s)

    def yardstick(self, s):
        """cuBLASLt's block-scaled NVFP4 GEMM (torch._scaled_mm on float4_e2m1fn_x2 with UE4M3 scales in its blocked
        layout), the same W4A4 arithmetic on the same weight bytes. The activations are quantized once outside the
        timed call (random codes and scales of the layout: the arithmetic does not depend on them), so the library's
        time leaves out the quantizing the tile's includes; the per-row inverse scale is left out too."""
        w, scales, _ = s["stored"]
        rows, k = s["x"].shape
        key = ("acts", rows, k)
        if key not in self._matrices:
            g = torch.Generator(device=s["x"].device).manual_seed(rows * 7 + k)
            codes = torch.randint(0, 256, (rows, k // 2), generator=g, dtype=torch.uint8, device=s["x"].device)
            block = (torch.rand(rows, k // 16, generator=g, device=s["x"].device) * 0.4 + 0.1).to(torch.float8_e4m3fn)
            self._matrices[key] = (codes.view(torch.float4_e2m1fn_x2), _blocked(block))
        a, sa = self._matrices[key]
        b, sb = w.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)
        return lambda: torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.bfloat16)


class PromptTile(DecodeTile):
    """mm_prompt on the decode tile's matrices with the matrix's splits, 64 to 2,048 rows, given the partial sums and
    counters quantized-projections shares (64 MB, 16,384), so PK's splits in several CTAs run as an engine runs them;
    the check takes the first, a middle and the last row against FP64 (a vocabulary head's FP64 outputs for 2,048 rows
    would not fit the device; the tests check every row against the decode tile bit for bit)."""
    structure = "prompt-tile"
    PARTIAL = 16 << 20
    # PK is the launch's `knob` argument (prompt_tile.cuh launch_tile -> prompt_parts.h), no template argument: the
    # configurations that differ in it alone compile to the same code.
    runtime = ("PK",)

    def valid(self, knobs):
        """PR 2 always loads the weights at the step (launch_config instantiates launch_tile with PF 0 for it), so PR 2
        with PF 1 is the same kernel as PR 2 with PF 0: only the PF 0 one is swept."""
        return not (knobs["PR"] == 2 and knobs["PF"] == 1)

    def _reference_input(self, s):
        return s["x"][self._sampled(s)]

    def _sampled(self, s):
        rows = s["x"].shape[0]
        return sorted({0, rows // 2, rows - 1})

    def check(self, got, want, s):
        return super().check(got[self._sampled(s)], want, s)

    def run(self, module, s):
        w, scales, row_scale = s["stored"]
        if "splits" not in s:
            s["splits"] = module.order_splits(w.shape[0], s["x"].shape[1], s["weights"])
            s["partial"] = torch.empty(self.PARTIAL, dtype=torch.float32, device=s["x"].device)
            s["counters"] = torch.zeros(COUNTERS, dtype=torch.int32, device=s["x"].device)
        return module.mm_prompt(s["x"], w, s["out"], s["weights"], scales, row_scale, "bf16", INPUT_SCALE, False,
                                s["splits"], None, s["zeros"], s["group"], partial=s["partial"],
                                counters=s["counters"])


class Fp4PromptTile(Fp4Tile):
    """mm_prompt on the FP4 MMA (acts nvfp4_mma) with the matrix's splits, 64 to 8,192 rows: the
    activations quantized by its pre-pass, the check on the first, a middle and the last row against FP64 over the
    quantized activations (the tests check every row against the FP4 decode tile bit for bit). The yardstick is
    Fp4Tile's: cuBLASLt's NVFP4 GEMM on the same weight bytes."""
    structure = "fp4-prompt-tile"
    # PK is prompt_fp4_config's `knob` argument (fp4_prompt.cu -> prompt_fp4_grid -> prompt_parts.h), no template
    # argument: the configurations that differ in it alone compile to the same code.
    runtime = ("PK",)

    def valid(self, knobs):
        """A warp's accumulators, half its running totals and its fragments within its registers (168 a thread with 8
        consumer warps beside the producer), and two stages of the tile, the totals' other half and a tile of outputs
        within a CTA's shared memory."""
        pw, pr, pt = knobs["PW"], knobs["PR"], knobs["PT"]
        rows, outputs = 16 * pw * pr, 4 * pr * (pt // 8)
        tiles = 1 if 128 % rows == 0 else rows // 128 if rows % 128 == 0 else (rows + 126) // 128 + 1
        stage = 64 * (rows + pt) + 1024 * (tiles + 1)
        totals = outputs // 2 * 128 * pw   # half of a thread's running totals in shared memory
        fits = 2 * stage + totals <= shared_memory_optin() - 1280 and pt * (rows + 8) * 2 <= 2 * stage
        return outputs + outputs // 2 + 20 * pr + 40 <= 160 and fits

    def _sampled(self, s):
        rows = s["x"].shape[0]
        return sorted({0, rows // 2, rows - 1})

    def _reference_input(self, s):
        return super()._reference_input(s)[self._sampled(s)]

    def check(self, got, want, s):
        return super().check(got[self._sampled(s)], want, s)

    def run(self, module, s):
        s["module"] = module
        w, scales, row_scale = s["stored"]
        if "splits" not in s:
            rows, k = s["x"].shape
            s["splits"] = module.order_splits(w.shape[0], k, "nvfp4", "nvfp4_mma")
            s["scratch"] = torch.empty(module.scratch_bytes(rows, k, "nvfp4_mma"), dtype=torch.uint8,
                                       device=s["x"].device)
        return module.mm_prompt(s["x"], w, s["out"], "nvfp4", scales, row_scale, "nvfp4_mma", INPUT_SCALE, True,
                                s["splits"], s["scratch"])
