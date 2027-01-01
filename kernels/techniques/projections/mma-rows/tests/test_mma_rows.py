"""mma-rows' mm_rows, the row tile and for long calls the prompt tile: every weight format on every activation and
instruction against an FP64 reference of the stored values; a row's bits the same alone and among up to 63 others, and in
every configuration of the tuning's knobs; which calls the prompt tile runs;
a sum its splits' chains added in order; the activations' quantizers against torch's, and rows quantized by the
pre-pass, by the tile itself (READS 2) or by the caller to the same bits; calls captured in a CUDA graph.

The kernel is built for this GPU by crit_kernels.build (default knobs; the cache is CRIT_KERNEL_CACHE)."""
import contextlib
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from crit_kernels import build as kbuild

mr = kbuild.load("mma-rows")
dev = torch.device("cuda")
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                    dtype=torch.float64)
INPUT_SCALE = 300.0
# (weights, activations, blocked scales): on the BF16 MMA, and the quantized rows as codes where the device has the MMAs
FORMATS = [("nvfp4", "bf16", False), ("nvfp4", "bf16", True), ("nvfp4", "nvfp4", True), ("fp8", "bf16", False),
           ("fp8", "fp8_rows", False), ("mxfp8", "bf16", False), ("bf16", "bf16", False)]
CODES = [kind for kind, there in ((("fp8", "fp8_mma", False), mr.fp8_mma(dev)),
                                  (("nvfp4", "nvfp4_mma", True), mr.fp4_mma(dev)),
                                  (("nvfp4", "nvfp4_pair", True), mr.pair_mma("nvfp4", dev)),
                                  (("fp8", "fp8_pair", False), mr.pair_mma("fp8", dev))) if there]
KINDS = FORMATS + CODES
QUANTIZING = [kind for kind in KINDS if kind[1] != "bf16"]
# Every way a tuning runs a call (TILE, HOIST, READS, COLS), one build; index 0 is the defaults, whose values are rules.
# LINES: activations read a cache line a quad, which 16-bit rows have; the last, LONG: the prompt tile for every call of
# more than 16 rows, which W8A8 rows on the FP8 MMA do not have.
STRUCTURES = {"fp8_mma": "fp8-tile", **dict.fromkeys(mr.CODE_STEPS, "fp4-tile")}
KNOBS = [{"TILE": 16, "HOIST": 1, "READS": 1, "COLS": 1}, {"TILE": 128, "HOIST": 2, "READS": 1, "COLS": 2},
         {"TILE": 64, "HOIST": 2, "READS": 2, "COLS": 1}, {"TILE": 32, "HOIST": 1, "READS": 2, "COLS": 2}, {"HOIST": 4}]
LINES = [{"TILE": 32, "HOIST": 2, "READS": 3, "COLS": 1}, {"TILE": 16, "HOIST": 1, "READS": 3, "COLS": 2}]
LONG = {"HOIST": 1, "READS": 1, "COLS": 8}
CONFIGS = {"decode-tile": [*KNOBS, *LINES, LONG], "fp8-tile": KNOBS, "fp4-tile": [*KNOBS, LONG]}
tiles = kbuild.load("mma-rows", configs=CONFIGS)
COUNTERS = 1 << 14   # quantized-projections' shared counters


def configurations(acts):
    """The configurations of that build for calls with these activations, as configured() counts them."""
    return range(1 + len(CONFIGS[STRUCTURES.get(acts, "decode-tile")]))


@contextlib.contextmanager
def configured(acts, index):
    """The build of every configuration, its `index`th for calls with these activations."""
    structure = STRUCTURES.get(acts, "decode-tile")
    kbuild.select(tiles, structure, index)
    try:
        yield tiles
    finally:
        kbuild.select(tiles, structure, -1)


@contextlib.contextmanager
def switches(**values):
    """The environment's capture-time switches (crit_kcore/load.cuh), CRIT_PDL and CRIT_OWN here."""
    kept = {name: os.environ.get(name) for name in values}
    os.environ.update({name: str(value) for name, value in values.items()})
    try:
        yield
    finally:
        for name, value in kept.items():
            os.environ.pop(name) if value is None else os.environ.__setitem__(name, value)


def to_blocked(scales):
    rows, columns = scales.shape
    rt, ct = math.ceil(rows / 128), math.ceil(columns / 4)
    padded = torch.zeros(rt * 128, ct * 4, dtype=scales.dtype, device=scales.device)
    padded[:rows, :columns] = scales
    blocks = padded.view(rt, 128, ct, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def matrix(weights, n, k, blocked=False, seed=5):
    """(w, scales, row_scale) as a checkpoint stores them, and the values in FP64 [N][K] (what the sums multiply,
    the row scale included)."""
    g = torch.Generator().manual_seed(seed)
    if weights == "bf16":
        w = (torch.randn(n, k, generator=g) * 0.05).to(torch.bfloat16)
        return (w.to(dev), None, None), w.double()
    if weights == "nvfp4":
        codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
        scales = (torch.rand(n, k // 16, generator=g) * 4 + 0.01).to(torch.float8_e4m3fn)
        inverse = (torch.rand(n, generator=g) + 0.5) / 64
        c = codes.long()
        v = torch.stack((E2M1[c & 15], E2M1[c >> 4]), dim=-1).reshape(n, -1).view(n, -1, 16)
        v = (v * scales.double()[..., None]).reshape(n, k) * inverse.double()[:, None]
        stored = to_blocked(scales) if blocked else scales
        return (codes.to(dev), stored.view(torch.uint8).to(dev), inverse.to(dev)), v
    codes = torch.randint(0, 0x7E, (n, k), generator=g, dtype=torch.uint8)
    codes |= torch.randint(0, 2, (n, k), generator=g, dtype=torch.uint8) << 7
    values = codes.view(torch.float8_e4m3fn).double()
    if weights == "fp8":
        scale = torch.rand(n, generator=g) / 50 + 1e-3
        return (codes.to(dev), None, scale.to(dev)), values * scale.double()[:, None]
    exponents = torch.randint(118, 128, (n, k // 32), generator=g, dtype=torch.uint8)
    power = torch.exp2(exponents.double() - 127).repeat_interleave(32, dim=1)
    return (codes.to(dev), exponents.to(dev), None), values * power


def activations(m, k, seed=8):
    return torch.randn(m, k, generator=torch.Generator().manual_seed(seed)).to(dev, torch.bfloat16)


def scratch(m, k, acts):
    return torch.empty(max(16, mr.scratch_bytes(m, k, acts)), dtype=torch.uint8, device=dev)


def sums(rows, n, splits, acts="bf16"):
    """The partial sums and counters a call of `rows` rows for a matrix of n rows takes (none up to 16 rows, or for one
    split)."""
    elements = mr.partial_elements(rows, n, splits, acts)
    return {"partial": torch.empty(elements, device=dev),
            "counters": torch.zeros(COUNTERS, dtype=torch.int32, device=dev)} if elements else {}


def call(x, stored, weights, acts="bf16", blocked=False, dtype=torch.float32, splits=1, out=None, space=None, module=mr,
         **more):
    """mm_rows' outputs; more: its act_scale, epilogue, glu, and partial and counters (sums() unless given)."""
    w, scales, row_scale = stored
    out = torch.empty(x.shape[0], w.shape[0], dtype=dtype, device=dev) if out is None else out
    space = scratch(*x.shape, acts) if space is None else space
    return module.mm_rows(x, w, out, weights, scales, row_scale, acts, INPUT_SCALE, blocked, splits=splits,
                          scratch=space, **{**sums(x.shape[0], w.shape[0], splits, acts), **more})


def on_prompt_tile(run):
    """Whether run()'s product went to the prompt tile, by its kernel's name."""
    for _ in range(5):   # the profiler now and then misses a launch
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as found:
            run()
            torch.cuda.synchronize()
        ran = {tile for event in found.events() for tile in ("row_kernel", "prompt") if tile in event.name}
        if ran:
            assert len(ran) == 1, ran
            return ran == {"prompt"}
    pytest.skip("the profiler shows no launches here")


def same(got, want):
    kind = {2: torch.int16, 4: torch.int32}[want.element_size()]
    return got.dtype == want.dtype and torch.equal(got.contiguous().view(kind), want.contiguous().view(kind))


def steps_of(weights, acts, k):
    return math.ceil(k / {"fp8_mma": mr.FP8_STEP, **mr.CODE_STEPS}.get(acts, mr.VALUES[weights]))


# The quantizers as torch writes a prompt's (a division by a Python constant is a product with its FP32 reciprocal).
def fp8_rows(x):
    x = x.float()
    scale = (x.abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
    return (x / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale


BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
TIES = torch.tensor([0.75, 1.75, 3.5])


def nvfp4_quantize(x, input_scale):
    x = x.float()
    t, k = x.shape
    blocks = x.view(t, k // 16, 16)
    scale = (blocks.abs().amax(dim=-1) / 6.0 * input_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
    decoded = scale.float() / input_scale
    scaled = torch.where(decoded[..., None] > 0, blocks / decoded[..., None].clamp(min=1e-30), torch.zeros_like(blocks))
    magnitude = scaled.abs().clamp(max=6.0)
    code = torch.bucketize(magnitude, BOUNDS.to(x.device), right=False)
    code = code + torch.isin(magnitude, TIES.to(x.device)).to(code.dtype)
    code = (code | ((scaled < 0).to(code.dtype) << 3)).to(torch.uint8).view(t, k)
    return code, scale


def nvfp4_values(x, input_scale):
    code, scale = nvfp4_quantize(x, input_scale)
    t, k = code.shape
    values = E2M1.float().to(x.device)[code.long()].view(t, -1, 16) * scale.float()[..., None]
    return values.view(t, k).to(torch.bfloat16)


def pair_rows(x, acts):
    """A pair's two quantized rows, as FP64 values (mma_rows.h): a row under its own scale, and its error again."""
    x = x.float()
    if acts == "fp8_pair":
        first, scale = fp8_rows(x)
        left = (x / scale[:, None] - first.float()) * 16.0
        rows = first.double(), left.to(torch.float8_e4m3fn).double() / 16.0
        return [row * scale.double()[:, None] for row in rows]
    scale = (x.abs().amax(dim=-1) * torch.tensor(1 / 2688, dtype=torch.float32)).clamp(min=1e-30)
    left, unit, rows = x.view(x.shape[0], -1, 16), scale[:, None, None], []   # left: in units of `unit`
    for _ in range(2):
        largest = left.abs().amax(dim=-1, keepdim=True) * (1 / unit)
        block = (largest * torch.tensor(1 / 6, dtype=torch.float32)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
        ratio = torch.where(block > 0, left / (block * unit).clamp(min=1e-38), torch.zeros_like(left))
        magnitude = ratio.abs().clamp(max=6.0)
        code = torch.bucketize(magnitude, BOUNDS.to(x.device)) + torch.isin(magnitude, TIES.to(x.device)).long()
        value = E2M1[:8].float().to(x.device)[code] * ratio.sign()
        rows.append((value * block).double().view(x.shape) * scale.double()[:, None])
        left, unit = (ratio - value) * block, torch.ones_like(unit)
    return rows


def multiplied(x, acts):
    """The values a call multiplies, in FP64."""
    if acts in mr.PAIRS.values():
        return sum(pair_rows(x, acts))
    if acts in mr.QUANTIZED:
        q, scale = fp8_rows(x)
        return q.double() * scale.double()[:, None]
    return nvfp4_values(x, INPUT_SCALE).double() / INPUT_SCALE if acts != "bf16" else x.double()


def quantized_rows(x, acts):
    """The rows as a caller hands them over quantized for these activations, each E4M3 value in BF16 (fp8_rows) or its
    code (fp8_mma), and their scales."""
    q, scale = torch.empty(x.shape, dtype=torch.uint8, device=dev), torch.empty(x.shape[0], device=dev)
    mr.quantize_fp8_rows(x, q, scale)
    return (q.view(torch.float8_e4m3fn).to(torch.bfloat16) if acts == "fp8_rows" else q), scale


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [(96, 256), (1000, 5120), (130, 2048), (40, 640), (72, 96), (300, 1056)])
def test_every_kind_multiplies_the_stored_values(kind, shape):
    weights, acts, blocked = kind
    n, k = shape
    if k % mr.CODE_STEPS.get(acts, 1):
        pytest.skip(f"K a multiple of {mr.CODE_STEPS[acts]}")
    stored, values = matrix(weights, n, k, blocked)
    steps = steps_of(weights, acts, k)
    for rows in (1, 7, 16, 64):
        x = activations(rows, k)
        q = multiplied(x, acts)
        exact, magnitude = q @ values.t().to(dev), q.abs() @ values.abs().t().to(dev)
        for splits in sorted({1, min(3, steps), min(16, steps), min(32, steps)}):
            found = call(x, stored, *kind, splits=splits).double()
            assert bool(((found - exact).abs() <= magnitude * 2e-5).all()), (rows, splits)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [(1000, 2048), (130, 1152)])
@pytest.mark.parametrize("splits", [1, 3])
def test_a_row_keeps_its_bits_alone_among_others_and_in_every_configuration(kind, shape, splits):
    n, k = shape
    stored, _ = matrix(kind[0], n, k, kind[2])
    x = activations(64, k)
    alone = torch.cat([call(x[r:r + 1].clone(), stored, *kind, splits=splits) for r in range(64)])
    for rows in list(range(2, 18)) + [23, 31, 32, 33, 47, 64]:
        for first in (0, 1, 64 - rows):
            part = call(x[first:first + rows].clone(), stored, *kind, splits=splits)
            assert same(part, alone[first:first + rows]), (rows, first)
    for index in configurations(kind[1]):
        with configured(kind[1], index) as module:
            for rows in (1, 2, 5, 8, 9, 16, 17, 40, 64):
                got = call(x[:rows], stored, *kind, splits=splits, module=module)
                assert same(got, alone[:rows]), (index, rows)
                got = call(x[:rows], stored, *kind, splits=splits, module=module, partial=None, counters=None)
                assert same(got, alone[:rows]), (index, rows, "no buffers")


@pytest.mark.parametrize("kind", KINDS)
def test_a_long_call_takes_the_prompt_tile_where_the_gpu_has_no_warp_for_every_chain(kind):
    # 4 splits in 3 columns of rows: 24 chains a multiprocessor for the wide matrix, 16 warps there for them.
    weights, acts, blocked = kind
    k, splits = 1024, 4
    wide = 32 * torch.cuda.get_device_properties(dev).multi_processor_count
    x = activations(24, k)
    for n in (wide, 64):
        stored, _ = matrix(weights, n, k, blocked)
        alone = torch.cat([call(x[r:r + 1].clone(), stored, *kind, splits=splits) for r in range(24)])
        for rows, more, there in ((24, {}, n == wide and acts != "fp8_mma"), (16, {}, False),
                                  (24, {"partial": None, "counters": None}, False)):   # its splits would run one by one
            found = []
            ran = on_prompt_tile(lambda: found.append(call(x[:rows], stored, *kind, splits=splits, **more)))
            assert ran == there, (n, rows, more)
            assert same(found[-1], alone[:rows]), (n, rows, more)
        assert acts == "fp8_mma" or not mr.owns_rows(24, wide, k, weights, acts, splits)
        gates, out = torch.empty(24, n - 8, device=dev), torch.empty(24, 8, dtype=torch.bfloat16, device=dev)
        assert not on_prompt_tile(lambda: call(x, stored, *kind, splits=splits, out=out,   # which finishes no product
                                               epilogue=("silu_gates", 8, 1.0, 1.0, gates)))


@pytest.mark.parametrize("kind", KINDS)
def test_a_sum_is_its_splits_chains_added_in_order(kind):
    # With scales of one an output is the sum itself, and a split's chain the sum of the call on its steps of K alone.
    weights, acts, blocked = kind
    for n, k, splits in ((272, 8192, 16), (64, 1024, 3), (1000, 2048, 2)):
        (w, scales, row_scale), _ = matrix(weights, n, k, False)
        x, more = activations(9, k), {}
        if acts in mr.QUANTIZED:
            x, more = quantized_rows(x, acts)[0], {"act_scale": torch.ones(9, device=dev)}
        elif acts in mr.PAIRS.values():
            # One row scale for a row and its parts, a power of two, and rows whose first quantized row is all of them:
            # the second is zero, and the output the first one's sum.
            top = 7.0 if acts == "fp8_pair" else 5.25
            x = x.clamp(-top, top)
            x[:, ::mr.CODE_STEPS[acts]] = top
            x = pair_rows(x, acts)[0].to(torch.bfloat16)
            assert not pair_rows(x, acts)[1].any()
        steps = steps_of(weights, acts, k)
        step, splits = k // steps, min(splits, steps)

        def columns(rows, lo, hi):
            """What covers the inputs lo .. hi of [n][anything a multiple of K takes]."""
            rows = rows.view(n, -1)
            return rows[:, lo * rows.shape[1] // k:hi * rows.shape[1] // k].contiguous()

        def run(lo, hi, splits):
            part = None if scales is None else columns(scales, lo, hi)
            return mr.mm_rows(x[:, lo:hi].contiguous(), columns(w, lo, hi), torch.empty(9, n, device=dev), weights,
                              to_blocked(part) if blocked else part, None if row_scale is None else torch.ones_like(row_scale),
                              acts, 1.0, blocked, splits=splits, scratch=scratch(9, hi - lo, acts), **more)

        bounds = [s * steps // splits * step for s in range(splits + 1)]
        want = run(0, bounds[1], 1)
        for lo, hi in zip(bounds[1:], bounds[2:]):
            want += run(lo, hi, 1)
        assert same(run(0, k, splits), want), (n, k, splits)
        assert not same(run(0, k, 1), want), (n, k, splits)


def test_an_older_plugin_s_call_gives_the_same_bits():
    # The copies of quantized-projections and gguf-projections in engines built with crit 0.33 and before: a plan, whose
    # splits they lower until the partial sums of 64 rows fit 64 MB, a buffer of partial sums, counters (sized by the
    # matrix, or quantized-projections' shared ones), and the call with all of them, of up to 64 prompt rows too.
    for weights, acts, blocked in (kind for kind in KINDS if kind[1] != "fp8_mma"):
        n, k = 1000, 2048
        stored, _ = matrix(weights, n, k, blocked)
        instruction = acts if acts in mr.CODE_STEPS else "bf16"
        groups, warps, splits = mr.plan(n, k, weights, dev, acts=instruction)
        assert splits == mr.order_splits(n, k, weights, instruction)
        w, scales, row_scale = stored
        for rows in (5, 40):
            x = activations(rows, k)
            want = torch.cat([call(x[r:r + 1].clone(), stored, weights, acts, blocked, splits=splits) for r in range(rows)])
            for partial, counters in ((max(1, mr.partial_elements(16, n, splits)), mr.row_tiles(n, 1, warps)),
                                      (16 << 20, COUNTERS)):
                partial = torch.empty(partial, device=dev)
                counters = torch.zeros(counters, dtype=torch.int32, device=dev)
                by_place = mr.mm_rows(x, w, torch.empty_like(want), weights, scales, row_scale, acts, INPUT_SCALE,
                                      blocked, groups, warps, splits, scratch(rows, k, acts), partial, counters)
                by_name = mr.mm_rows(x, w, torch.empty_like(want), weights, scales, row_scale, acts, INPUT_SCALE,
                                     blocked, groups=groups, warps=warps, splits=splits, scratch=scratch(rows, k, acts),
                                     partial=partial, counters=counters)
                assert same(by_place, want) and same(by_name, want), (weights, acts, rows)
                assert not counters.any()
    for n in range(16, 45000, 16):   # no matrix's splits are lowered
        for weights, acts in (("nvfp4", "nvfp4_mma"), ("bf16", "bf16")):
            assert mr.partial_elements(64, n, mr.order_splits(n, 16384, weights, acts)) * 4 <= 64 << 20


@pytest.mark.parametrize("kind", KINDS)
def test_16_bit_outputs_round_the_fp32_result_once(kind):
    stored, _ = matrix(kind[0], 300, 1024, kind[2])
    x = activations(5, 1024)
    full = call(x, stored, *kind)
    for dtype in (torch.bfloat16, torch.float16):
        assert same(call(x, stored, *kind, dtype=dtype), full.to(dtype))


def test_the_quantizers_give_the_torch_quantizers_bits():
    x = activations(37, 2048, seed=3) * 4
    x[3, :100] = 0   # a block of zeros
    q = torch.empty(37, 2048, dtype=torch.float8_e4m3fn, device=dev)
    scale = torch.empty(37, dtype=torch.float32, device=dev)
    mr.quantize_fp8_rows(x, q, scale)
    want_q, want_scale = fp8_rows(x)
    assert torch.equal(scale, want_scale)
    assert torch.equal(q.view(torch.uint8), want_q.view(torch.uint8))
    for k in (1001, 20000):   # values a load apart from 8, and past what a thread holds
        xk = (activations(5, 20480, seed=6) * 2)[:, :k]
        qk = torch.empty(5, k, dtype=torch.float8_e4m3fn, device=dev)
        sk = torch.empty(5, dtype=torch.float32, device=dev)
        mr.quantize_fp8_rows(xk, qk, sk)
        want_q, want_scale = fp8_rows(xk)
        assert torch.equal(sk, want_scale) and torch.equal(qk.view(torch.uint8), want_q.view(torch.uint8)), k
    codes = torch.empty(37, 1024, dtype=torch.uint8, device=dev)
    blocked = torch.full((128 * 128,), 0x55, dtype=torch.uint8, device=dev)   # the padding is written too
    mr.quantize_nvfp4(x, INPUT_SCALE, codes, blocked)
    want_codes, want_scales = nvfp4_quantize(x, INPUT_SCALE)
    assert torch.equal(codes, want_codes[:, 0::2] | (want_codes[:, 1::2] << 4))
    assert torch.equal(blocked, to_blocked(want_scales.view(torch.uint8)))


def test_nvfp4_rows_are_quantized_each_under_its_own_scale():
    for m, k in ((37, 2048), (3, 12288), (130, 256)):
        x = activations(m, k, seed=3) * torch.logspace(-3, 3, m, device=dev, dtype=torch.bfloat16)[:, None]
        x[1, :100], x[2] = 0, 0   # blocks of zeros, a row of them
        codes = torch.empty(m, k // 2, dtype=torch.uint8, device=dev)
        blocked = torch.full((-(-m // 128) * 128 * -(-k // 64) * 4,), 0x55, dtype=torch.uint8, device=dev)
        row_scale = torch.empty(m, device=dev)
        mr.quantize_nvfp4_rows(x, codes, blocked, row_scale)
        largest = x.float().abs().amax(1)
        assert torch.allclose(row_scale[largest > 0], largest[largest > 0] / 2688, rtol=1e-6)
        scales = []
        for row in range(m):
            want_codes, want_scales = nvfp4_quantize(x[row:row + 1], float(1 / row_scale[row].double()))
            if row != 2:
                assert torch.equal(codes[row:row + 1], want_codes[:, 0::2] | (want_codes[:, 1::2] << 4)), (m, k, row)
            scales.append(want_scales.view(torch.uint8))
        assert not codes[2].any()
        assert torch.equal(blocked, to_blocked(torch.cat(scales)))   # the padding is written too
    x[0, 7], x[5, 3] = float("nan"), float("inf")
    mr.quantize_nvfp4_rows(x, codes, blocked, row_scale)
    assert row_scale.isnan().nonzero().flatten().tolist() == [0, 5]


@pytest.mark.skipif(not (shutil.which("nvcc") or os.environ.get("CUDA_HOME")), reason="needs nvcc")
def test_the_quantizers_quotient_is_the_rounded_divisions_at_every_value(tmp_path):
    nvcc = shutil.which("nvcc") or os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc")
    here = Path(__file__).resolve().parent
    major, minor = torch.cuda.get_device_capability()
    arch, binary = f"{major}{minor}" + ("a" if major >= 9 else ""), tmp_path / "quotient_tests"
    subprocess.run([nvcc, "-O3", "-std=c++20", "--expt-relaxed-constexpr", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                    "-I", str(here.parent / "mma_rows_cuda"), "-I", str(here.parents[3] / "core" / "include"),
                    str(here / "quotient_tests.cu"), "-o", str(binary)], check=True)
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_quantized_activations_multiply_as_the_quantizers_values():
    n, k = 500, 2048
    x = activations(16, k, seed=4) * 3
    stored, _ = matrix("fp8", n, k)
    q, s = fp8_rows(x)
    want = call(q.to(torch.bfloat16), stored, "fp8") * s[:, None]
    assert same(call(x, stored, "fp8", "fp8_rows"), want)
    stored, _ = matrix("nvfp4", n, k, blocked=True)
    want = call(nvfp4_values(x, INPUT_SCALE), stored, "nvfp4", blocked=True) * (1.0 / INPUT_SCALE)
    assert same(call(x, stored, "nvfp4", "nvfp4", blocked=True), want)


@pytest.mark.parametrize("kind", QUANTIZING)
def test_rows_the_tile_quantizes_itself_have_the_pre_passs_bits(kind):
    owned = 0
    for n, k in ((272, 8192), (500, 2048), (96, 2176), (1024, 256), (64, 128)):
        stored, _ = matrix(kind[0], n, k, kind[2])
        rows = activations(16, k, seed=n) * 3
        rows[1] = 0.0            # a zero row: the scale's floor
        rows[3, :70] = 0.0       # zero blocks
        rows[4, 5] = float("inf")
        rows[6, k - 1] = float("nan")
        steps = steps_of(kind[0], kind[1], k)
        for m in (*range(1, 10), 16):
            for splits in sorted({1, min(4, steps), min(16, steps)}):
                with switches(CRIT_OWN=0):
                    want = call(rows[:m], stored, *kind, splits=splits)
                    assert not mr.owns_rows(m, n, k, kind[0], kind[1], splits)
                for index in configurations(kind[1]):
                    with configured(kind[1], index) as module:
                        for pdl in (1, 0):
                            with switches(CRIT_PDL=pdl):
                                got = call(rows[:m], stored, *kind, splits=splits, module=module)
                            assert torch.equal(got.isnan(), want.isnan()), (n, k, m, splits, index, pdl)
                            assert same(got.nan_to_num(7.0), want.nan_to_num(7.0)), (n, k, m, splits, index, pdl)
                        owned += module.owns_rows(m, n, k, kind[0], kind[1], splits)
    assert owned


@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind[1] in mr.QUANTIZED])
@pytest.mark.parametrize("n, k, splits", [(500, 2048, 1), (272, 8192, 16), (1024, 256, 1), (96, 2048, 4)])
def test_rows_the_caller_quantized_keep_the_pre_passs_bits_without_a_scratch(kind, n, k, splits):
    weights, acts, _ = kind
    stored, _ = matrix(weights, n, k)
    w, scales, row_scale = stored
    for m in (1, 5, 8, 16, 40):
        x = activations(m, k, seed=m) * 3
        x[0, :7] = 0.0
        if m > 1:
            x[1] = 0.0   # a zero row: the scale's floor
        want = call(x, stored, *kind, splits=splits)
        rows, scale = quantized_rows(x, acts)
        for index in configurations(acts):
            with configured(acts, index) as module:
                for dtype in (torch.float32, torch.bfloat16):
                    out = torch.empty(m, n, dtype=dtype, device=dev)
                    module.mm_rows(rows, w, out, weights, scales, row_scale, acts, splits=splits, act_scale=scale,
                                   **sums(m, n, splits, acts))
                    assert same(out, want.to(dtype)), (m, dtype, index)
    with pytest.raises(RuntimeError, match="act_scale"):   # only FP8 rows come quantized
        mr.mm_rows(quantized_rows(x, "fp8_rows")[0], w, out, weights, scales, row_scale, "bf16", act_scale=scale)
    with pytest.raises(RuntimeError, match="act_scale"):
        mr.mm_rows(rows, w, out, weights, scales, row_scale, acts, act_scale=scale[:1])


@pytest.mark.parametrize("kind", KINDS)
def test_a_captured_call_replays_the_eager_bits(kind):
    stored, _ = matrix(kind[0], 640, 1024, kind[2])
    last = configurations(kind[1])[-1]
    for rows, splits, own, index in ((1, 1, 1, 0), (3, 2, 1, 0), (3, 2, 0, 0), (16, 2, 1, 0), (40, 2, 1, 0), (40, 2, 1, last),
                                     (64, 4, 1, last)):
        static, space, more = activations(rows, 1024), scratch(rows, 1024, kind[1]), sums(rows, 640, splits, kind[1])
        out = torch.empty(rows, 640, dtype=torch.float32, device=dev)
        with switches(CRIT_OWN=own), configured(kind[1], index) as module:
            how = {"splits": splits, "out": out, "space": space, "module": module, **more}
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                call(static, stored, *kind, **how)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call(static, stored, *kind, **how)
        for seed in (21, 22):
            fresh = activations(rows, 1024, seed=seed)
            static.copy_(fresh)
            graph.replay()
            torch.cuda.synchronize()
            assert same(out, call(fresh, stored, *kind, splits=splits)), (rows, own, index)
        assert not more or not more["counters"].any()


def test_it_refuses_what_it_cannot_read():
    stored, _ = matrix("nvfp4", 96, 256)
    w, scales, inverse = stored
    out = torch.empty(65, 96, device=dev)
    with pytest.raises(RuntimeError, match="1 to 64 rows"):
        mr.mm_rows(activations(65, 256), w, out, "nvfp4", scales, inverse)
    with pytest.raises(RuntimeError, match="multiple of 32"):
        mr.mm_rows(activations(2, 208), w[:, :104].contiguous(), out[:2], "nvfp4", scales[:, :13].contiguous(), inverse)
    with pytest.raises(RuntimeError, match="16-byte boundaries"):
        mr.mm_rows(torch.zeros(2, 264, dtype=torch.bfloat16, device=dev)[:, 4:].contiguous().as_strided((2, 256), (260, 1)),
                   w, out[:2], "nvfp4", scales, inverse)
    for acts in ("fp8_rows", "fp8_mma", "nvfp4_mma"):   # FP8 rows on NVFP4 weights; the FP4 MMA on row-major scales
        with pytest.raises(RuntimeError, match="activations 0 BF16"):
            mr.mm_rows(activations(2, 256), w, out[:2], "nvfp4", scales, inverse, acts=acts)
    with pytest.raises(RuntimeError, match="row scale"):
        mr.mm_rows(activations(2, 256), w, out[:2], "nvfp4", scales, None)
    with pytest.raises(RuntimeError, match="x's device"):
        mr.mm_rows(activations(2, 256), w, out[:2], "nvfp4", scales, inverse.cpu())
    with pytest.raises(RuntimeError, match="1 to 32 splits"):
        mr.mm_rows(activations(2, 256), w, out[:2], "nvfp4", scales, inverse, splits=33)
    with pytest.raises(RuntimeError, match="scratch"):
        mr.mm_rows(activations(2, 256), w, out[:2], "nvfp4", scales, inverse, acts="nvfp4", input_scale=3.0)
    if mr.fp4_mma(dev):
        with pytest.raises(RuntimeError, match="multiple of 128"):
            call(activations(2, 96), matrix("nvfp4", 64, 96, True)[0], "nvfp4", "nvfp4_mma", True)


def test_the_sums_order_is_the_matrixs_alone():
    # The most splits that leave each chain of the matrix a warp of its own in 170 CTAs of 16, then the fewest whose
    # chains are no longer. An engine's bits depend on it: a change here changes every engine's outputs.
    for weights, acts, n, k, splits in (
            ("fp8", "fp8_mma", 12288, 2048, 3), ("fp8", "fp8_mma", 9216, 2048, 4), ("fp8", "fp8_mma", 17408, 5120, 2),
            ("fp8", "fp8_mma", 2048, 4096, 8), ("fp8", "fp8_mma", 272, 8192, 16), ("fp8", "fp8_mma", 320, 10240, 14),
            ("fp8", "fp8_mma", 8192, 256, 1), ("nvfp4", "nvfp4_mma", 6656, 19968, 5), ("nvfp4", "nvfp4_mma", 39936, 6656, 1),
            ("nvfp4", "nvfp4_mma", 2560, 2560, 10), ("nvfp4", "bf16", 34816, 5120, 1), ("nvfp4", "bf16", 5120, 17408, 7),
            ("nvfp4", "bf16", 320, 10240, 10), ("bf16", "bf16", 96, 5120, 14), ("bf16", "bf16", 1, 2560, 10),
            ("int4_zp", "bf16", 4096, 11008, 8)):
        assert mr.order_splits(n, k, weights, acts) == splits, (weights, acts, n, k)
        assert splits <= steps_of(weights, acts, k)
    for refused in ((64, 96, "nvfp4", "nvfp4_pair"), (64, 96, "fp8", "fp8_pair"), (64, 256, "fp8", "nvfp4_pair"),
                    (64, 256, "nvfp4", "fp8_pair"), (100, 200, "nvfp4", "bf16"), (64, 96, "nvfp4", "nvfp4_mma"),
                    (64, 256, "nvfp4", "fp8_mma"),
                    (64, 256, "fp8", "nvfp4_mma"), (64, 256, "int8", "bf16")):
        with pytest.raises(ValueError):
            mr.order_splits(*refused)


# Knobs other than the defaults in one build for every structure: they change when loads run and which outputs a CTA
# computes, never an output's chain.
OTHER_KNOBS = {"decode-tile": {"TILE": 32, "HOIST": 2, "READS": 2, "COLS": 2},
               "fp8-tile": {"TILE": 16, "HOIST": 1, "READS": 1}, "fp4-tile": {"HOIST": 4, "COLS": 2},
               "prompt-tile": {"PW": 4, "PT": 32, "PK": 2, "PS": 2, "PF": 0, "PR": 2}}


def test_other_knobs_keep_the_default_bits():
    other = kbuild.load("mma-rows", knobs=OTHER_KNOBS)
    assert other is not mr
    for kind in KINDS:
        weights, acts, blocked = kind
        stored, _ = matrix(weights, 1000, 2048, blocked)
        x = activations(64, 2048)
        w, scales, row_scale = stored
        for rows in (1, 5, 16, 40, 64):
            want = call(x[:rows], stored, *kind, splits=3)
            assert same(call(x[:rows], stored, *kind, splits=3, module=other), want), (kind, rows)
            if kind in CODES:   # the FP8 MMA has no prompt tile, the FP4 MMA's has knobs of its own
                continue
            prompt, space = torch.empty_like(want), scratch(rows, 2048, acts)
            other.mm_prompt(x[:rows], w, prompt, weights, scales, row_scale, acts, INPUT_SCALE, blocked, 3, space)
            assert same(prompt, want), ("prompt", kind, rows)
            assert other.prompt_ctas(rows, 1000, 2048, weights, acts, 3, 1 << 20, 64) == 2 * other.prompt_ctas(
                rows, 1000, 2048, weights, acts, 3)   # PK 2: two CTAs a tile
            prompt.zero_()
            other.mm_prompt(x[:rows], w, prompt, weights, scales, row_scale, acts, INPUT_SCALE, blocked, 3, space,
                            partial=torch.empty(1 << 20, dtype=torch.float32, device=dev),
                            counters=torch.zeros(64, dtype=torch.int32, device=dev))
            assert same(prompt, want), ("prompt in parts", kind, rows)
