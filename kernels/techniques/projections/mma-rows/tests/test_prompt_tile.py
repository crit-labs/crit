"""mm_prompt, the prompt tiles (on the BF16 MMA and on codes), against mm_rows, the row tile, bit for bit: for
every weight format and activation quantization, with and without splits of K, every output of a prompt chunk of any
length equals the same row's output from a decode call (alone, or in a call of up to 64 rows), a tile's splits run in one
CTA or in several (partial and counters given: each later split's chain stored and added in split order), whatever
partial buffer bounds them; at the role shapes of real checkpoints with their matrices' splits, prompt chunks of 1 to
4,096 rows; and the call captured in a CUDA graph, its counters left zero."""
import itertools

import pytest
import torch

from crit_kernels import build as kbuild

from test_mma_rows import (COUNTERS, FORMATS, INPUT_SCALE, KINDS, activations, call, dev, matrix, mr, quantized_rows, same,
                           scratch, steps_of)

FP4 = [kind for kind in KINDS if kind[1] in mr.CODE_STEPS]   # the code tiles, where the device has the block-scaled MMA
PROMPTS = FORMATS + FP4                                      # the FP8 MMA has no prompt tile
# (role, weights, N, K): stacked matrices as model plugins load them (a llama-layout 33B NVFP4 checkpoint, a hybrid
# 27B one with FP8 attention projections and NVFP4 MLP), read from the checkpoints' headers.
ROLES = [("qkv", "nvfp4", 9216, 7168), ("o", "nvfp4", 7168, 7168), ("gate_up", "nvfp4", 44032, 7168),
         ("down", "nvfp4", 7168, 22016), ("gate_up", "nvfp4", 34816, 5120), ("down", "nvfp4", 5120, 17408),
         ("qkvz", "fp8", 16384, 5120), ("out", "fp8", 5120, 6144), ("qkv", "fp8", 14336, 5120)]
PARTIAL = 16 << 20   # quantized-projections' shared partial sums (64 MB)


def parallel_buffers(partial=PARTIAL):
    """partial and counters for mm_prompt (counters zero): a tile's splits in several CTAs where they fit."""
    return {"partial": torch.empty(max(1, partial), dtype=torch.float32, device=dev),
            "counters": torch.zeros(COUNTERS, dtype=torch.int32, device=dev)}


def prompt(x, stored, kind, splits=1, dtype=torch.float32, partial=PARTIAL, module=mr):
    """mm_prompt's outputs; partial: the FP32 elements its partial sums may take (None: no partial or counters, a
    CTA runs every split of its tile)."""
    w, scales, row_scale = stored
    out = torch.empty(x.shape[0], w.shape[0], dtype=dtype, device=dev)
    extra = {} if partial is None else parallel_buffers(partial)
    found = module.mm_prompt(x, w, out, kind[0], scales, row_scale, kind[1], INPUT_SCALE, kind[2], splits,
                             scratch(*x.shape, kind[1]), **extra)
    if extra:
        assert not extra["counters"].any(), "the counters are left zero"
    return found


def decoded(x, stored, kind, splits, per_call, dtype=torch.float32):
    """The outputs of x's rows as decode calls of `per_call` rows give them: the row tile's up to 16."""
    return torch.cat([call(x[i:i + per_call], stored, *kind, dtype=dtype, splits=splits)
                      for i in range(0, x.shape[0], per_call)])


@pytest.mark.parametrize("kind", PROMPTS)
@pytest.mark.parametrize("shape", [(96, 256), (1000, 5120), (130, 2048), (40, 640), (300, 1056), (300, 1152), (257, 96),
                                   (257, 128)])
def test_a_prompt_rows_bits_are_the_row_tiles_at_every_row_count(kind, shape):
    n, k = shape
    if k % mr.CODE_STEPS.get(kind[1], 1):
        pytest.skip(f"K a multiple of {mr.CODE_STEPS[kind[1]]}")
    stored, _ = matrix(kind[0], n, k, kind[2])
    steps = steps_of(kind[0], kind[1], k)
    x = activations(150, k)
    for splits in sorted({min(s, steps) for s in (1, 2, 3, 5, 32)}):
        found = prompt(x, stored, kind, splits)
        alone = decoded(x, stored, kind, splits, 1)
        assert same(found, alone), (splits, (found - alone).abs().max().item())
        assert same(prompt(x, stored, kind, splits, partial=None), found), splits
        for per_call in (*range(2, 18), 33, 64):
            assert same(found, decoded(x, stored, kind, splits, per_call)), (splits, per_call)
        for rows in (1, 2, 7, 8, 9, 63, 64, 65, 129):   # any chunk length: a row's bits are its own
            assert same(prompt(x[:rows], stored, kind, splits), found[:rows]), (splits, rows)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_every_output_type_rounds_the_same_sum(dtype):
    stored, _ = matrix("nvfp4", 300, 1056)
    x, kind = activations(70, 1056), FORMATS[0]
    assert same(prompt(x, stored, kind, 3, dtype), decoded(x, stored, kind, 3, 16, dtype))


@pytest.mark.parametrize("role, kind", [(role, kind) for role in ROLES
                                        for kind in [(role[1], "bf16", False)] + [kind for kind in FP4 if kind[0] == role[1]]],
                         ids=lambda v: f"{v[0]}-{v[2]}x{v[3]}" if len(v) == 4 else v[1])
def test_real_shapes_with_their_splits_from_one_row_to_4096(role, kind):
    _, weights, n, k = role
    stored, _ = matrix(weights, n, k, kind[2], seed=11)
    splits = mr.order_splits(n, k, *kind[:2])
    x = activations(4096, k, seed=13)
    found = prompt(x, stored, kind, splits, torch.bfloat16)
    assert same(found, decoded(x, stored, kind, splits, 16, torch.bfloat16))
    assert same(found[-48:], decoded(x[-48:], stored, kind, splits, 48, torch.bfloat16))
    for rows in (1, 5, 16, 17, 100, 1000):
        assert same(prompt(x[:rows], stored, kind, splits, torch.bfloat16), found[:rows]), rows


@pytest.mark.parametrize("kind, n, k", [(("fp8", "fp8_rows", False), 336, 10240), (("bf16", "bf16", False), 1, 2560),
                                        (("nvfp4", "nvfp4", True), 320, 10240), (("mxfp8", "bf16", False), 96, 2560),
                                        (("fp8", "bf16", False), 2560, 6144)] +
                         [(kind, n, 10240) for kind in FP4 for n in (320, 324)])
def test_a_tiles_splits_in_several_ctas_keep_the_bits_whatever_buffer_bounds_them(kind, n, k):
    # A narrow matrix's few tiles: its splits spread over CTAs (more CTAs than tiles), every output the row tile's bits;
    # a partial buffer too small for them takes fewer parts, none takes one CTA a tile: the same bits.
    stored, _ = matrix(kind[0], n, k, kind[2], seed=3)
    splits = mr.order_splits(n, k, *kind[:2])
    assert splits > 1
    for rows in (1, 17, 64, 200, 512):
        x = activations(rows, k, seed=rows)
        want = decoded(x, stored, kind, splits, 16)
        tiles = mr.prompt_ctas(rows, n, k, *kind[:2], splits)
        if rows * (2 if kind[1] in mr.PAIRS.values() else 1) <= 64:   # few tiles: their splits run in several CTAs
            assert mr.prompt_ctas(rows, n, k, *kind[:2], splits, PARTIAL, COUNTERS) > tiles, (rows, tiles)
        for partial in (PARTIAL, None, 1, 4096 * 8, 16384 * 3):
            assert same(prompt(x, stored, kind, splits, partial=partial), want), (rows, partial)
        assert same(prompt(x, stored, kind, splits, torch.bfloat16), decoded(x, stored, kind, splits, 64, torch.bfloat16)), rows


def test_prompt_rows_the_caller_quantized_keep_the_decode_bits():
    n, k, kind = 336, 10240, ("fp8", "fp8_rows", False)
    stored, _ = matrix("fp8", n, k, seed=3)
    w, scales, row_scale = stored
    splits = mr.order_splits(n, k, *kind[:2])
    for rows in (1, 17, 64, 200):
        x = activations(rows, k, seed=rows)
        want = prompt(x, stored, kind, splits)
        values, scale = quantized_rows(x, "fp8_rows")
        for extra in (parallel_buffers(), {}):
            out = torch.empty(rows, n, dtype=torch.float32, device=dev)
            mr.mm_prompt(values, w, out, "fp8", scales, row_scale, "fp8_rows", INPUT_SCALE, False, splits, None,
                         act_scale=scale, **extra)
            assert same(out, want), rows


@pytest.mark.parametrize("kind", [("fp8", "fp8_rows", False)] + FP4)
def test_a_captured_call_replays_with_the_same_bits(kind):
    stored, _ = matrix(kind[0], 520, 2048, kind[2])
    rows = 100 if kind[1] in mr.PAIRS.values() else 200   # a pair's tile takes two code rows a row
    x = activations(rows, 2048)
    expected = prompt(x, stored, kind, 4)
    w, scales, row_scale = stored
    out = torch.empty(rows, 520, dtype=torch.float32, device=dev)
    space, extra = scratch(rows, 2048, kind[1]), parallel_buffers()
    assert mr.prompt_ctas(rows, 520, 2048, *kind[:2], 4, PARTIAL, COUNTERS) > \
        mr.prompt_ctas(rows, 520, 2048, *kind[:2], 4)   # the replays run the splits in several CTAs

    def run():
        mr.mm_prompt(x, w, out, kind[0], scales, row_scale, kind[1], INPUT_SCALE, kind[2], 4, space, **extra)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert same(out, expected)
        assert not extra["counters"].any()


def test_shapes_and_operands_the_tiles_refuse():
    kind = FORMATS[0]
    stored, _ = matrix("nvfp4", 64, 256)
    w, scales, row_scale = stored
    x, out = activations(4, 256), torch.empty(4, 64, dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="multiple of"):
        prompt(activations(4, 250)[:, :240].contiguous(), (w[:, :120].contiguous(), scales, row_scale), kind)
    with pytest.raises(RuntimeError, match="splits"):
        prompt(x, stored, kind, 33)
    with pytest.raises(RuntimeError, match="together"):
        mr.mm_prompt(x, w, out, "nvfp4", scales, row_scale, splits=2, partial=torch.empty(64, device=dev))
    if FP4:
        with pytest.raises(RuntimeError, match="blocked"):   # the FP4 MMA reads blocked scales
            mr.mm_prompt(x, w, out, "nvfp4", scales, row_scale, "nvfp4_mma", INPUT_SCALE, False, 1, scratch(4, 256, "nvfp4_mma"))
        w, scales, row_scale = matrix("nvfp4", 64, 256, True)[0]
        with pytest.raises(RuntimeError, match="scratch"):
            mr.mm_prompt(x, w, out, "nvfp4", scales, row_scale, "nvfp4_mma", INPUT_SCALE, True, 1, scratch(1, 32, "nvfp4_mma"))


@pytest.mark.skipif(not FP4, reason="no FP4 MMA on this device or build (the sm_120 family)")
def test_the_fp4_tiles_parts_knob_keeps_the_bits_at_every_shape():
    # PK 2, 4 and 32 (one build, select()): wider matrices and longer prompts in parts, the row tile's bits.
    built = kbuild.load("mma-rows", configs={"fp4-prompt-tile": [{"PK": 2}, {"PK": 4}, {"PK": 32}]})
    for kind, (n, k) in itertools.product(FP4, ((2560, 2560), (5120, 17408), (520, 2048))):
        stored, _ = matrix(kind[0], n, k, kind[2], seed=6)
        splits = mr.order_splits(n, k, *kind[:2])
        x = activations(300, k, seed=n)
        want = decoded(x, stored, kind, splits, 16)
        for index in (1, 2, 3):
            kbuild.select(built, "fp4-prompt-tile", index)
            for rows in (16, 300):
                assert same(prompt(x[:rows], stored, kind, splits, module=built), want[:rows]), (kind, n, k, index, rows)
    kbuild.select(built, "fp4-prompt-tile", -1)
