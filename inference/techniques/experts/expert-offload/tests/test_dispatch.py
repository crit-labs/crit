"""The dispatch between the device and the CPU tier on CUDA: any split of a layer's routes between the device part and the CPU
tier (slot -2) gives the all-device bits, the CPU routes posted and joined inside the stream also in a captured graph
replayed with new routes and splits, and every window answered (served or skipped, never failed)."""
from pathlib import Path
import random
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offload_code  # noqa: E402

HIDDEN, INTER, EXPERTS, LAYERS = 256, 128, 8, 2


class Split:
    """Every expert's bundle in host memory for the CPU tier and the first `resident` of a layer (-1: all) in a device
    store, a slot table a layer: a dispatch over both, as expert-offload makes one."""

    def __init__(self, format, resident=-1, in_stream=True, max_tokens=16, prompt_arithmetic="declared"):
        from crit_plugins.memory import of
        bundles, tier, dispatch = map(offload_code.module, ("cpu_bundles", "cpu_tier", "device_dispatch"))
        self.bundles, self.format, self.resident = bundles, format, resident
        self.tier = tier.CpuTier(HIDDEN, INTER, format, offload_code.source("arithmetic"),
                                 Path(offload_code.source("quantized").__path__[0]), native=in_stream, workers=3, pin=False)
        ext, why = dispatch.extension() if in_stream else (None, None)
        if in_stream and ext is None:
            raise unittest.SkipTest(why)
        from crit_plugins.kernels import load_kernel
        self.scratch = of("cuda").scratch("test-dispatch")
        part = dispatch.KernelRoutes(load_kernel(offload_code.module("prompt_items", "grouped").KERNEL, folder=offload_code.PLUGIN),
                                     bundles.layout(format, HIDDEN, INTER),
                                     offload_code.module("bundles", "grouped").kernel_layout, format, HIDDEN, INTER,
                                     scratch=self.scratch)
        self.engine = dispatch.DeviceDispatch("cuda", HIDDEN, INTER, format, self.tier, part, ext, EXPERTS,
                                              range(LAYERS), max_tokens=max_tokens, prompt_arithmetic=prompt_arithmetic,
                                              owner="test-dispatch")
        self.loaded, self.stores = {}, {}

    def load(self, layer, expert, gate_up, down):
        self.loaded[(layer, expert)] = bundle = self.bundles.pack(gate_up, down, self.format)
        self.tier.add(layer * EXPERTS + expert, bundle)

    def place(self):
        for layer in range(LAYERS):
            keep = EXPERTS if self.resident < 0 else self.resident
            slots = torch.full((EXPERTS,), -2, dtype=torch.int32)
            slots[:keep] = torch.arange(keep, dtype=torch.int32)
            self.stores[layer] = (torch.stack([self.loaded[(layer, e)] for e in range(keep)]).cuda(), slots.cuda())
        return self

    def forward(self, layer, x, ids, weights, prompt=None):
        return self.engine.forward(layer, x, ids, weights, *self.stores[layer], prompt=prompt)

    def forward_bundles(self, layer, x, ids, weights, store, table):
        return self.engine.forward(layer, x, ids, weights, store, table)

    def close(self):
        self.engine.close()
        self.tier.close()
        self.scratch.close()


def stored(generator, format):
    def matrix(rows, cols, input_scale):
        return {"weight": torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=generator),
                "scale": torch.randint(0x28, 0x48, (rows, cols // 16), dtype=torch.uint8, generator=generator),
                "global_scale": torch.rand(rows, generator=generator) * 100 + 50, "input_scale": torch.tensor(input_scale)}
    return matrix(2 * INTER, HIDDEN, 10.0), matrix(HIDDEN, INTER, 2.5)


def bits(t):
    return t.contiguous().view(torch.int32)


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "the device form runs on CUDA")
class DispatchDeviceTests(unittest.TestCase):
    def dispatch(self, resident=-1, format="nvfp4", seed=4, **options):
        experts, generator = Split(format, resident, **options), torch.Generator().manual_seed(seed)
        self.addCleanup(experts.close)
        for layer in range(LAYERS):
            for e in range(EXPERTS):
                experts.load(layer, e, *stored(generator, format))
        return experts.place()

    def routes(self, rng, tokens=4, top=4):
        ids = torch.tensor([rng.sample(range(EXPERTS), top) for _ in range(tokens)], dtype=torch.int64)
        ids[rng.randrange(tokens), rng.randrange(top)] = -1
        weights = torch.tensor([[rng.random() for _ in range(top)] for _ in range(tokens)], dtype=torch.float32)
        x = torch.tensor([[rng.gauss(0.0, 1.0) for _ in range(HIDDEN)] for _ in range(tokens)]).bfloat16()
        return x.cuda(), ids.cuda(), weights.cuda()

    def test_any_split_gives_the_all_device_bits(self):
        for format in ("nvfp4", "int4"):
            with self.subTest(format=format):
                rng = random.Random(1)
                everything, split = self.dispatch(-1, format), self.dispatch(3, format)
                for layer in range(LAYERS):
                    x, ids, weights = self.routes(rng)
                    want = everything.forward(layer, x, ids, weights)
                    self.assertTrue(torch.equal(bits(split.forward(layer, x, ids, weights)), bits(want)))
                    store, slots = everything.stores[layer]
                    for _ in range(6):   # random admission quotas: any expert may be sent to the CPU
                        table = slots.clone()
                        table[torch.tensor([e for e in range(EXPERTS) if rng.random() < 0.5], dtype=torch.long)] = -2
                        got = everything.forward_bundles(layer, x, ids, weights, store, table)
                        self.assertTrue(torch.equal(bits(got), bits(want)))
                torch.cuda.synchronize()
                status = everything.engine.status()
                self.assertFalse(status["failed"], status["error"])
                self.assertGreater(status["served"], 0)
                self.assertEqual(status["overflow"], [0, 0])

    def test_a_token_alone_gives_its_bits_beside_other_rows(self):
        experts = self.dispatch(3)
        x, ids, weights = self.routes(random.Random(5), tokens=6)
        batched = experts.forward(0, x, ids, weights)
        for t in range(6):
            alone = experts.forward(0, x[t:t + 1].clone(), ids[t:t + 1].clone(), weights[t:t + 1].clone())
            self.assertTrue(torch.equal(bits(alone[0]), bits(batched[t])), f"token {t}")

    def test_cpu_routes_join_inside_a_captured_graph(self):
        experts = self.dispatch(-1)
        rng = random.Random(7)
        x, ids, weights = self.routes(rng)
        experts.forward(0, x, ids, weights)   # the engine, its stores and its buffers at this shape, outside capture
        store, slots = experts.stores[0]
        table = slots.clone()
        experts.forward_bundles(0, x, ids, weights, store, table)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = experts.forward_bundles(0, x, ids, weights, store, table)
        served = experts.engine.box.served()
        for replay in range(8):
            nx, nids, nw = self.routes(rng)
            x.copy_(nx)
            ids.copy_(nids)
            weights.copy_(nw)
            table.copy_(slots)
            table[torch.tensor([e for e in range(EXPERTS) if rng.random() < 0.6], dtype=torch.long)] = -2
            graph.replay()
            torch.cuda.synchronize()
            want = experts.forward_bundles(0, x.clone(), ids.clone(), weights.clone(), store, slots)
            self.assertTrue(torch.equal(bits(out), bits(want)), f"replay {replay}")
        torch.cuda.synchronize()
        self.assertGreater(experts.engine.box.served(), served)
        self.assertFalse(experts.engine.status()["failed"])

    def test_a_post_from_the_caches_decided_hook_is_joined_by_the_forward(self):
        experts = self.dispatch(-1)
        rng = random.Random(11)
        x, ids, weights = self.routes(rng)
        want = experts.forward(0, x, ids, weights)
        store, slots = experts.stores[0]
        table = slots.clone()
        table[:4] = -2
        posts = experts.engine.status()["jobs"]
        experts.engine.post(0, x, ids, table)   # the cache's plan has it called before its fills
        got = experts.forward_bundles(0, x, ids, weights, store, table)
        self.assertEqual(experts.engine.status()["jobs"], posts + 1)   # posted once, joined by the forward
        self.assertTrue(torch.equal(bits(got), bits(want)))

    def test_fp32_or_bf16_x_give_the_same_bits(self):
        experts = self.dispatch(3)
        x, ids, weights = self.routes(random.Random(2))
        xf = x.float() + 1e-3 * torch.randn(x.shape, device="cuda")   # FP32 values that are no BF16
        a = experts.forward(0, xf, ids, weights)
        b = experts.forward(0, xf.bfloat16(), ids, weights)
        self.assertTrue(torch.equal(bits(a), bits(b)))

    def test_a_prompt_chunk_past_max_tokens_gives_the_all_device_bits(self):
        everything = self.dispatch(-1)   # max_tokens 16
        x, ids, weights = self.routes(random.Random(8), tokens=37)
        want = everything.forward(0, x, ids, weights)   # no -2: the handoff is skipped
        jobs = everything.engine.status()["jobs"]
        store, slots = everything.stores[0]
        table = slots.clone()
        table[:3] = -2
        got = everything.forward_bundles(0, x, ids, weights, store, table)   # in pieces of 16, 16 and 5 tokens
        self.assertTrue(torch.equal(bits(got), bits(want)))
        self.assertEqual(everything.engine.status()["jobs"], jobs + 3)

    def test_a_prompt_chunk_without_cpu_routes_runs_the_tensor_arithmetic(self):
        declared, tensor = self.dispatch(-1), self.dispatch(-1, prompt_arithmetic="tensor")
        x, ids, weights = self.routes(random.Random(9), tokens=37)   # past max_tokens 16, every route on the device
        want, got = declared.forward(0, x, ids, weights), tensor.forward(0, x, ids, weights)
        self.assertEqual(tensor.engine.status()["tensor_calls"], 1)
        self.assertLess(float((got - want).abs().max()), 0.05 * float(want.abs().max()) + 1e-3)
        decode = self.routes(random.Random(10), tokens=4)   # decode rows keep the declared order's bits
        self.assertTrue(torch.equal(bits(tensor.forward(0, *decode)), bits(declared.forward(0, *decode))))
        store, slots = tensor.stores[0]
        table = slots.clone()
        table[:3] = -2   # a CPU route takes part: the declared order, the CPU's bits
        self.assertTrue(torch.equal(bits(tensor.forward_bundles(0, x, ids, weights, store, table)), bits(want)))
        self.assertEqual(tensor.engine.status()["tensor_calls"], 1)

    def test_a_slot_table_of_another_length_is_refused(self):
        experts = self.dispatch(-1)
        x, ids, weights = self.routes(random.Random(3))
        experts.forward(0, x, ids, weights)
        store, slots = experts.stores[0]
        longer = torch.full((2 * EXPERTS,), -2, dtype=torch.int32, device="cuda")
        longer[:EXPERTS] = slots
        with self.assertRaisesRegex(ValueError, "one entry per expert"):
            experts.forward_bundles(0, x, ids, weights, store, longer)

    def test_a_cpu_tier_failure_raises_at_the_next_call_and_shows_in_the_status(self):
        experts = Split("nvfp4")   # the tier holds every expert but expert 5 of layer 0
        self.addCleanup(experts.close)
        generator = torch.Generator().manual_seed(4)
        for layer in range(LAYERS):
            for e in range(EXPERTS):
                matrices = stored(generator, "nvfp4")
                if (layer, e) == (0, 5):
                    experts.loaded[(0, 5)] = experts.bundles.pack(*matrices, "nvfp4")
                else:
                    experts.load(layer, e, *matrices)
        experts.place()
        x, ids, weights = self.routes(random.Random(5))
        experts.forward(0, x, ids, weights)
        store, slots = experts.stores[0]
        ids[0, 0] = 5
        table = slots.clone()
        table[5] = -2   # the cache sends expert 5 to the CPU tier, which does not hold it
        experts.forward_bundles(0, x, ids, weights, store, table)
        torch.cuda.synchronize()
        status = experts.engine.status()
        self.assertTrue(status["failed"])
        self.assertIn("expert id out of range", status["error"])
        with self.assertRaisesRegex(RuntimeError, "CPU tier failed"):
            experts.forward_bundles(0, x, ids, weights, store, table)

    def test_a_capture_without_the_in_stream_join_raises(self):
        experts = self.dispatch(-1, in_stream=False)
        self.assertFalse(experts.engine.in_stream)
        x, ids, weights = self.routes(random.Random(4))
        experts.forward(0, x, ids, weights)
        store, slots = experts.stores[0]
        table = slots.clone()
        table[:2] = -2
        want = experts.forward_bundles(0, x, ids, weights, store, table)   # the host path: the same bits
        self.assertTrue(torch.equal(bits(want), bits(self.dispatch(-1).forward(0, x, ids, weights))))
        graph = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(RuntimeError, "in-stream handoff"):
            with torch.cuda.graph(graph):
                experts.forward_bundles(0, x, ids, weights, store, table)

    def test_the_device_counts_the_jobs_a_replayed_graph_posts(self):
        experts = self.dispatch(-1)
        x, ids, weights = self.routes(random.Random(9))
        experts.forward(0, x, ids, weights)
        store, slots = experts.stores[0]
        table = slots.clone()
        table[:4] = -2
        experts.forward_bundles(0, x, ids, weights, store, table)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            experts.forward_bundles(0, x, ids, weights, store, table)
        before = experts.engine.status()["jobs"]
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(experts.engine.status()["jobs"], before + 5)


@unittest.skipIf(torch is None, "the device form's tensors are torch's")
class PhaseTests(unittest.TestCase):
    """A call's arithmetic follows the phase its caller states: a decode call past max_tokens (an eager step's many
    decode rows) keeps the declared order, so a decode row's bits never follow how many rows share its step; a prompt
    call past it takes the tensor arithmetic (prompt_arithmetic tensor). The engine's routing on the CPU, with a
    recording device part."""

    def test_a_decode_call_past_max_tokens_keeps_the_declared_order(self):
        module = offload_code.module("device_dispatch")
        ran = []

        class Part:
            def route_outputs(self, layer, x, ids, store, slots, arithmetic=None):
                ran.append(arithmetic or "declared")
                return x

            def combine(self, y, ids, weights):
                return y

        engine = module.DeviceDispatch.__new__(module.DeviceDispatch)
        engine.ext, engine.max_tokens, engine.prompt_arithmetic, engine.part = object(), 4, "tensor", Part()
        engine.tensor_calls, engine._check = 0, (lambda layer, ids, slots: None)
        ids, slots = torch.zeros(9, 2, dtype=torch.int64), torch.zeros(8, dtype=torch.int32)
        for prompt, want in ((False, "declared"), (True, "tensor"), (None, "tensor")):
            ran.clear()
            engine.forward(0, torch.zeros(9, 4), ids, None, None, slots, prompt=prompt)
            self.assertEqual(ran, [want], prompt)
