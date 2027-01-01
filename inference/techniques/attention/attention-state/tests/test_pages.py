"""attention-state's device form: the paged KV pool keeps each sequence's rows where its host form keeps them, in torch
and through crit's paged-kv-attention writes (the same codes and scales)."""
from crit_plugins import StepBatch
from crit_plugins.device import DECODE, PREFILL
from crit_plugins.testing import PluginTestCase


class KVPoolTests(PluginTestCase):
    def pool(self, dtype="fp32", tokens=256, page=16, layers=(0, 3), kernels="auto", dim=4):
        self.torch = __import__("torch")
        device = self.device()
        kv = self.assemble(options={"page": page, "kernels": kernels})["kv_cache"]
        return kv.pool(list(layers), 2, dim, tokens, device, dtype), device

    def rows(self, n, seed, width=4):
        g = self.torch.Generator().manual_seed(seed)
        return self.torch.randn(n, 2, width, generator=g)

    def step(self, pool, device, rows, layer=3, seed=0):
        """Reserve and write `rows` of (sequence, first position, count[, phase]: a prompt chunk unless given); returns
        the keys and values written."""
        batch = StepBatch.build([row if len(row) == 4 else (*row, PREFILL) for row in rows], device)
        slots = pool.reserve(batch)
        width = pool.head_dim
        keys, values = self.rows(batch.tokens, seed, width).to(device), self.rows(batch.tokens, seed + 1, width).to(device)
        pool.write(layer, slots, keys, values)
        return batch, keys, values

    def test_rows_copied_through_the_tier_stores_restore_bit_for_bit_in_every_format(self):
        # The prompt cache's host and disk tiers: they gather a sequence's stored rows (codes and scales) from
        # tier_stores() at its tier_slots(), and scatter them into the slots of an empty sequence of another pool of
        # the same storage format that took pages for them (tier_take), which then gathers the same keys and values.
        import torch
        for dtype in ("fp32", "bf16", "fp8:row", "int8", "nvfp4"):
            dim = 64 if dtype == "nvfp4" else 4   # nvfp4 rows are a multiple of 16 values
            pool, device = self.pool(dtype, dim=dim)
            pool.open("a")
            self.step(pool, device, [("a", 0, 37)], layer=0, seed=1)
            self.step(pool, device, [("a", 0, 37)], layer=3, seed=3)
            pool.keep("a", 37)
            index = pool.tier_slots("a", 0, 30).to(device)
            rows = [store.index_select(1, index).cpu() for store in pool.tier_stores()]
            again, _ = self.pool(dtype, dim=dim)
            self.assertEqual(again.export_identity(), pool.export_identity())
            again.open("b")
            again.tier_take("b", 30)
            index = again.tier_slots("b", 0, 30).to(device)
            for store, found in zip(again.tier_stores(), rows):
                store.index_copy_(1, index, found.to(device))
            with self.subTest(dtype=dtype):
                self.assertEqual(again.length("b"), 30)
                self.assertEqual(len(rows), 4 if dtype in ("fp8:row", "int8", "nvfp4") else 2)   # codes, scales
                for layer in (0, 3):
                    for mine, theirs in zip(pool.gather(layer, "a", 30), again.gather(layer, "b", 30)):
                        self.assertTrue(torch.equal(mine, theirs))
                with self.assertRaises(ValueError):
                    again.tier_take("b", 30)   # only into an empty sequence
                with self.assertRaises(ValueError):
                    pool.tier_slots("a", 0, 49)   # past its pages
                # an elastic pool's freed pages may give their backing back: a copy still reading them is waited on
                # on the host; a pool of one allocation reuses them only through work on the engine's stream
                self.assertEqual((pool.tier_rows(16, 30), pool.tier_reuse()),
                                 ((16, 30), "host" if pool.elastic is not None else "device"))
        other, _ = self.pool("bf16", page=8)
        self.assertNotEqual(other.export_identity(), self.pool("bf16")[0].export_identity())

    def test_a_wrapped_ring_says_where_a_fork_of_it_may_resume(self):
        # A sliding window's ring holds its last pages: once it wraps, a fork kept to an earlier length would read
        # positions later ones wrote over (keep() frees nothing of a wrapped ring), so the prompt cache asks first.
        kv = self.assemble(options={"page": 16})["kv_cache"]
        pool = kv.pool([0], 1, 8, 256, "cpu", "fp32", page=16, sliding=40, span=24, positions=2048)
        pool.open("a")
        done = 0
        for count in [24] + [1] * 40:
            pool.reserve(StepBatch.build([("a", done, count, PREFILL if done == 0 else DECODE)], "cpu"))
            done += count
        self.assertEqual(pool.resumes_from("a"), 0)                     # 64 positions: the ring has not wrapped
        for _ in range(160):
            pool.reserve(StepBatch.build([("a", done, 1, DECODE)], "cpu"))
            done += 1
        oldest = (-(-done // 16) - pool.ring) * 16                      # the first position the ring still holds
        self.assertEqual(pool.resumes_from("a"), oldest + 40)

    def test_a_step_of_many_sequences_writes_each_where_it_reads_back(self):
        pool, device = self.pool()
        for sequence in "abc":
            pool.open(sequence)
        batch, keys, values = self.step(pool, device, [("a", 0, 20), ("b", 0, 1), ("c", 0, 5)])
        for r in range(batch.rows):
            sequence, first, count, _ = batch.row(r)
            k, v = pool.gather(3, sequence, count)
            self.assertTrue(self.torch.equal(k.cpu(), keys[first:first + count].cpu()))
            self.assertTrue(self.torch.equal(v.cpu(), values[first:first + count].cpu()))
        # Another layer of the pool is apart.
        self.assertEqual(float(pool.gather(0, "a", 20)[0].abs().sum()), 0.0)
        self.assertEqual(pool.free_pages(), 16 - 2 - 1 - 1)

    def test_keep_rolls_a_verify_window_back_and_frees_its_pages(self):
        pool, device = self.pool()
        pool.open("a")
        self.step(pool, device, [("a", 0, 16)])
        pool.keep("a", 16)
        _, keys, _ = self.step(pool, device, [("a", 16, 4, DECODE)], seed=5)   # a verify window of 4
        pool.keep("a", 17)   # one row accepted
        self.assertEqual((pool.length("a"), len(pool.table("a"))), (17, 2))
        self.assertTrue(self.torch.equal(pool.gather(3, "a", 17)[0][16].cpu(), keys[0].cpu()))
        pool.keep("a", 16)
        self.assertEqual(len(pool.table("a")), 1)
        with self.assertRaisesRegex(ValueError, "holds 16 reserved positions"):
            pool.keep("a", 20)

    def test_a_fork_shares_its_parents_pages_until_one_writes(self):
        pool, device = self.pool()
        pool.open("a")
        _, keys, _ = self.step(pool, device, [("a", 0, 20)])
        pool.keep("a", 20)
        pool.fork("a", "b")
        self.assertEqual(pool.table("a"), pool.table("b"))
        self.step(pool, device, [("b", 20, 3)], seed=9)   # into the page they share: b copies it first
        self.assertEqual(pool.table("a")[0], pool.table("b")[0])
        self.assertNotEqual(pool.table("a")[1], pool.table("b")[1])
        self.assertTrue(self.torch.equal(pool.gather(3, "b", 20)[0].cpu(), keys.cpu()))
        self.assertTrue(self.torch.equal(pool.gather(3, "a", 20)[0].cpu(), keys.cpu()))
        pool.close("a")
        pool.close("b")
        self.assertEqual(pool.free_pages(), 16)

    def test_an_fp8_pool_stores_e4m3_with_its_layers_scales(self):
        for kernels in ("auto", "torch"):
            pool, device = self.pool("fp8", kernels=kernels)
            pool.set_scales(3, 0.5, 2.0)
            pool.open("a")
            _, keys, values = self.step(pool, device, [("a", 0, 8)])
            k, v = pool.gather(3, "a", 8)
            # E4M3 keeps 3 mantissa bits (a relative step of 1/8), then the BF16 the pool computes in.
            for found, wrote in ((k, keys), (v, values)):
                error = (found.float().cpu() - wrote.cpu()).abs()
                self.assertTrue(bool((error <= 0.07 * wrote.cpu().abs() + 0.02).all()), float(error.max()))

    def test_row_scaled_pools_store_codes_with_a_scale_per_position_and_head(self):
        for dtype, top in (("int8", 127), ("fp8:row", 448)):
            pool, device = self.pool(dtype)
            pool.open("a")
            _, keys, values = self.step(pool, device, [("a", 0, 20)])
            k, v = pool.gather(3, "a", 20)
            for found, wrote in ((k, keys), (v, values)):
                # INT8: half a code step of the row's own scale; E4M3: 1/16 of the value; then BF16.
                step = wrote.cpu().abs().amax(dim=-1, keepdim=True) / top
                error = (found.float().cpu() - wrote.cpu()).abs()
                bound = 0.5 * step + 0.008 * wrote.cpu().abs() + 1e-6 if dtype == "int8" else \
                    0.07 * wrote.cpu().abs() + 4 * step
                self.assertTrue(bool((error <= bound).all()), (dtype, float(error.max())))
            # A fork's copied page keeps its scales.
            pool.keep("a", 20)
            pool.fork("a", "b")
            self.step(pool, device, [("b", 20, 3)], seed=9)
            self.assertTrue(self.torch.equal(pool.gather(3, "b", 20)[0].cpu(), k.cpu()))

    def test_row_scaled_codes_are_the_torch_rules_whatever_path_writes_them(self):
        # With crit's paged-kv-attention kernel loaded, a CUDA pool writes keys and values in one launch: the same
        # codes and scales as int8_rows and fp8_rows compute.
        from crit_plugins.assemble import load_module
        pages = load_module(self.registry()["attention-state"]).pages
        for dtype, rule in (("int8", pages.int8_rows), ("fp8:row", pages.fp8_rows), ("nvfp4", pages.nvfp4_rows)):
            for kernels in ("auto", "torch"):
                pool, device = self.pool(dtype, page=16, layers=(0, 3), kernels=kernels, dim=64)
                pool.open("a")
                _, keys, values = self.step(pool, device, [("a", 0, 37)])
                table = self.torch.tensor(pool.table("a"), device=device)
                for store, scales, wrote in ((pool.k[1], pool.k_scales[1], keys), (pool.v[1], pool.v_scales[1], values)):
                    codes, scale = rule(wrote)
                    found = store.index_select(0, table).reshape(-1, 2, pool.k_width)[:37]
                    if dtype == "fp8:row":
                        found, codes = found.view(self.torch.uint8), codes.view(self.torch.uint8)
                    self.assertTrue(self.torch.equal(found.cpu(), codes.cpu()), (dtype, kernels))
                    self.assertTrue(self.torch.equal(scales.index_select(0, table).reshape(-1, 2)[:37].cpu(),
                                                     scale.cpu()), (dtype, kernels))

    def test_an_nvfp4_pool_stores_the_host_codecs_rows_and_reads_them_back_decoded(self):
        # nvfp4 pages (quality mode speed's): a row of 64 values in 36 bytes, its codes and block scales the NVFP4 host
        # codec's at the row's own global scale (crit_plugins.encodings.nvfp4_kv_rows) with its FP32 scale beside them;
        # gather and rows_at decode e2m1 * e4m3 * scale; forks and the pricing follow the packed width (the tiers' copies:
        # test_rows_copied_through_the_tier_stores_restore_bit_for_bit_in_every_format).
        from crit_plugins import encodings
        from crit_plugins.assemble import load_module
        pages = load_module(self.registry()["attention-state"]).pages
        pool, device = self.pool("nvfp4", dim=64)
        self.assertEqual((pool.k_width, pool.v_width, tuple(pool.k.shape[-1:])), (36, 36, (36,)))
        self.assertEqual(pages.position_bytes(2, 2, 64, "nvfp4"), 2 * 2 * (36 + 36) + 2 * 2 * 2 * 4)
        pool.open("a")
        _, keys, values = self.step(pool, device, [("a", 0, 20)])
        k, v = pool.gather(3, "a", 20)
        for found, wrote in ((k, keys), (v, values)):
            packed, scale = encodings.nvfp4_kv_rows(wrote)
            want = encodings.nvfp4_kv_values(packed, 64) * scale[..., None]
            self.assertTrue(self.torch.equal(found.cpu(), want.to(found.dtype).cpu()))
        slots = self.torch.tensor([pool.table("a")[0] * 16 + 3], device=device)
        at_k, _ = pool.rows_at(3, slots)
        self.assertTrue(self.torch.equal(at_k[0].to(k.dtype).cpu(), k[3].cpu()))   # FP32 there, the compute dtype here
        pool.keep("a", 20)
        pool.fork("a", "b")
        self.step(pool, device, [("b", 20, 3)], seed=9)
        self.assertTrue(self.torch.equal(pool.gather(3, "b", 20)[0].cpu(), k.cpu()))
        with self.assertRaises(ValueError):
            self.pool("nvfp4", dim=40)   # rows of a multiple of 16 values

    def test_a_row_every_few_positions_follows_its_sequence_as_every_row_does(self):
        # kv:stride: the slots are positions', the stored rows the blocks'. Written at a block's last position, a
        # block's row is found through a fork, a copy before a write, a roll back inside a block and the tiers' copy.
        torch = __import__("torch")
        device = self.device()
        kv = self.assemble(options={"page": 16})["kv_cache"]
        def made():
            pool = kv.pool([0, 3], 1, 8, 256, device, "bf16", value_dim=0, stride=4)
            self.assertEqual((pool.page, pool.page_rows, tuple(pool.k.shape[2:])), (16, 4, (4, 1, 8)))
            return pool
        pool = made()
        def write(pool, sequence, first, count, value):
            batch = StepBatch.build([(sequence, first, count, PREFILL)], device)
            rows = pool.stored_rows(pool.reserve(batch))
            ends = [t for t in range(count) if (first + t) % 4 == 3]
            keys = torch.tensor([[[value + (first + t) // 4] * 8] for t in ends], dtype=torch.bfloat16, device=device)
            pool.write(3, rows[torch.tensor(ends, device=device)], keys, None)
            pool.keep(sequence, first + count)
        def read(pool, sequence, blocks):
            at = torch.tensor([pool.table(sequence)[(4 * b + 3) // 16] * 16 + (4 * b + 3) % 16 for b in range(blocks)],
                              device=device)
            return pool.rows_at(3, pool.stored_rows(at))[0][:, 0, 0].tolist()
        pool.open("a")
        write(pool, "a", 0, 42, 100)
        self.assertEqual(read(pool, "a", 10), [100 + b for b in range(10)])
        pool.fork("a", "b")
        pool.keep("b", 34)                       # inside block 8, whose page both hold
        write(pool, "b", 34, 9, 50)
        self.assertEqual(read(pool, "b", 10), [100 + b for b in range(8)] + [58, 59])
        self.assertEqual(read(pool, "a", 10), [100 + b for b in range(10)])
        self.assertEqual([pool.tier_rows(0, 42), pool.tier_rows(32, 42)], [(0, 10), (8, 10)])
        index = pool.tier_slots("b", 0, 10).to(device)
        kept = [store.index_select(1, index) for store in pool.tier_stores()]
        again = made()
        again.open("c")
        again.tier_take("c", 43)
        self.assertEqual((again.length("c"), len(again.table("c"))), (43, 3))
        for store, rows in zip(again.tier_stores(), kept):
            store.index_copy_(1, again.tier_slots("c", 0, 10).to(device), rows)
        write(again, "c", 43, 1, 20)             # its block 10, begun before the copy
        self.assertEqual(read(again, "c", 11), read(pool, "b", 10) + [30])
        self.assertEqual(again.export_identity(), pool.export_identity())
        self.assertEqual(pool.stored_rows(torch.tensor([-1, 3, 4])).tolist(), [-1, 0, 1])
        with self.assertRaisesRegex(ValueError, "rows_at"):
            pool.gather(3, "a", 4)
        for refused in (dict(stride=4), dict(value_dim=0, stride=3), dict(value_dim=0, stride=4, sliding=8, positions=64)):
            with self.assertRaisesRegex(ValueError, "keys only"):
                kv.pool([0], 1, 8, 64, device, "bf16", **refused)

    def test_a_full_pool_is_refused(self):
        pool, device = self.pool(tokens=32)
        pool.open("a")
        with self.assertRaisesRegex(MemoryError, "2 pages of 16 tokens are all in use"):
            self.step(pool, device, [("a", 0, 40)])


class ElasticKVPoolTests(KVPoolTests):
    """The same pool with its pages in an elastic range (the plugin's `elastic` option): what it stores and frees is
    the same, and it backs only the pages its sequences hold."""

    def pool(self, dtype="fp32", tokens=256, page=16, layers=(0, 3), kernels="auto", dim=4):
        self.torch = __import__("torch")
        device = self.device()
        kv = self.assemble(options={"page": page, "kernels": kernels, "elastic": True})["kv_cache"]
        return kv.pool(list(layers), 2, dim, tokens, device, dtype), device

    def test_an_elastic_pool_backs_the_pages_its_sequences_hold_and_gives_them_back(self):
        from crit_plugins import memory
        if self.device() != "cuda" or not memory.of("cuda").elastic_ranges:
            self.skipTest("an elastic range is the CUDA driver's")
        pool, device = self.pool(tokens=16 * 1024, dim=512)   # 64 KB a page and layer tensor: 262 MB of address space
        self.assertIsNotNone(pool.elastic)
        whole = pool.memory.numel()
        self.assertEqual(pool.backed, 0)
        self.assertLess(pool.backed_bytes(), whole // 8)        # the dump pages alone
        pool.open("a")
        _, a_keys, a_values = self.step(pool, device, [("a", 0, 20)])
        self.assertEqual(pool.backed, 256)                      # 4,096 tokens of every layer at a time
        small = pool.backed_bytes()
        self.assertLess(small, whole // 2)
        pool.open("b")
        _, b_keys, _ = self.step(pool, device, [("b", 0, 12000)], seed=5)
        self.assertEqual(pool.backed, 768)                      # 2 + 750 pages held: backed up to the next 256
        self.assertGreater(pool.backed_bytes(), 2 * small)
        self.assertTrue(self.torch.equal(pool.gather(3, "b", 12000)[0].cpu(), b_keys.cpu()))
        pool.close("b")                                         # its pages go back, a BACK of room kept
        self.assertEqual(pool.backed, 512)
        self.assertLess(pool.backed_bytes(), small * 2 + (8 << 20))
        k, v = pool.gather(3, "a", 20)                          # what stayed backed kept its rows
        self.assertTrue(self.torch.equal(k.cpu(), a_keys.cpu()) and self.torch.equal(v.cpu(), a_values.cpu()))
        pool.open("c")
        _, c_keys, _ = self.step(pool, device, [("c", 0, 9000)], seed=7)   # the pages backed again come usable
        self.assertTrue(self.torch.equal(pool.gather(3, "c", 9000)[0].cpu(), c_keys.cpu()))

    def test_closing_the_plugin_gives_every_pools_range_back_to_the_device(self):
        # The Flash-Next build's leak: the device's registry of ranges kept a closed engine's pools, so an engine
        # reopened in the same process (crit serve's reload, Eval's lower-context engine) started with less memory.
        from crit_plugins import memory
        if self.device() != "cuda" or not memory.of("cuda").elastic_ranges:
            self.skipTest("an elastic range is the CUDA driver's")
        kv = self.assemble(options={"page": 16, "elastic": True})["kv_cache"]
        pools = [kv.pool([0, 3], 2, 4, 256, "cuda", "fp32") for _ in range(2)]
        ranges = [pool.elastic.range for pool in pools]
        device = memory.of(pools[0].device)
        self.assertEqual(sum(made in ranges for made in device.ranges.values()), 2)
        kv.close()
        self.assertFalse([key for key, made in device.ranges.items() if made in ranges])
        self.assertTrue(all(pool.elastic is None for pool in pools) and all(not made.base for made in ranges))
        kv.close()   # a second close finds nothing left

    def test_host_memory_holds_the_pages_the_device_cannot_and_every_row_reads_the_same(self):
        from unittest import mock
        from crit_plugins import memory
        if self.device() != "cuda" or not memory.of("cuda").elastic_ranges:
            self.skipTest("an elastic range is the CUDA driver's")
        self.torch = __import__("torch")
        kv = self.assemble(options={"page": 16, "elastic": True, "host_pages_mib": 512})["kv_cache"]
        pool = kv.pool([0, 3], 2, 512, 16 * 1024, "cuda", "fp32")
        pool.open("a")
        _, keys, values = self.step(pool, "cuda", [("a", 0, 20)])
        self.assertEqual((pool.backed, pool.host_bytes), (256, 0))
        pool.open("b")
        device_bytes = pool.backed_bytes()
        with mock.patch.object(memory.of("cuda").readings, "free", lambda: 0):   # a full device, nobody to give
            _, b_keys, b_values = self.step(pool, "cuda", [("b", 0, 5000)], seed=5)   # past the 256 pages backed
        self.assertEqual(pool.backed, 512)
        self.assertGreater(pool.host_bytes, 0)
        self.assertEqual(pool.backed_bytes(), device_bytes)                       # no device memory was taken for it
        k, v = pool.gather(3, "b", 5000)                                          # rows on the device and on the host
        self.assertTrue(self.torch.equal(k.cpu(), b_keys.cpu()) and self.torch.equal(v.cpu(), b_values.cpu()))
        k, v = pool.gather(3, "a", 20)
        self.assertTrue(self.torch.equal(k.cpu(), keys.cpu()) and self.torch.equal(v.cpu(), values.cpu()))
        held = pool.host_bytes
        pool.close("b")                 # the host's pages go back with theirs, but for a granule a tensor's end shares
        self.assertLessEqual(pool.host_bytes, 4 * memory.granularity(0))
        self.assertLess(pool.host_bytes, held // 4)

    def test_an_elastic_pool_refuses_pages_the_device_has_no_memory_for(self):
        from unittest import mock
        from crit_plugins import memory
        if self.device() != "cuda" or not memory.of("cuda").elastic_ranges:
            self.skipTest("an elastic range is the CUDA driver's")
        pool, device = self.pool(tokens=16 * 1024, dim=512)
        pool.open("a")
        _, keys, _ = self.step(pool, device, [("a", 0, 20)])
        pool.open("b")
        with mock.patch.object(memory.of("cuda").readings, "free", lambda: 0):   # a full device, nobody to give
            with self.assertRaises(MemoryError):
                self.step(pool, device, [("b", 0, 5000)], seed=5)                 # past the 256 pages backed
            self.assertEqual(pool.backed, 256)                                    # nothing was backed for it
            closed = []
            pool.on_exhausted(lambda: not closed and (pool.close("b"), closed.append("b")) is not None)
            pool.open("c")
            self.step(pool, device, [("c", 0, 4000)], seed=7)    # what could close closed: its pages serve
        self.assertEqual((closed, pool.backed), (["b"], 256))
        self.assertTrue(self.torch.equal(pool.gather(3, "a", 20)[0].cpu(), keys.cpu()))

    def test_an_elastic_pool_lends_nothing(self):
        kv = self.assemble(options={"elastic": True})["kv_cache"]
        pool = kv.pool([0], 2, 4, 256, self.device(), "fp32", spare=4096)   # spare bytes for a borrower: one allocation
        self.assertIsNone(pool.elastic)
