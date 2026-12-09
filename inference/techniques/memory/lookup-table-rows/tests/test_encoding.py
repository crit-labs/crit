"""How lookup-table-rows holds a table (the `rows` option, table_encoding): a table stored in 16 or 32 bits is held as
BF16 by default and as stored with `stored`, re-encoded to FP8 with a scale a row or to NVFP4 for capacity, and a table
stored quantized always as stored; every place (the device, host memory, files) gives the same held rows, a file table
re-encoded once into the cache folder and reopened from it, else read as stored and rounded on lookup; the plan's
price of a table is the bytes it is held in, and the facts name each table's stored and held form."""
import os
import tempfile

from crit_plugins.testing import PluginTestCase

NO_HOST_MEMORY = "host memory regions need libc's mmap, which Windows does not have"


class TableEncodingTests(PluginTestCase):
    def setUp(self):
        torch = self.torch = __import__("torch")
        g = torch.Generator().manual_seed(5)
        # rows of very different magnitudes: a scale a row (fp8:row) and NVFP4's block scales follow them
        self.table = torch.randn(300, 32, generator=g) * torch.logspace(-3, 2, 300)[:, None]
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "rows.bin")
        with open(self.path, "wb") as f:
            f.write(b"h" * 16 + self.table.numpy().tobytes())
        self.source = {"paths": [self.path], "offsets": [16], "rows": [300]}
        for name, value in (("CRIT_PLUGIN_CACHE_LEDGER", os.path.join(self.folder.name, "ledger.json")),
                            ("CRIT_DISK_FLOOR_GIB", "0")):
            self.addCleanup(os.environ.__setitem__, name, os.environ[name]) if name in os.environ \
                else self.addCleanup(os.environ.pop, name, None)
            os.environ[name] = value

    def plugin(self, **options):
        return self.assemble(options=options)["embeddings"]

    def ids(self, values):
        return self.torch.tensor(values, dtype=self.torch.int64, device=self.device())

    def reference(self, rows):
        """The table's rows as the `rows` option holds them, by crit_plugins.encodings' re-encoders."""
        torch = self.torch
        from crit_plugins import encodings
        if rows == "stored":
            return self.table
        if rows == "bf16":
            return self.table.to(torch.bfloat16)
        if rows == "fp8":
            found, _ = encodings.encode({"weight": self.table}, "bf16", "fp8")
            return (found["weight"].float() * found["scale"][:, None]).to(torch.bfloat16)
        found, _ = encodings.encode({"weight": self.table}, "bf16", "nvfp4")
        lut = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
        codes = found["weight"]
        values = lut[torch.stack((codes & 15, codes >> 4), -1).view(300, 32).long()].view(300, 2, 16)
        scales = found["scale"].view(torch.float8_e4m3fn).float().view(300, 2, 1)
        return ((values * scales).view(300, 32) * (1.0 / float(found["global_scale"]))).to(torch.bfloat16)

    def test_every_place_holds_the_rows_the_option_asks(self):
        torch, device = self.torch, self.device()
        want = [0, 299, 150, 7, 150]
        for rows in ("bf16", "stored", "fp8", "nvfp4"):
            expected = self.reference(rows)[want]
            for place in ("device", "host", "files"):
                with self.subTest(rows=rows, place=place):
                    if place == "host" and os.name == "nt":
                        self.skipTest(NO_HOST_MEMORY)
                    plugin = self.plugin(rows=rows, directory=self.folder.name)
                    if place == "device":
                        table = plugin.store(self.table.to(device))
                    else:
                        table = plugin.open(self.source, 32, torch.float32, device, resident=place == "host")
                    got = table.lookup(self.ids(want)).cpu()
                    self.assertEqual(got.dtype, expected.dtype)
                    self.assertTrue(torch.equal(got, expected), (rows, place, (got.float() - expected.float()).abs().max()))
                    held = plugin.facts()["embeddings"]["held"][-1]
                    self.assertEqual(held["stored"], "float32")
                    self.assertEqual(held["held"], {"bf16": "bfloat16", "stored": "float32", "fp8": "fp8:row",
                                                    "nvfp4": "nvfp4"}[rows])
                    self.assertEqual(held["bytes"], plugin.held_bytes("F32", 300, 32, 300 * 32 * 4))

    def test_the_plan_prices_a_table_at_the_bytes_it_is_held_in(self):
        sizes = {"bf16": 300 * 64, "stored": 300 * 128, "fp8": 300 * 36, "nvfp4": 300 * 18}
        for rows, nbytes in sizes.items():
            with self.subTest(rows=rows):
                plugin = self.plugin(rows=rows)
                self.assertEqual(plugin.held_bytes("F32", 300, 32, 300 * 128), nbytes)
                # a table stored quantized is held as stored, whatever the option
                self.assertEqual(plugin.held_bytes("U8", 300, 32, 1234), 1234)
                self.assertEqual(plugin.held_bytes("gguf", 300, 32, 999), 999)
        # rows that are not whole NVFP4 blocks stay BF16
        self.assertEqual(self.plugin(rows="nvfp4").held_bytes("BF16", 10, 24, 480), 480)

    def test_a_file_table_is_re_encoded_into_the_cache_once_and_reopened(self):
        torch, device = self.torch, self.device()
        first = self.plugin(rows="nvfp4", directory=self.folder.name)
        a = first.open(self.source, 32, torch.float32, device)
        self.assertIn("re-encoded into", first.facts()["embeddings"]["held"][-1]["note"])
        second = self.plugin(rows="nvfp4", directory=self.folder.name)
        b = second.open(self.source, 32, torch.float32, device)
        self.assertIn("reopened from", second.facts()["embeddings"]["held"][-1]["note"])
        ids = self.ids(list(range(0, 300, 7)))
        self.assertTrue(torch.equal(a.lookup(ids).cpu(), b.lookup(ids).cpu()))
        encoded = os.path.join(self.folder.name, "encoded-tables")
        self.assertEqual(len([n for n in os.listdir(encoded) if n.endswith(".bin")]), 2)   # codes and scales

    def test_without_a_cache_a_file_table_is_read_as_stored_and_rounded_on_lookup(self):
        torch, device = self.torch, self.device()
        plugin = self.plugin(rows="bf16")   # no directory, and the test's context gives no cache folder
        if plugin.device_rows.cache is not None:
            self.skipTest("the harness's context names a cache folder")
        table = plugin.open(self.source, 32, torch.float32, device)
        got = table.lookup(self.ids([3, 299])).cpu()
        self.assertTrue(torch.equal(got, self.table[[3, 299]].to(torch.bfloat16)))
        held = plugin.facts()["embeddings"]["held"][-1]
        self.assertEqual(held["held"], "bfloat16")
        self.assertIn("read as stored", held["note"])

    def test_a_table_stored_quantized_is_held_as_stored(self):
        torch, device = self.torch, self.device()
        g = torch.Generator().manual_seed(6)
        codes = torch.randint(0, 256, (11, 16), dtype=torch.uint8, generator=g)
        scales = torch.randint(0, 0x7F, (11, 2), dtype=torch.uint8, generator=g)
        ids = self.ids([3, 0, 10])
        found = [self.plugin(rows=rows).store(codes.to(device), "nvfp4", scales.to(device), 0.5).lookup(ids).cpu()
                 for rows in ("bf16", "stored", "fp8", "nvfp4")]
        for other in found[1:]:
            self.assertTrue(torch.equal(found[0], other))

    def test_an_unknown_encoding_is_refused(self):
        with self.assertRaises(ValueError):
            self.plugin(rows="int4")
