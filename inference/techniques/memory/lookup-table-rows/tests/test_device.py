"""lookup-table-rows' device form gives the stored rows byte for byte: from the device, from registered host memory,
from one or many files through the native reader (and its Python fallback); prefetched rows are served from the
hot-row cache and the others read; a lookup over files or host memory captures in a CUDA graph and replays; a buffer
set is reused only after its last lookup ran; a read that failed in a host function is never served again."""
import os
import tempfile
import unittest

from crit_plugins.testing import PluginTestCase

# Host memory regions (a table opened from a tensor, or a file mapped) need libc's mmap, which Windows does not
# have; files read by the readers and device tables work everywhere.
HOST_PLACES = ("host", "mapped")
NO_HOST_MEMORY = "host memory regions need libc's mmap, which Windows does not have"


class HostRowsTests(PluginTestCase):
    def setUp(self):
        self.torch = __import__("torch") if self.device() else None
        g = self.torch.Generator().manual_seed(3)
        self.table = self.torch.randint(0, 256, (1000, 90), dtype=self.torch.uint8, generator=g)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.paths = []
        for i, (first, last) in enumerate(((0, 300), (300, 301), (301, 1000))):
            path = os.path.join(self.folder.name, f"rows-{i}.bin")
            with open(path, "wb") as f:
                f.write(self.table[first:last].numpy().tobytes())
            self.paths.append(path)

    def plugin(self, **options):
        return self.assemble(options=options)["embeddings"]

    def ids(self, values):
        return self.torch.tensor(values, dtype=self.torch.int64, device=self.device())

    def test_every_place_gives_the_stored_rows(self):
        torch, device = self.torch, self.device()
        want = [5, 299, 300, 301, 999, 5, 0, 640]
        expected = self.table[want]
        for place in ("device", "host", "files", "mapped", "python"):
            with self.subTest(place=place):
                if place in HOST_PLACES and os.name == "nt":
                    self.skipTest(NO_HOST_MEMORY)
                rows = self.plugin(native=place != "python")
                if place == "device":
                    rows.store(self.table.to(device))
                elif place == "host":
                    rows.open(self.table, 90, torch.uint8, device)
                elif place == "mapped":
                    rows.open(self.paths[2], 90, torch.uint8, device, mapped=True)
                else:
                    rows.open(self.paths, 90, torch.uint8, device)
                ids = want if place != "mapped" else [w - 301 for w in want if w >= 301]
                got = rows.lookup(self.ids(ids)).cpu()
                ref = expected if place != "mapped" else self.table[[w for w in want if w >= 301]]
                self.assertTrue(torch.equal(got, ref))
                with self.assertRaises(IndexError):
                    rows.lookup(self.ids([1000 if place != "mapped" else 699]))
                if place in ("files", "python"):
                    # The native reader where it built here (a compiler and Ninja); else the facts say why not.
                    facts = rows.facts()["embeddings"]
                    native = place == "files" and "native_unavailable" not in facts
                    self.assertEqual(facts["reader"], "native" if native else "python")

    def test_a_resident_table_over_many_files_is_served_from_one_joined_file_of_the_cache(self):
        # Rows stored in pieces (three files here) are read into memory of their own at the first open and joined
        # into one file of the host's cache once the load is over; a later open's table is that file's own pages,
        # registered read-only: no copy of them beside the page cache.
        import glob
        torch, device = self.torch, self.device()
        if os.name == "nt" or torch.device(device).type != "cuda":
            self.skipTest("a joined table is registered host memory of a CUDA device")
        want = [5, 299, 300, 301, 999, 0, 640]
        from unittest import mock
        from crit_plugins.memory import of
        with tempfile.TemporaryDirectory() as cache, \
                mock.patch.dict(os.environ, {"CRIT_PLUGIN_CACHE_LEDGER": os.path.join(cache, "ledger.json"),
                                             "CRIT_DISK_FLOOR_GIB": "0"}):
            of(device).served.clear()   # a load
            rows = self.plugin(directory=cache)
            table = rows.open(self.paths, 90, torch.uint8, device, resident=True)
            self.assertTrue(torch.equal(rows.lookup(self.ids(want)).cpu(), self.table[want]))
            self.assertEqual(glob.glob(os.path.join(cache, "encoded-tables", "rows-*")), [], "not during the load")
            of(device).served.set()   # its end
            table.parts[0]._joining[0].join(30)
            joined = glob.glob(os.path.join(cache, "encoded-tables", "rows-*.bin"))
            self.assertEqual(len(joined), 1)
            self.assertEqual(os.path.getsize(joined[0]), 1000 * 90)
            rows.close()
            written = os.stat(joined[0]).st_mtime_ns
            again = self.plugin(directory=cache)
            table = again.open(self.paths, 90, torch.uint8, device, resident=True)
            self.assertTrue(torch.equal(again.lookup(self.ids(want)).cpu(), self.table[want]))
            self.assertEqual(table.parts[0]._mapping.path, joined[0], "the table is the joined file's pages")
            self.assertEqual(os.stat(joined[0]).st_mtime_ns, written, "reopened, not written again")
            again.close()

    def test_a_resident_table_is_read_from_any_address_of_its_file(self):
        # A checkpoint file's rows start wherever its header ends: rows off a 16-byte address are gathered from the one
        # below it, and are the same rows, the file's last included (nothing past the file's pages is mapped).
        torch, device = self.torch, self.device()
        if os.name == "nt" or torch.device(device).type != "cuda":
            self.skipTest("a resident table is registered host memory of a CUDA device")
        table = torch.randint(0, 256, (512, 64), dtype=torch.uint8)
        want = [0, 511, 7, 7, 300]
        for lead in (0, 2, 8, 24, 4090, 4096 * 9 - 512 * 64 % 4096):
            with self.subTest(lead=lead):
                path = os.path.join(self.folder.name, f"led-{lead}.bin")
                with open(path, "wb") as f:
                    f.write(b"\1" * lead + table.numpy().tobytes())
                rows = self.plugin()
                rows.open({"paths": [path], "offsets": [lead], "rows": [512]}, 64, torch.uint8, device, resident=True)
                got = rows.lookup(self.ids(want))
                self.assertTrue(got.is_contiguous() and torch.equal(got.cpu(), table[want]))
                rows.close()

    def test_prefetched_rows_come_from_the_cache_and_the_rest_are_read(self):
        torch, device = self.torch, self.device()
        for native in (True, False):
            with self.subTest(native=native):
                rows = self.plugin(native=native, prefetch_rows=64)
                rows.open(self.paths, 90, torch.uint8, device)
                rows.prefetch([10, 11, 12, 700])
                rows.device_rows.drain()
                self.assertEqual(rows.telemetry()["table_rows"]["prefetched"], 4)
                got = rows.lookup(self.ids([10, 700, 13, 11, 13])).cpu()
                self.assertTrue(torch.equal(got, self.table[[10, 700, 13, 11, 13]]))
                stats = rows.telemetry()["table_rows"]
                self.assertEqual((stats["hits"], stats["reads"] - 4), (3, 1))   # 13 read, once

    @unittest.skipIf(os.name == "nt", NO_HOST_MEMORY)
    def test_tables_are_handles_and_nvfp4_rows_decode_to_their_values(self):
        torch, device = self.torch, self.device()
        g = torch.Generator().manual_seed(8)
        codes = torch.randint(0, 256, (500, 16), dtype=torch.uint8, generator=g)      # 32 values a row
        scales = torch.randint(0, 0x7F, (500, 2), dtype=torch.uint8, generator=g)      # E4M3, no NaN
        e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

        def e4m3(byte):   # sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 subnormal
            sign = -1.0 if byte & 0x80 else 1.0
            exponent, mantissa = (byte >> 3) & 15, byte & 7
            return sign * (mantissa / 8 * 2.0 ** -6 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7))

        def row(r):
            out = []
            for k in range(32):
                nibble = (int(codes[r, k // 2]) >> (4 * (k % 2))) & 15
                value = e2m1[nibble & 7] * (-1.0 if nibble & 8 else 1.0)
                out.append(value * e4m3(int(scales[r, k // 16])) * 0.25)
            return out

        want = [3, 499, 0, 3]
        expected = torch.tensor([row(r) for r in want], dtype=torch.float32).bfloat16()
        paths = []
        for name, data in (("codes", codes), ("scales", scales)):
            path = os.path.join(self.folder.name, f"{name}.bin")
            with open(path, "wb") as f:
                f.write(data.numpy().tobytes())
            paths.append(path)
        rows = self.plugin(prefetch_rows=32)
        tokens = rows.store(self.table[:50].to(device))
        made = [rows.store(codes.to(device), format="nvfp4", scales=scales.to(device), scale=0.25),
                rows.open(codes, 32, torch.bfloat16, device, format="nvfp4", scales=scales, scale=0.25),
                rows.open(paths[0], 32, torch.bfloat16, device, format="nvfp4", scales=paths[1], scale=0.25)]
        for table in made:
            table.prefetch(want)
            got = table.lookup(self.ids(want)).cpu()
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)), table.mode)
        self.assertTrue(torch.equal(tokens.lookup(self.ids([4, 9])).cpu(), self.table[[4, 9]]))
        self.assertTrue(torch.equal(rows.lookup(self.ids([7])).cpu(), expected[:0].new_tensor([row(7)]).bfloat16()))
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            rows.open(codes, 24, torch.bfloat16, device, format="nvfp4", scales=scales)

    def test_gguf_rows_decode_to_their_stored_values(self):
        # A table a GGUF stores in a block format (an n-gram table IQ4_NL, token rows Q8_0): its rows gathered as
        # stored and decoded on lookup (gguf-rows' dequantize on CUDA, Core's decoders on the CPU) to Core's values.
        import numpy as np
        from crit_core.model.gguf_blocks import BLOCKS, TYPES, stored_values
        torch, device = self.torch, self.device()
        g = np.random.default_rng(11)
        for name, width in (("IQ4_NL", 160), ("Q8_0", 64), ("Q4_K", 256)):
            values, size = BLOCKS[TYPES[name]]
            raw = g.integers(0, 256, (300, width // values, size), dtype=np.uint8)
            scale = (g.uniform(1, 2, (300, width // values)) * 2.0 ** -8).astype(np.float16).view(np.uint8)
            raw[..., 0:2] = scale.reshape(300, -1, 2)
            if name == "Q4_K":
                raw[..., 2:4] = scale.reshape(300, -1, 2)
            raw = np.ascontiguousarray(raw.reshape(300, -1))
            expected = torch.from_numpy(stored_values(raw, TYPES[name], width)).bfloat16()
            path = os.path.join(self.folder.name, f"{name}.bin")
            with open(path, "wb") as f:
                f.write(raw.tobytes())
            rows = self.plugin(prefetch_rows=32)
            want = [3, 299, 0, 3, 150]
            for table in (rows.store(torch.from_numpy(raw).to(device), format="gguf:" + name),
                          rows.open(path, width, torch.bfloat16, device, format="gguf:" + name)):
                got = table.lookup(self.ids(want)).cpu()
                self.assertEqual(tuple(got.shape), (len(want), width))
                self.assertTrue(torch.equal(got.view(torch.int16), expected[want].view(torch.int16)), (name, table.mode))
                self.assertEqual(table.round_problems(), [] if device == "cuda" else table.round_problems())
        with self.assertRaisesRegex(ValueError, "gguf:<TYPE>|is one of"):
            rows.open(path, 64, torch.bfloat16, device, format="gguf:Q9_9")

    def test_fp8_rows_decode_to_their_codes_times_the_tables_scale(self):
        # A table stored as E4M3 codes with one multiplier (an NVFP4 checkpoint's hashed n-gram table): each value is
        # the code's E4M3 value times the scale, rounded once to the rows' dtype, from the device and from files.
        torch, device = self.torch, self.device()
        g = torch.Generator().manual_seed(9)
        codes = torch.randint(0, 0x7F, (300, 24), dtype=torch.uint8, generator=g)
        codes[::2] |= 0x80                                             # negative values too
        scale = 0.0002050399780273   # a BF16 value, as the checkpoint stores it
        want = [0, 299, 17, 0]
        expected = (codes[want].view(torch.float8_e4m3fn).float() * scale).bfloat16()
        path = os.path.join(self.folder.name, "fp8.bin")
        with open(path, "wb") as f:
            f.write(codes.numpy().tobytes())
        rows = self.plugin(prefetch_rows=32)
        made = [rows.store(codes.view(torch.float8_e4m3fn).to(device), format="fp8", scale=scale),
                rows.open(path, 24, torch.bfloat16, device, format="fp8", scale=scale)]
        for table in made:
            got = table.lookup(self.ids(want)).cpu()
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)), table.mode)

    def test_a_lookup_captures_in_a_cuda_graph(self):
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        torch = self.torch
        for place in ("files", "host"):
            with self.subTest(place=place):
                if place in HOST_PLACES and os.name == "nt":
                    self.skipTest(NO_HOST_MEMORY)
                rows = self.plugin(prefetch_rows=16)
                if place == "files":
                    rows.open(self.paths, 90, torch.uint8, "cuda")
                else:
                    rows.open(self.table, 90, torch.uint8, "cuda")
                ids = self.ids([1, 2, 3])
                rows.lookup(ids)                       # buffers of this size, outside the capture
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        out = rows.lookup(ids)
                        total = out.sum(1, dtype=torch.int64)
                for want in ([7, 300, 999], [0, 0, 512], [301, 302, 299]):
                    ids.copy_(torch.tensor(want))
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out.cpu(), self.table[want]))
                    self.assertEqual(total.tolist(), self.table[want].sum(1, dtype=torch.int64).tolist())

    def test_host_ids_reuse_a_buffer_set_only_after_its_last_lookup_ran(self):
        if self.device() != "cuda":
            self.skipTest("lookups on a stream")
        torch = self.torch
        for place in ("files", "host"):
            with self.subTest(place=place):
                if place in HOST_PLACES and os.name == "nt":
                    self.skipTest(NO_HOST_MEMORY)
                rows = self.plugin(ring=2)
                rows.open(self.paths if place == "files" else self.table, 90, torch.uint8, "cuda")
                wants = [[i, 999 - i, 300 + i] for i in range(7)]
                torch.cuda._sleep(100_000_000)   # the stream runs late: every lookup is queued behind this
                got = [rows.lookup(torch.tensor(want)).clone() for want in wants]   # host ids, more than the ring
                torch.cuda.synchronize()
                for want, out in zip(wants, got):
                    self.assertTrue(torch.equal(out.cpu(), self.table[want]), want)

    def test_lookups_of_every_length_share_buffer_sets_sized_by_powers_of_two(self):
        if self.device() != "cuda":
            self.skipTest("lookups on a stream")
        torch = self.torch
        rows = self.plugin(ring=2)
        part = rows.open(self.paths, 90, torch.uint8, "cuda").parts[0]
        for count in (70, 3, 128, 100, 65, 1, 129, 64):      # as a server's prompt lengths come: any order
            want = [(7 * i + count) % 1000 for i in range(count)]
            got = rows.lookup(torch.tensor(want))
            torch.cuda.synchronize()
            self.assertEqual(tuple(got.shape), (count, 90))
            self.assertTrue(torch.equal(got.cpu(), self.table[want]), count)
        self.assertEqual(sorted(part._sites), [64, 128, 256])       # three sets' sizes for eight lengths

    def test_a_failed_read_is_never_served_as_rows(self):
        torch, device = self.torch, self.device()
        rows = self.plugin(native=True, prefetch_rows=0)
        rows.open(self.paths, 90, torch.uint8, device)
        if rows.facts()["embeddings"]["reader"] != "native":
            self.skipTest("the native row reader did not build")
        os.truncate(self.paths[2], 90 * 100)   # rows 401 and on are gone after the open
        if device == "cuda":
            first = rows.lookup(self.ids([5, 900]))   # a host function cannot raise: it zero-fills and marks
            torch.cuda.synchronize()
            self.assertEqual(first.cpu().sum().item(), 0)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                rows.lookup(self.ids([5]))
            with self.assertRaisesRegex(RuntimeError, "failed"):
                rows.device_rows.drain()
            self.assertGreaterEqual(rows.telemetry()["table_rows"]["failures"], 1)
        else:   # on the host the gather raises where it fails
            with self.assertRaises(RuntimeError):
                rows.lookup(self.ids([5, 900]))
        self.assertEqual(rows.round_problems(), [])


@unittest.skipIf(os.name == "nt", "a joined file serves a CUDA device's table from registered pages: not on Windows")
class JoinedFileTests(PluginTestCase):
    """A resident table over several files that the host's cache holds no joined file of yet: its rows are read into
    memory of their own on a thread beside the load (their first use waits for it, and fails where the read failed),
    and the file is written from them once the load is over (the device serves), not during it; the next load maps
    the file. A table closed first leaves no file; a table closed while its rows are read waits for the read."""

    def setUp(self):
        import sys
        import threading
        import types
        import torch
        self.torch = torch
        self.module = sys.modules[type(self.assemble()["embeddings"].device_rows).__module__]
        self.table = torch.randint(0, 256, (1000, 90), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = []
        for i, (first, last) in enumerate(((0, 300), (300, 301), (301, 1000))):
            path = os.path.join(folder.name, f"rows-{i}.bin")
            with open(path, "wb") as f:
                f.write(b"h" * 8 + self.table[first:last].numpy().tobytes())
            self.files.append((path, 8, last - first))
        self.regions = {}

        def map_anonymous(nbytes):
            address = len(self.regions) + 1
            self.regions[address] = torch.zeros(nbytes, dtype=torch.uint8)
            return types.SimpleNamespace(address=address, close=lambda: None)
        memory = types.SimpleNamespace(map_anonymous=map_anonymous,
                                       host_tensor=lambda address, nbytes: self.regions[address][:nbytes])
        self.cache = os.path.join(folder.name, "cache")
        self.owner = types.SimpleNamespace(cache=self.cache, memory=memory, _need_memory=lambda: memory)
        self.served, self.mapped = threading.Event(), []
        from unittest import mock
        for patch in (mock.patch("crit_plugins.memory.of", lambda device: types.SimpleNamespace(served=self.served)),
                      mock.patch.object(self.module._Part, "_view", lambda part, nbytes, read_only: None),
                      mock.patch.object(self.module._Part, "_file_resident",
                                        lambda part, path, offset, rows: self.mapped.append(path) or True),
                      mock.patch.dict(os.environ, {"CRIT_PLUGIN_CACHE_LEDGER": os.path.join(folder.name, "ledger"),
                                                   "CRIT_DISK_FLOOR_GIB": "0"})):
            patch.start()
            self.addCleanup(patch.stop)

    def part(self):
        part = self.module._Part(self.owner, 90, self.torch.device("cuda"))
        part.from_resident(self.files)
        return part

    def written(self):
        return sorted(os.listdir(self.cache)) if os.path.isdir(self.cache) else []

    def test_the_rows_are_read_now_and_the_joined_file_written_once_the_load_is_over(self):
        part = self.part()
        self.assertEqual((part.mode, part.rows_count), ("mapped", 1000))
        self.assertIsNone(part.rows_u8)   # their first use: the read, on a thread beside the load, done (no view here)
        self.assertTrue(self.torch.equal(self.regions[1], self.table.view(-1)), "read into memory of its own")
        self.assertEqual(self.written(), [], "nothing written during the load")
        from unittest import mock
        with mock.patch.object(self.module, "uncache") as dropped:
            self.served.set()
            part._joining[0].join(10)
        if hasattr(os, "posix_fadvise"):
            self.assertTrue(dropped.called, "written past the page cache: the part holds its own copy")
        [name] = self.written()
        with open(os.path.join(self.cache, name), "rb") as f:
            self.assertEqual(f.read(), self.table.numpy().tobytes())
        part.close()
        self.part().close()   # the next load
        self.assertEqual(self.mapped, [os.path.join(self.cache, name)], "maps the joined file")
        self.assertEqual(len(self.regions), 1, "and reads nothing into memory")

    def test_a_read_that_fails_fails_the_rows_first_use_and_writes_no_file(self):
        from unittest import mock
        with mock.patch.object(self.module, "read_into", side_effect=OSError("the drive is gone")):
            part = self.part()
            with self.assertRaisesRegex(RuntimeError, "not read: the drive is gone"):
                part.rows_u8
            with self.assertRaisesRegex(RuntimeError, "not read"):   # every use after
                part.rows_u8
        self.served.set()
        part._joining[0].join(10)
        self.assertEqual(self.written(), [])
        part.close()

    def test_a_table_closed_while_its_rows_are_read_waits_for_the_read(self):
        from unittest import mock
        import threading
        go = threading.Event()

        def slow(spans, out, **_):
            go.wait(10)
        with mock.patch.object(self.module, "read_into", side_effect=slow):
            part = self.part()
            reading = part._reading.thread
            closing = threading.Thread(target=part.close)
            closing.start()
            closing.join(0.2)
            self.assertTrue(closing.is_alive(), "close waits for the read")
            go.set()
            closing.join(10)
            self.assertFalse(reading.is_alive() or closing.is_alive())

    def test_a_table_closed_before_the_load_is_over_leaves_no_file(self):
        part = self.part()
        thread = part._joining[0]
        part.close()
        self.assertFalse(thread.is_alive())
        self.served.set()
        self.assertEqual(self.written(), [])
