"""Fresh generic host contract fixtures; no native/device/model execution."""
from dataclasses import replace
import hashlib
import math
import os
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


class DescriptionExamples(unittest.TestCase):
    def test_worked_examples_run_against_the_supplied_code(self):
        store = Path(__file__).resolve().parents[1] / "inference" / "techniques"
        for description in sorted(store.glob("*/*/README.md")):
            with self.subTest(technique=description.parent.name):
                blocks = re.findall(r"^```python\n(.*?)^```$",
                                    description.read_text(encoding="utf-8"), re.M | re.S)
                self.assertEqual(len(blocks), 1, "one runnable mechanism example per entry")
                # The entry's code beside Core's Python package (crit_plugins), as an installed crit has it.
                core = str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python")
                path = os.pathsep.join(filter(None, [core, os.environ.get("PYTHONPATH")]))
                result = subprocess.run([sys.executable, "-B", "-c", blocks[0]],
                                        cwd=description.parent / "code", capture_output=True,
                                        text=True, timeout=20, env={**os.environ, "PYTHONPATH": path})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))   # crit_core and crit_plugins, which the code imports


def load(ident, name="implementation.py"):
    module_name = "crit_test_" + ident.replace("-", "_") + "_" + name.replace(".", "_")
    if module_name in sys.modules:
        return sys.modules[module_name]
    (folder,) = (ROOT / "inference" / "techniques").glob(f"*/{ident}")   # the technique, whatever its category
    spec = importlib.util.spec_from_file_location(module_name, folder / "code" / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


from e4m3_vectors import e4m3_magnitude, e4m3_scale_vectors  # noqa: E402


class Receipt:
    def __init__(self, done=False):
        self.finished = done

    def done(self):
        return self.finished


class LookupTableRowTests(unittest.TestCase):
    def table(self, folder, rows=16, row_bytes=8, offset=4, **options):
        m = load("lookup-table-rows", "table_rows.py")
        path = Path(folder) / "table.bin"
        path.write_bytes(b"H" * offset + b"".join(bytes([r]) * row_bytes for r in range(rows)))
        return m, m.RowTable(m.TableRegion(str(path), offset, rows, row_bytes), **options)

    def test_rows_come_back_in_request_order_and_duplicates_are_read_once(self):
        with tempfile.TemporaryDirectory() as folder:
            _, table = self.table(folder, workers=4)
            self.assertEqual(table.gather([3, 0, 3, 15]), [b"\x03" * 8, b"\x00" * 8, b"\x03" * 8, b"\x0f" * 8])
            self.assertEqual((table.reads, table.bytes_read, table.hits), (3, 24, 0))
            self.assertEqual(table.gather([]), [])
            with self.assertRaises(IndexError):
                table.gather([16])
            if hasattr(os, "posix_fadvise"):
                self.assertEqual(table.advice, "fadvise_random")
            table.close()

    def test_hot_rows_are_cached_least_recently_used_first_out(self):
        with tempfile.TemporaryDirectory() as folder:
            _, table = self.table(folder, workers=1, cache_rows=2)
            table.gather([1, 2])
            table.gather([1])          # row 1 is now the most recent
            table.gather([3])          # evicts row 2
            self.assertEqual((table.reads, table.hits), (3, 1))
            table.gather([1, 2])
            self.assertEqual((table.reads, table.hits), (4, 2))
            table.close()

    def test_a_short_file_and_short_reads_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            m, table = self.table(folder)
            table.close()
            with self.assertRaisesRegex(ValueError, "fewer bytes"):
                m.RowTable(m.TableRegion(str(Path(folder) / "table.bin"), 4, 17, 8))
            with self.assertRaises(ValueError):
                m.RowTable(m.TableRegion(str(Path(folder) / "table.bin"), 4, 16, 8), workers=0)
            _, table = self.table(folder, workers=1)
            # A row past the file's end (the file changed under the table) reads short.
            with self.assertRaisesRegex(OSError, "short read"):
                table._read(99)
            table.close()

    def test_prefetched_rows_arrive_per_token_and_queued_tokens_share_a_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            m, table = self.table(folder, workers=4)
            prefetch = m.RowPrefetch(table)
            tickets = [prefetch.start([t % 16, (t * 5) % 16, 15]) for t in range(10)]   # one per draft token
            for t, ticket in enumerate(tickets):
                self.assertEqual(prefetch.wait(ticket), [bytes([t % 16]) * 8, bytes([(t * 5) % 16]) * 8, b"\x0f" * 8])
                self.assertTrue(prefetch.ready(ticket))
            self.assertEqual(prefetch.requests, 10)
            self.assertLessEqual(prefetch.batches, 10)
            with self.assertRaises(KeyError):
                prefetch.wait(tickets[0])      # each ticket's rows are handed out once
            with self.assertRaises(IndexError):
                prefetch.start([16])
            prefetch.close()
            table.close()

    def test_a_failed_prefetch_raises_in_its_wait(self):
        with tempfile.TemporaryDirectory() as folder:
            m, table = self.table(folder, workers=1)
            table._read = lambda row: (_ for _ in ()).throw(OSError("disk gone"))
            prefetch = m.RowPrefetch(table)
            ticket = prefetch.start([1, 2])
            with self.assertRaisesRegex(OSError, "disk gone"):
                prefetch.wait(ticket)
            prefetch.close()
            table.close()


class TechniqueTests(unittest.TestCase):
    def test_artifact_extent_and_identity(self):
        m = load("artifact-loading")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.bin"
            path.write_bytes(b"abcd")
            region = m.TensorRegion("weights", 1, 2, (2,), "bytes", hashlib.sha256(b"bc").hexdigest())
            reader = m.ArtifactReader(path, [region])
            self.assertEqual(reader.read("weights"), b"bc")
            path.write_bytes(b"aXXd")
            with self.assertRaises(ValueError):
                reader.read("weights")
            with self.assertRaises(ValueError):
                m.ArtifactReader(path, [replace(region, nbytes=5)])
            with self.assertRaises(ValueError):
                m.ArtifactReader(path, [region, replace(region, name="alias")])

    def test_artifact_async_copy_keeps_both_endpoints_and_failure_owner(self):
        m = load("artifact-loading")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.bin"
            path.write_bytes(b"abc")
            reader = m.ArtifactReader(path, [m.TensorRegion("x", 0, 3, (3,), "bytes", hashlib.sha256(b"abc").hexdigest())])
            owner, receipt = object(), Receipt()
            result = reader.materialize("x", lambda n: owner, lambda a, b: receipt, lambda pair: None)
            self.assertIs(result.owner, owner)
            self.assertEqual(result.source_bytes, b"abc")
            self.assertIs(result.readiness, receipt)
            failed = []
            def fail(*_):
                raise RuntimeError("submitted then failed")
            with self.assertRaises(RuntimeError):
                reader.materialize("x", lambda n: owner, fail, failed.append)
            self.assertEqual(failed, [(owner, b"abc")])

    def test_quantized_signed_nibbles_odd_extent_and_projection(self):
        m = load("quantized-projections")
        weights = m.quantize([[-7, 7, 0]], group=3, bits=4)
        self.assertEqual(weights.codes, b"\x79\x00")
        self.assertEqual(m.dequantize(weights), ((-7, 7, 0),))
        self.assertEqual(m.project(weights, (1, 2, 3)), (7,))
        self.assertEqual(m.project(weights, (1, 2, 3), lambda w, a: ("backend",)), ("backend",))
        with self.assertRaises(ValueError):
            m.project(weights, (1,))

    def test_quantized_zero_groups_and_invalid_representation(self):
        m = load("quantized-projections")
        weights = m.quantize([[0, 0]], group=2)
        self.assertEqual(m.dequantize(weights), ((0, 0),))
        with self.assertRaises(ValueError):
            m.quantize([[float("nan"), 0]], group=2)
        with self.assertRaises(ValueError):
            replace(weights, codes=b"").validate()
        with self.assertRaises(ValueError):
            m.quantize([[1, 2, 3]], group=2)

    def test_external_scales_must_already_be_positive_represented_fp32(self):
        m = load("quantized-projections")
        for scale in (1e100, 1e-100, float('nan'), float('inf'), 0, -1, True, '1', 0.1):
            with self.subTest(scale=scale):
                weights = m.QuantizedRows(1, 1, 1, 8, b'\x01', (scale,))
                calls = []
                with self.assertRaisesRegex(ValueError, 'FP32'):
                    m.project(weights, (1,), lambda *args: calls.append(args))
                self.assertFalse(calls)
        for scale in (2 ** -149, (2 - 2 ** -23) * 2 ** 127, m.represented_scale(0.1)):
            weights = m.QuantizedRows(1, 1, 1, 8, b'\x01', (scale,))
            self.assertEqual(m.dequantize(weights), ((scale,),))
        self.assertEqual(m.quantize([[0.7]], group=1, bits=4).scales,
                         (m.represented_scale(0.7 / 7),))

    def test_attention_accepts_only_committed_prefix(self):
        m = load("attention-state")
        state = m.KVState(3, 2, 1)
        state.stage((1, 0), (2,))
        state.stage((0, 1), (10,))
        self.assertEqual(state.attend((0, 0), include_pending=True), (6,))
        state.commit(1)
        self.assertEqual(state.attend((0, 0)), (2,))
        self.assertEqual(state.pending, [])
        state.stage((1, 1), (8,))
        state.rollback()
        self.assertEqual(len(state.committed), 1)

    def test_attention_capacity_geometry_and_invalid_commit(self):
        m = load("attention-state")
        state = m.KVState(1, 1, 1)
        with self.assertRaises(ValueError):
            state.attend((1,))
        state.stage((1,), (2,))
        with self.assertRaises(ValueError):
            state.stage((2,), (3,))
        with self.assertRaises(ValueError):
            state.commit(2)
        self.assertEqual(len(state.pending), 1)

    def test_checkpoint_empty_payload_exact_bytes_and_longest_prefix(self):
        m = load("checkpoint-storage")
        with tempfile.TemporaryDirectory() as d:
            store = m.CheckpointStore(d, "state-v1", "opaque-v1")
            path = store.put(b"a\0", b"")
            self.assertEqual(store.exact(b"a\0").payload, b"")
            self.assertEqual(store.put(b"a\0", b""), path)
            store.put(b"a\0b", b"encoded")
            self.assertEqual(store.longest_prefix(b"a\0bc"), m.Checkpoint(b"a\0b", b"encoded"))
            self.assertIsNone(store.longest_prefix(b"other"))
            with self.assertRaises(ValueError):
                store.put(b"a\0", b"different state")

    def test_checkpoint_corruption_compatibility_and_capacity(self):
        m = load("checkpoint-storage")
        with tempfile.TemporaryDirectory() as d:
            store = m.CheckpointStore(d, "state-v1", "opaque-v1")
            path = store.put(b"a", b"payload")
            with self.assertRaises(ValueError):
                m.CheckpointStore(d, "state-v2", "opaque-v1").longest_prefix(b"a")
            data = path.read_bytes()
            path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaises(ValueError):
                store.exact(b"a")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                m.CheckpointStore(d, "state", "codec", max_bytes=60).put(b"a", b"b")
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_speculative_prefix_correction_bonus_stop_and_budget(self):
        m = load("mtp-decode")
        plan = m.verify((1, 2, 3), (1, 9, 4, 5), 4)
        self.assertEqual(plan, m.CommitPlan((1, 9), 1, 9))
        self.assertEqual(m.verify((1, 2), (1, 2, 3), 3).tokens, (1, 2, 3))
        self.assertEqual(m.verify((1, 2), (1, 2, 3), 1).tokens, (1,))
        self.assertEqual(m.verify((1, 2), (1, 2, 3), 3, stop_tokens={1}).tokens, (1,))
        self.assertEqual(m.verify((), (4,), 0).tokens, ())
        with self.assertRaises(ValueError):
            m.verify((1,), (1,), 2)

    def test_speculative_commit_updates_only_accepted_output(self):
        m = load("mtp-decode")
        plan = m.verify((1, 2), (1, 7, 8), 3)
        applied = []
        self.assertEqual(m.commit(plan, lambda tokens, accepted: applied.append((tokens, accepted))), (1, 7))
        self.assertEqual(applied, [((1, 7), 1)])

class ChunkedPrefillTests(unittest.TestCase):
    def test_two_pass_chunks_equal_the_token_by_token_recurrence(self):
        import random
        code = ROOT / "inference" / "techniques" / "recurrence" / "recurrent-state-recovery" / "code"
        sys.path.insert(0, str(code))
        try:
            m = load("recurrent-state-recovery", "chunked_prefill.py")
            rng = random.Random(5)
            for normalize in (True, False):
                geometry = m.Geometry(keys=5, values=3, normalize_keys=normalize, normalize_queries=normalize,
                                      query_scale=0.7)
                steps = [m.Step(tuple(rng.gauss(0, 1) for _ in range(5)), tuple(rng.gauss(0, 0.6) for _ in range(5)),
                                tuple(rng.gauss(0, 1) for _ in range(3)), -abs(rng.gauss(0, 0.3)), rng.uniform(0.05, 0.95))
                         for _ in range(13)]
                start = tuple(rng.gauss(0, 0.4) for _ in range(15))
                direct = m.sequential(start, steps, geometry)
                for chunk in (1, 4, 5, 13, 32):  # partial last chunks and a chunk longer than the prompt
                    self.assertLess(m.max_difference(direct, m.two_pass(start, steps, geometry, chunk)), 1e-11, chunk)
            with self.assertRaises(ValueError):
                m.two_pass(start, steps, geometry, 0)
        finally:
            sys.path.remove(str(code))


class Nvfp4CodecTests(unittest.TestCase):
    def test_codes_scales_ties_and_packing(self):
        m = load("quantized-projections", "nvfp4.py")
        self.assertEqual([m.e2m1_value(c) for c in range(8)], [0, .5, 1, 1.5, 2, 3, 4, 6])
        self.assertEqual(m.e2m1_value(15), -6)
        self.assertEqual((m.e4m3_value(0x7E), m.e4m3_value(0x38), m.e4m3_value(0x01)), (448, 1, 2 ** -9))
        self.assertTrue(math.isnan(m.e4m3_value(0x7F)))
        self.assertEqual([m.e4m3_encode(m.e4m3_value(b)) for b in range(0x7F)], list(range(0x7F)))
        self.assertEqual((m.e4m3_encode(1000), m.e4m3_encode(1.0625), m.e4m3_encode(1.1875)), (0x7E, 0x38, 0x3A))
        ties = {0.25: 0, 0.75: 2, 1.25: 2, 1.75: 4, 2.5: 4, 3.5: 6, 5.0: 6, 7.0: 7, -0.25: 0, -5.0: 14, 0.3: 1}
        self.assertEqual({x: m.e2m1_encode(x) for x in ties}, ties)
        self.assertEqual(m.unpack(m.pack([1, 2, 15, 0]), 4), [1, 2, 15, 0])
        self.assertEqual(m.pack([1, 2]), bytes([0x21]))
        for bad in (lambda: m.e2m1_value(16), lambda: m.e2m1_encode(math.nan), lambda: m.quantize_row([1.0] * 15, 1.0),
                    lambda: m.Matrix(1, 16, b"\0" * 8, b"\0", 0.0), lambda: m.Matrix(1, 16, b"\0" * 7, b"\0", 1.0)):
            with self.assertRaises(ValueError):
                bad()

    def test_scale_encoder_vectors_and_every_scale_byte(self):
        m = load("quantized-projections", "nvfp4.py")
        for bits, code in e4m3_scale_vectors():
            x = __import__("struct").unpack("<f", bits.to_bytes(4, "little"))[0]
            self.assertEqual(m.e4m3_encode(x), code, f"{bits:#010x} ({x})")
        # Every byte a checkpoint can hold decodes to its fields' value: bit 7 the sign, 0x7F and 0xFF NaN.
        for b in range(0x80):
            low, high = m.e4m3_value(b), m.e4m3_value(b | 0x80)
            if b == 0x7F:
                self.assertTrue(math.isnan(low) and math.isnan(high))
            else:
                self.assertEqual(low, e4m3_magnitude(b), hex(b))
                self.assertEqual((high, math.copysign(1.0, high)), (-low, -1.0))

    def test_four_over_six_never_raises_block_error(self):
        m = load("quantized-projections", "nvfp4.py")
        rng = __import__("random").Random(9)
        dense = [[rng.gauss(0, 1) * (1 + 3 * (k % 16 == 0)) for k in range(256)] for _ in range(8)]
        g = m.global_scale([v for row in dense for v in row])
        chosen = total6 = total = 0
        for row in dense:
            six, s6 = m.quantize_row(row, g)
            fos, s4 = m.quantize_row(row, g, four_over_six=True)
            a, b = m.dequantize_row(six, s6, g), m.dequantize_row(fos, s4, g)
            for i in range(0, len(row), 16):
                e6 = sum((x - y) ** 2 for x, y in zip(row[i:i + 16], a[i:i + 16]))
                e = sum((x - y) ** 2 for x, y in zip(row[i:i + 16], b[i:i + 16]))
                self.assertLessEqual(e, e6 * (1 + 1e-9) + 1e-30)   # per block: never worse than amax / 6
                total6, total = total6 + e6, total + e
            chosen += sum(x != y for x, y in zip(s6, s4))
        self.assertGreater(chosen, 0)
        self.assertLess(total, total6)
        self.assertEqual(m.Matrix.quantize(dense, four_over_six=True).scales,
                         bytes(b for row in dense for b in m.quantize_row(row, g, four_over_six=True)[1]))

    def test_quantization_error_and_batched_projection(self):
        m = load("quantized-projections", "nvfp4.py")
        rng = __import__("random").Random(4)
        dense = [[rng.gauss(0, 1) for _ in range(32)] for _ in range(3)]
        dense[1][:16] = [0.0] * 16
        w = m.Matrix.quantize(dense)
        for n, row in enumerate(dense):
            decoded = w.row(n)
            for b in range(0, 32, 16):
                amax = max(abs(v) for v in row[b:b + 16]) or 1
                self.assertLessEqual(max(abs(a - c) for a, c in zip(row[b:b + 16], decoded[b:b + 16])) / amax, 0.25)
        self.assertEqual(w.row(1)[:16], [0.0] * 16)
        tokens = [[rng.gauss(0, 1) for _ in range(32)] for _ in range(2)]
        y = m.project(w, tokens)
        for t, x in enumerate(tokens):
            for n in range(3):
                self.assertAlmostEqual(y[t][n], math.fsum(a * b for a, b in zip(w.row(n), x)), places=9)
        with self.assertRaises(ValueError):
            m.project(w, [[0.0] * 31])


class ExpertsReferenceTests(unittest.TestCase):
    def test_the_cpu_reference_decodes_sorts_and_combines(self):
        import struct
        m = load("experts-reference", "reference.py")
        self.assertEqual((m.e4m3(0x38), m.e4m3(0x01), m.e4m3(0xB8)), (1.0, 2.0 ** -9, -1.0))
        self.assertTrue(math.isnan(m.e4m3(0x7F)))
        self.assertEqual(m.decode_matrix("bf16", bytes([0x80, 0x3F, 0x00, 0xC0]), None, 1, 2), [[1.0, -2.0]])
        self.assertEqual(m.decode_matrix("fp8_e4m3_row", bytes([0x38, 0x40]), struct.pack("<f", 0.5), 1, 2), [[0.5, 1.0]])
        nv = m.decode_matrix("nvfp4", bytes([0x2A] + [0] * 7), bytes([0x40]), 1, 16, post=0.5)
        self.assertEqual(nv[0][:2], [-1.0, 1.0])   # E2M1 1.0 and -1.0, times scale 2, times post 0.5
        mx = m.decode_matrix("mxfp4", bytes([0x07] + [0] * 15), bytes([126]), 1, 32)            # code 7 = 6, scale 2^-1
        self.assertEqual(mx[0][0], 3.0)
        self.assertEqual(m.route_order([[2, 0], [0, -1], [2, 5]], 3), [1, 2, 0, 4])
        # one token, two experts: identity gate rows, so act = silu(x) * x per element
        gu = {0: [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], 1: [[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]]}
        dn = {0: [[1.0, 0.0], [0.0, 1.0]], 1: [[1.0, 1.0], [0.0, 0.0]]}
        out = m.moe_block([[1.0, -1.0]], [[0, 1]], [[0.25, 0.75]], gu.get, dn.get, 2)
        a0 = [m.silu(1.0) * 1.0, m.silu(-1.0) * -1.0]
        a1 = [m.silu(2.0) * 1.0, m.silu(-2.0) * -1.0]
        want = [0.25 * a0[0] + 0.75 * (a1[0] + a1[1]), 0.25 * a0[1]]
        for got, exp in zip(out[0], want):
            self.assertAlmostEqual(got, exp, places=12)
        with self.assertRaises(ValueError):
            m.decode_matrix("int3", b"", None, 1, 1)


class TokenSamplingTests(unittest.TestCase):
    def test_greedy_nucleus_and_cores_draws(self):
        m = load("token-sampling", "sampling.py")
        # Core's Philox4x32-10 known answers (inference/core/src/sampling/README.md).
        self.assertEqual(m.philox4x32(0, 0, 0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8))
        self.assertEqual(m.uniform(0, 0), 0xcc4fd1abc2d38 * 2.0 ** -53)
        top = (1 << 64) - 1
        self.assertEqual(m.philox4x32(top, top, 0xffffffff, 0xffffffff), (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd))
        self.assertEqual(m.uniform(top, top, 0xffffffff), m.uniform(top, top, 0xffffffff))
        row = [2.0, 1.0, 2.0, -1.0, 0.5]
        self.assertEqual(m.select(row), 0)
        self.assertEqual(m.select(row, 0.7, top_k=1, seed=5), 0)
        self.assertEqual(m.select(row, 0.7, top_p=1e-9, seed=5), 0)
        pool = m.nucleus(row, 0.7, top_p=0.9)
        self.assertEqual([t for t, _ in pool], [0, 2, 1])
        self.assertAlmostEqual(math.fsum(p for _, p in pool), 1.0)
        self.assertEqual(len(m.nucleus(row, 1.0, top_k=2)), 2)
        # Core's rules draw these for seed 1 at positions 0..7 (temperature 0.7, top_p 0.9).
        draws = [m.select(row, 0.7, 0.9, 0, seed=1, position=c) for c in range(8)]
        self.assertEqual(draws, [2, 2, 0, 2, 0, 0, 0, 2])
        self.assertNotEqual(draws, [m.select(row, 0.7, 0.9, 0, seed=1, position=c, stream=1) for c in range(8)])
        u = [m.uniform(7, c) for c in range(2000)]
        self.assertTrue(all(0.0 <= x < 1.0 for x in u))
        self.assertAlmostEqual(sum(u) / len(u), 0.5, delta=0.03)
        for bad in (lambda: m.select([]), lambda: m.nucleus(row, 0.0), lambda: m.nucleus(row, 1.0, top_p=1.5),
                    lambda: m.select([float("nan")]), lambda: m.uniform(-1, 0), lambda: m.uniform(0, 0, 1 << 32)):
            with self.assertRaises(ValueError):
                bad()


if __name__ == "__main__":
    unittest.main()
