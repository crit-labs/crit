"""Fresh generic host contract fixtures; no native/device/model execution."""
from concurrent.futures import Future
from dataclasses import replace
import hashlib
import json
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


class ExpertExecutionTests(unittest.TestCase):
    """Adversarial metadata/ownership fixtures; Future settlement is simulated."""
    def bundle(self, capacity=1, components=None):
        m = load("expert-residency")
        if components is None:
            components = (m.BundleComponent("expand", "packed-a", 3),
                          m.BundleComponent("contract", "packed-b", 5))
        return m, m.BundleDirectory(capacity, components, (object(),))

    def key(self, expert=1):
        return load("expert-residency").ExpertKey("weights-r1", 0, expert, "bundle-layout-r1")

    def enqueue(self, directory, ticket, receipt=None):
        m = load("expert-residency")
        receipt = Future() if receipt is None else receipt
        for component in directory.components:
            directory.submit(ticket, component, object(), lambda t, c, o:
                m.BundleReceipt(t, c.name, c.encoding, c.nbytes, receipt))
        return receipt

    def populate(self, directory, expert=1):
        ticket = directory.begin_upload(self.key(expert))
        receipt = self.enqueue(directory, ticket)
        receipt.set_result(None)
        directory.publish(ticket)
        return ticket

    def test_bundle_missing_or_pending_component_is_never_visible(self):
        m, directory = self.bundle()
        ticket = directory.begin_upload(self.key())
        first = Future()
        directory.submit(ticket, "expand", object(), lambda t, c, o:
            m.BundleReceipt(t, c.name, c.encoding, c.nbytes, first))
        first.set_result(None)
        with self.assertRaises(ValueError):
            directory.publish(ticket)
        self.assertEqual(directory.ready_slots(), {})
        self.assertIsNone(directory.acquire(self.key()))
        second = Future()
        directory.submit(ticket, "contract", object(), lambda t, c, o:
            m.BundleReceipt(t, c.name, c.encoding, c.nbytes, second))
        with self.assertRaises(ValueError):
            directory.publish(ticket)
        second.set_result(None)
        directory.publish(ticket)
        self.assertEqual(directory.ready_slots()[self.key()], (ticket.slot, ticket.generation))
        self.assertEqual(directory.slots[ticket.slot].copies, {})

    def test_bundle_overwrite_invalidates_old_content_and_failed_copy_stays_empty(self):
        m, directory = self.bundle()
        old = self.populate(directory)
        ticket = directory.begin_upload(self.key(2))
        self.assertIsNone(directory.acquire(self.key()))
        good, bad = Future(), Future()
        for name, future in (("expand", good), ("contract", bad)):
            directory.submit(ticket, name, object(), lambda t, c, o, f=future:
                m.BundleReceipt(t, c.name, c.encoding, c.nbytes, f))
        bad.set_exception(RuntimeError("copy failed"))
        with self.assertRaises(ValueError):
            directory.publish(ticket)
        self.assertEqual(len(directory.slots[0].copies), 2)
        good.set_result(None)
        with self.assertRaises(RuntimeError):
            directory.publish(ticket)
        self.assertEqual(directory.ready_slots(), {})
        self.assertGreater(ticket.generation, old.generation)
        with self.assertRaises(ValueError):
            directory.publish(old)

    def test_bundle_leases_protect_all_route_hits_before_miss_selection(self):
        m, directory = self.bundle(capacity=2)
        self.populate(directory, 1)
        self.populate(directory, 2)
        first, second = directory.acquire(self.key(1)), directory.acquire(self.key(2))
        with self.assertRaises(ValueError):
            directory.begin_upload(self.key(3))
        read = Future()
        with self.assertRaises(ValueError):
            directory.settle(first, read)
        with self.assertRaises(ValueError):
            directory.close()
        read.set_result(None)
        directory.settle(first, read)
        ticket = directory.begin_upload(self.key(3))
        self.assertEqual(ticket.slot, first.slot)
        self.assertEqual(directory.ready_slots()[self.key(2)][0], second.slot)
        with self.assertRaises(ValueError):
            directory.settle(first, read)
        with self.assertRaises(ValueError):
            directory.settle(replace(second), read)

    def test_bundle_rejects_duplicate_unknown_and_foreign_submission_before_enqueue(self):
        m, directory = self.bundle()
        _, other = self.bundle()
        ticket, foreign = directory.begin_upload(self.key()), other.begin_upload(self.key())
        calls = []
        def enqueue(t, c, o):
            calls.append(c.name)
            return m.BundleReceipt(t, c.name, c.encoding, c.nbytes, Future())
        for bad_ticket, component in ((foreign, "expand"), (ticket, "missing")):
            with self.assertRaises(ValueError):
                directory.submit(bad_ticket, component, object(), enqueue)
        self.assertEqual(calls, [])
        directory.submit(ticket, "expand", object(), enqueue)
        with self.assertRaises(ValueError):
            directory.submit(ticket, "expand", object(), enqueue)
        self.assertEqual(calls, ["expand"])
        with self.assertRaises(ValueError):
            directory.begin_upload(self.key())

    def test_bundle_failed_enqueue_keeps_sources_until_explicit_quiescence(self):
        _, directory = self.bundle()
        ticket, source = directory.begin_upload(self.key()), object()
        def partial(*_):
            raise RuntimeError("work submitted without a receipt")
        with self.assertRaises(RuntimeError):
            directory.submit(ticket, "expand", source, partial)
        self.assertIs(directory.slots[0].copies["expand"].source_owner, source)
        for quiesce in (None, lambda owners, receipts: False):
            with self.assertRaises(ValueError):
                directory.abort(ticket, quiesce)
        self.assertTrue(directory.backing_owners)
        observed = []
        directory.abort(ticket, lambda owners, receipts: observed.append((owners, receipts)) or True)
        self.assertIn(source, observed[0][0])
        self.assertEqual(directory.ready_slots(), {})
        directory.close()

    def test_bundle_prior_event_receipt_and_wrong_representation_cannot_publish(self):
        m = load("expert-residency")
        for fault in ("old_ticket", "encoding", "extent"):
            _, directory = self.bundle()
            previous = self.populate(directory)
            ticket = directory.begin_upload(self.key(2))
            settled = Future()
            settled.set_result(None)
            def wrong(t, c, o):
                receipt = m.BundleReceipt(t, c.name, c.encoding, c.nbytes, settled)
                return replace(receipt, **{"old_ticket": {"ticket": previous},
                    "encoding": {"encoding": "different-layout"}, "extent": {"nbytes": c.nbytes + 1}}[fault])
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                directory.submit(ticket, "expand", object(), wrong)
            with self.assertRaises(ValueError):
                directory.publish(ticket)
            with self.assertRaises(ValueError):
                directory.abort(ticket)
            directory.abort(ticket, lambda owners, receipts: True)

    def test_bundle_incomplete_abort_waits_for_known_copies(self):
        m, directory = self.bundle()
        ticket, future = directory.begin_upload(self.key()), Future()
        directory.submit(ticket, "expand", object(), lambda t, c, o:
            m.BundleReceipt(t, c.name, c.encoding, c.nbytes, future))
        with self.assertRaises(ValueError):
            directory.abort(ticket, lambda owners, receipts: True)
        future.set_result(None)
        directory.abort(ticket)
        with self.assertRaises(ValueError):
            directory.abort(ticket)

    def test_bundle_components_are_explicit_and_immutable(self):
        m = load("expert-residency")
        components = (m.BundleComponent("fused", "packed-fused", 7),
                      m.BundleComponent("bias", "float32", 4))
        _, directory = self.bundle(components=components)
        self.populate(directory)
        with self.assertRaises(TypeError):
            directory.components["extra"] = components[0]
        for bad in ((), components + (components[0],), (replace(components[0], nbytes=True),)):
            with self.assertRaises(ValueError):
                self.bundle(components=bad)

    def test_mixed_sources_keep_occurrences_and_exact_fallback_when_scratch_is_full(self):
        m = load("heterogeneous-expert-dispatch")
        routes = (m.Route(7, 1, .5), m.Route(3, 2, .25), m.Route(9, 2, .75), m.Route(4, 3, 1))
        plan = m.mixed_source_plan(routes, {1: m.ReadySlot(0, 8)}, 2, (1,))
        self.assertEqual([r.route.position for r in plan.routes], [7, 3, 9, 4])
        self.assertEqual([r.source for r in plan.routes], ["cache", "scratch", "scratch", "stock"])
        self.assertEqual(plan.demands, ((2, 1),))
        self.assertEqual(plan.routes[-1].index, 3)
        self.assertEqual(plan.routes[0].generation, 8)
        stock = m.mixed_source_plan(routes, {}, 0)
        self.assertEqual([r.index for r in stock.routes], [1, 2, 2, 3])

    def test_mixed_sources_reject_aliases_invalid_routes_and_fabricated_demand(self):
        m = load("heterogeneous-expert-dispatch")
        routes = (m.Route(0, 1, 1), m.Route(1, 2, 1))
        invalid = (({1: m.ReadySlot(0, 1), 2: m.ReadySlot(0, 2)}, ()),
                   ({1: m.ReadySlot(0, 1)}, (0,)), ({}, (1, 1)),
                   ({1: m.ReadySlot(0, 0)}, ()))
        for ready, scratch in invalid:
            with self.assertRaises(ValueError):
                m.mixed_source_plan(routes, ready, 2, scratch)
        for bad in ((), (routes[0], routes[0]), (replace(routes[0], weight=float("nan")),)):
            with self.assertRaises(ValueError):
                m.mixed_source_plan(bad, {}, 0)
        plan = m.mixed_source_plan(routes, {}, 2, (0, 1))
        with self.assertRaises(ValueError):
            replace(plan, demands=((1, 1), (2, 0))).validate()
        with self.assertRaises(ValueError):
            replace(plan, routes=(plan.routes[0], replace(plan.routes[1], index=0))).validate()

    def test_mixed_projection_quantizes_and_submits_once_with_weighted_occurrences(self):
        m = load("heterogeneous-expert-dispatch")
        routes = (m.Route(0, 1, .5), m.Route(1, 2, 2), m.Route(2, 1, .25))
        plan = m.mixed_source_plan(routes, {1: m.ReadySlot(0, 1)}, 1)
        calls = []
        def quantize(rows):
            calls.append("quantize")
            return tuple(rows)
        def project(encoded, p):
            calls.append("project")
            cache, stock = {0: (2, 3)}, {2: (4, 5)}
            return tuple((r.route.position, r.route.weight * sum(a*b for a, b in
                zip(encoded, (cache if r.source == "cache" else stock)[r.index]))) for r in p.routes)
        self.assertEqual(m.execute_mixed(plan, (1, 2), quantize, project), ((0, 4), (1, 28), (2, 2)))
        self.assertEqual(calls, ["quantize", "project"])

    def test_graph_read_of_a_bundle_blocks_replacement_until_settled(self):
        _, directory = self.bundle()
        ticket = self.populate(directory)
        use = directory.acquire(self.key())
        read = Future()  # A captured graph's replay receipt over the cached bundle.
        with self.assertRaises(ValueError):
            directory.begin_upload(self.key(2))
        read.set_result(None)
        directory.settle(use, read)
        next_ticket = directory.begin_upload(self.key(2))
        self.assertGreater(next_ticket.generation, ticket.generation)

    def test_failed_file_upload_keeps_staging_after_read_quiescence(self):
        m = load("ssd-expert-materialization")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.bin"
            path.write_bytes(b"payload")
            source = m.FileExpertSource(path, {1: m.ExpertRegion(0, 7, "packed", hashlib.sha256(b"payload").hexdigest())})
            observed = []
            def upload(encoding, data):
                observed.append(data)
                raise RuntimeError("submitted copy then failed")
            with self.assertRaises(RuntimeError):
                source.materialize(1, upload)
            source.quiesce()  # drains reads, not upload consumers
            self.assertIs(source.failed_uploads[0][0], observed[0])
            self.assertIs(source.failed_uploads[0][1], upload)
            with self.assertRaises(ValueError):
                source.recover_uploads(lambda retained: False)
            self.assertEqual(len(source.failed_uploads), 1)
            source.recover_uploads(lambda retained: True)
            self.assertEqual(source.failed_uploads, [])

class TechniqueTests(unittest.TestCase):
    def test_static_residency_accounts_fixed_state_aliases_and_headroom(self):
        m = load("heterogeneous-expert-dispatch")
        groups = [m.ResidencyGroup("early", 7), m.ResidencyGroup("late", 5)]
        plans = m.prefix_residency_plans(groups, 12, 4, 3)
        self.assertEqual(plans[0].host_keys, ("early",))
        self.assertEqual(plans[0].device_keys, ("late",))
        self.assertEqual(plans[0].device_bytes + plans[0].headroom_bytes, 12)
        expanded = [m.ResidencyGroup("early", 7), m.ResidencyGroup("late", 6)]
        self.assertEqual(m.prefix_residency_plans(expanded, 12, 4, 3)[0].host_keys,
                         ("early", "late"))
        with self.assertRaises(ValueError):
            m.prefix_residency_plans(groups, 6, 4, 3)
        with self.assertRaises(ValueError):
            m.prefix_residency_plans(groups + [groups[0]], 20, 0)
        with self.assertRaises(ValueError):
            m.prefix_residency_plans(groups, True, 0)
        self.assertEqual(m.prefix_residency_plans([], 0, 0)[0].device_bytes, 0)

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

    def test_expert_eviction_requires_unpinned_settled_owners(self):
        m = load("expert-residency")
        releases = []
        cache = m.ExpertCache(4, releases.append)
        a, b = m.ExpertKey("r1", 0, 0, "int4"), m.ExpertKey("r1", 0, 1, "int4")
        lease = cache.acquire(a, 4, lambda key, n: object())
        with self.assertRaises(ValueError):
            cache.acquire(b, 4, lambda key, n: object())
        receipt = Receipt()
        old_owner, old_generation = lease.owner, lease.generation
        lease.close(receipt)
        with self.assertRaises(ValueError):
            cache.acquire(b, 4, lambda key, n: object())
        receipt.finished = True
        new = cache.acquire(b, 4, lambda key, n: object())
        self.assertEqual(releases, [old_owner])
        self.assertGreater(new.generation, old_generation)
        self.assertEqual(cache.live, 4)

    def test_expert_identity_extent_and_release_failure(self):
        m = load("expert-residency")
        def fail(owner):
            raise RuntimeError("release not settled")
        cache = m.ExpertCache(4, fail)
        a = m.ExpertKey("r1", 0, 0, "int4")
        lease = cache.acquire(a, 4, lambda key, n: object())
        with self.assertRaises(ValueError):
            cache.acquire(a, 3, lambda key, n: object())
        lease.close()
        with self.assertRaises(RuntimeError):
            cache.acquire(replace(a, expert=1), 4, lambda key, n: object())
        self.assertIn(a, cache.entries)
        self.assertEqual(cache.live, 4)

    def test_route_occurrences_survive_host_device_partition(self):
        m = load("heterogeneous-expert-dispatch")
        routes = (m.Route(0, 7, .5), m.Route(1, 7, .5), m.Route(2, 8, 1))
        device, host = m.partition(routes, {7}, 1)
        self.assertEqual(tuple(r.position for r in device), (0,))
        self.assertEqual(tuple(r.position for r in host), (1, 2))
        self.assertEqual(m.combine(routes, [(2, (3,)), (0, (1,)), (1, (2,))]), (6,))
        with self.assertRaises(ValueError):
            m.combine(routes, [(0, (1,)), (0, (2,)), (2, (3,))])
        with self.assertRaises(ValueError):
            m.combine(routes, [(0, (1,))])

    def test_async_receipts_keep_sources_until_complete(self):
        m = load("async-expert-contributions")
        group = m.ContributionGroup((0, 1))
        a, b = Future(), Future()
        group.accept(0, a, object())
        group.accept(1, b, object())
        a.set_result((1, 2))
        with self.assertRaises(ValueError):
            group.settle()
        self.assertEqual(len(group.accepted), 2)
        b.set_result((3, 4))
        self.assertEqual(group.settle(), (4, 6))
        self.assertEqual(group.accepted, {})

    def test_async_failure_and_abort_preserve_unsettled_sources(self):
        m = load("async-expert-contributions")
        group = m.ContributionGroup((0, 1))
        a, b = Future(), Future()
        group.accept(0, a, object())
        group.accept(1, b, object())
        a.set_exception(RuntimeError("failed contribution"))
        with self.assertRaises(ValueError):
            group.abort(lambda receipts: None)
        self.assertEqual(len(group.accepted), 2)
        b.set_result((2,))
        with self.assertRaises(RuntimeError):
            group.settle()
        self.assertTrue(group.completed)
        self.assertEqual(group.accepted, {})

    def test_file_expert_demand_prefetch_upload_and_quiescence(self):
        m = load("ssd-expert-materialization")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.bin"
            path.write_bytes(b"abcd")
            source = m.FileExpertSource(path, {1: m.ExpertRegion(1, 2, "packed", hashlib.sha256(b"bc").hexdigest())})
            class Executor:
                def submit(self, function, key):
                    receipt = Future()
                    receipt.set_result(function(key))
                    return receipt
            source.prefetch(1, Executor())
            owner, receipt = object(), Receipt()
            result = source.materialize(1, lambda encoding, data: (owner, receipt))
            self.assertIs(result.owner, owner)
            self.assertEqual(result.encoded_source, b"bc")
            source.quiesce()
            with self.assertRaises(ValueError):
                source.read(1)

    def test_file_expert_checksum_and_pending_failure_are_not_success(self):
        m = load("ssd-expert-materialization")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.bin"
            path.write_bytes(b"abc")
            source = m.FileExpertSource(path, {1: m.ExpertRegion(0, 3, "packed", hashlib.sha256(b"abc").hexdigest())})
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                source.read(1)
            failed = Future()
            failed.set_exception(RuntimeError("read failed"))
            source.pending[1] = failed
            with self.assertRaises(RuntimeError):
                source.quiesce()
            self.assertTrue(source.closed)
            self.assertEqual(source.pending, {})

    def test_file_expert_host_tier_serves_rereads_and_device_evictions(self):
        m = load("ssd-expert-materialization")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.bin"
            path.write_bytes(b"aaaabbbbcccc")
            regions = {k: m.ExpertRegion(4 * i, 4, "packed", hashlib.sha256(v).hexdigest())
                       for i, (k, v) in enumerate(((1, b"aaaa"), (2, b"bbbb"), (3, b"cccc")))}
            tier = m.HostExpertTier(8)   # room for two experts
            source = m.FileExpertSource(path, regions, tier)
            self.assertEqual(source.read(1), b"aaaa")   # from the file, then held
            # The device cache evicts expert 3: its device copy is held instead of being reread later.
            self.assertTrue(source.retain(3, b"cccc"))
            with self.assertRaises(ValueError):
                source.retain(2, b"BBBB")   # only the exact encoded expert is held
            path.write_bytes(b"xxxxxxxxxxxx")   # the file can no longer serve them; the tier still does
            self.assertEqual((source.read(1), source.read(3)), (b"aaaa", b"cccc"))
            self.assertEqual((tier.stats["hits"], tier.held), (2, 8))
            with self.assertRaises(ValueError):
                source.read(2)
            self.assertFalse(m.FileExpertSource(path, regions).retain(3, b"cccc"))   # no tier, nothing held

    def test_host_tier_never_evicts_the_current_route_to_make_room(self):
        m = load("ssd-expert-materialization")
        tier = m.HostExpertTier(8)
        self.assertTrue(tier.admit(1, b"aaaa") and tier.admit(2, b"bbbb"))
        tier.get(1)   # 2 is now the least recently used
        self.assertTrue(tier.admit(3, b"cccc", protected={2}))   # 1 goes, though 2 is older
        self.assertEqual(list(tier.entries), [2, 3])
        self.assertFalse(tier.admit(4, b"dddd", protected={2, 3}))
        self.assertFalse(tier.admit(5, b"too large"))
        self.assertEqual((tier.stats["evicted"], tier.stats["refused"], tier.held), (1, 2, 8))
        with self.assertRaises(ValueError):
            m.HostExpertTier(0)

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


class DeviceExpertCacheTests(unittest.TestCase):
    def test_clock_pins_hits_and_uses_the_prefetch_pool(self):
        m = load("device-expert-cache", "device_cache.py")
        d = m.ClockDirectory(slots=4, groups=2, experts=8, pool_slots=2)
        first = d.plan(0, [1, 2, 3])
        self.assertEqual((first.hits, first.misses), (0, 3))
        self.assertEqual(first.fills, [("store", 1, 0), ("store", 2, 1), ("store", 3, 2)])
        self.assertEqual(d.prefetch(1, [5, 6]), [(13, 0), (14, 1)])
        self.assertEqual(d.prefetch(0, [1, 4]), [(4, 0)])  # resident expert 1 is not fetched nor given a slot
        p = d.plan(1, [5, 2])
        self.assertEqual(p.fills, [(("pool", 0), 13, 3), ("store", 10, 0)])
        # pool slots go to nonresident predictions in order: resident 5 and the repeat take none
        self.assertEqual(d.prefetch(1, [5, 3, 3, 4, 6]), [(11, 0), (12, 1)])
        self.assertEqual(d.pool_tags[1], [11, 12])
        again = d.plan(0, [1, 2])
        self.assertEqual((again.hits, again.misses), (1, 1))
        # hits are pinned before admissions: a plan never evicts its own experts
        for _ in range(50):
            q = d.plan(1, [0, 1, 2, 3])
            self.assertEqual(len(set(q.slots)), 4)
        self.assertGreater(m.simulate(m.ClockDirectory(8, 1, 12), [(0, [i % 6, (i + 1) % 6]) for i in range(40)]), 0.5)
        for bad in (lambda: d.plan(0, [1, 1]), lambda: d.plan(2, [0]), lambda: d.plan(0, [8]),
                    lambda: d.plan(0, list(range(5))), lambda: m.ClockDirectory(0, 1, 1)):
            with self.assertRaises(ValueError):
                bad()

    def test_admission_limits_bypass_misses_without_evicting(self):
        m = load("device-expert-cache", "device_cache.py")
        d = m.ClockDirectory(slots=8, groups=1, experts=16, admit_quota=1)
        p = d.plan(0, [1, 2, 3])
        self.assertEqual((p.misses, p.bypassed, p.slots), (3, 2, [0, "store", "store"]))
        self.assertEqual(p.fills, [("store", 1, 0)])
        self.assertEqual(d.plan(0, [1, 2]).hits, 1)  # the admitted miss is resident, the bypassed one is not
        table = [-1] * 33
        table[3] = 2
        t = m.ClockDirectory(slots=8, groups=1, experts=16, admit_by_misses=table)
        self.assertEqual(t.plan(0, [4, 5, 6]).slots, [0, 1, "store"])
        self.assertEqual(t.plan(0, [7]).slots, [2])  # one miss: no quota in the table, admitted
        s = m.ClockDirectory(slots=8, groups=1, experts=16, second_touch=True)
        self.assertEqual(s.plan(0, [1, 2]).slots, ["store", "store"])
        self.assertEqual(s.plan(0, [1, 3]).slots, [0, "store"])  # 1's second miss is admitted
        self.assertEqual(s.slot_key[:2], [1, None])
        with self.assertRaises(ValueError):
            m.ClockDirectory(8, 1, 16, admit_by_misses=[1, 2])

    def test_ranked_residency_swaps_at_boundaries_and_follows_a_topic_change(self):
        sys.path.insert(0, str(ROOT / "inference" / "techniques" / "experts" / "device-expert-cache" / "code"))
        m = load("device-expert-cache", "device_cache.py")
        r = load("device-expert-cache", "ranked_residency.py")
        policy = r.RankedPolicy(keys=16, slots=4, options=r.RankedOptions(period=2, max_swaps=1, burst_swaps=3))
        self.assertEqual([policy.boundary(w) for w in range(5)], [False, False, True, False, True])
        counts = [0] * 16
        for k, c in ((5, 9), (6, 9), (7, 4), (2, 1)):
            counts[k] = c
        # ties rank by key; empty slots are taken first; three of four top keys missing is a burst
        self.assertEqual(policy.decide(counts, [None, 3, None, None]), [(0, 5), (2, 6), (3, 7)])
        self.assertEqual(policy.bursts, 1)
        later = list(counts)
        later[3] = 30          # key 3 (resident) jumps; key 2 decays below the top
        self.assertEqual(policy.decide(later, [5, 3, 6, 7]), [])
        twin = r.RankedPolicy(keys=16, slots=4, options=r.RankedOptions(period=2, max_swaps=1, burst_swaps=3))
        self.assertEqual(twin.decide(counts, [None, 3, None, None]), [(0, 5), (2, 6), (3, 7)])  # counts alone decide
        # the directory: reserved slots are never victims, a commit maps the key, a key resident meanwhile is kept
        d = m.ClockDirectory(slots=3, groups=1, experts=8, count_routes=True)
        d.plan(0, [0, 1, 2])
        self.assertEqual(d.begin_swaps([(0, 5)]), [(5, 0)])
        self.assertEqual(d.slot_key[0], m.RESERVED)
        self.assertNotIn(0, d.key_slot)
        p = d.plan(0, [0, 6])       # 0 misses now; the clock must not evict the reserved slot
        self.assertNotIn(0, p.slots)
        self.assertEqual(d.slot_key[0], m.RESERVED)
        d.commit_swaps([(0, 5)])
        self.assertEqual((d.slot_key[0], d.key_slot[5]), (5, 0))
        self.assertEqual(d.route_counts[0], 2)
        e = m.ClockDirectory(slots=2, groups=1, experts=8, count_routes=True)
        e.begin_swaps([(0, 4)])
        e.plan(0, [4])              # admitted into slot 1 meanwhile
        e.commit_swaps([(0, 4)])
        self.assertEqual((e.slot_key[0], e.key_slot[4]), (None, 1))
        # the schedule: no admission on the step's path, the hit rate recovers after a topic change
        rng = __import__("random").Random(3)
        directory = m.ClockDirectory(slots=24, groups=2, experts=32, admit_quota=0, count_routes=True)
        schedule = r.RankedSchedule(r.RankedPolicy(64, 24, r.RankedOptions(max_swaps=8, burst_swaps=24)), directory)
        rates = []
        for w in range(60):
            topic = range(0, 12) if w < 30 else range(16, 28)
            h0, m0 = schedule.hits, schedule.misses
            schedule.run_window([(g, rng.sample(list(topic), 4)) for _ in range(2) for g in range(2)])
            rates.append((schedule.hits - h0) / ((schedule.hits - h0) + (schedule.misses - m0)))
        self.assertGreater(sum(rates[22:30]) / 8, 0.6)
        self.assertLess(rates[30], 0.2)
        self.assertGreater(sum(rates[52:60]) / 8, 0.6)
        with self.assertRaises(ValueError):
            r.RankedSchedule(policy, m.ClockDirectory(4, 1, 8))

    def test_preload_fills_first_slots_and_keeps_adapting(self):
        m = load("device-expert-cache", "device_cache.py")
        d = m.ClockDirectory(slots=4, groups=2, experts=8)
        self.assertEqual(d.preload([3, 3, 99, 9, 12, 1, 2]), [(3, 0), (9, 1), (12, 2), (1, 3)])
        self.assertEqual((d.hand, d.slot_ref), (0, [0, 0, 0, 0]))
        p = d.plan(1, [1, 5])  # key 9 hits; 13 misses and evicts the first unreferenced slot (3)
        self.assertEqual((p.hits, p.slots), (1, [1, 0]))
        self.assertNotIn(3, d.key_slot)

    def test_residency_profile_build_check_and_load(self):
        sys.path.insert(0, str(ROOT / "inference" / "techniques" / "experts" / "device-expert-cache" / "code"))
        m = load("device-expert-cache", "residency_profile.py")
        tuning = [(g, [0, 1, (i % 3) + 2]) for i in range(30) for g in (0, 1)]
        held = {"en": [(0, [0, 1, 4])] * 5, "de": [(1, [1, 0, 3])] * 5}
        profile = m.build_profile(tuning, 2, 8, 4, "general web text, en/de, 1M tokens", held)
        self.assertEqual(profile["keys"], [0, 1, 8, 9])
        for name in held:
            self.assertGreaterEqual(profile["held_out"][name]["profiled"], profile["held_out"][name]["cold"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            m.write_profile(path, profile)
            self.assertEqual(m.load_profile(path, 2, 8, 3), [0, 1, 8])
            with self.assertRaises(ValueError):
                m.load_profile(path, 2, 16, 4)
        for bad in (lambda: m.build_profile(tuning, 2, 8, 4, " ", held),
                    lambda: m.build_profile(tuning, 2, 8, 4, "corpus", {"en": held["en"]}),
                    lambda: m.build_profile([(0, [9])], 2, 8, 4, "corpus", held)):
            with self.assertRaises(ValueError):
                bad()

    def test_the_profile_corpus_fetches_pages_caches_and_states_its_revisions(self):
        sys.path.insert(0, str(ROOT / "inference" / "techniques" / "experts" / "device-expert-cache" / "code"))
        m = load("device-expert-cache", "corpus.py")
        manifest = m.load_manifest()
        self.assertGreaterEqual(len(manifest["held_out"]), 2)
        tuned = {(s["dataset"], s["config"], s["split"], s["offset"]) for s in manifest["tuning"]}
        self.assertFalse(tuned & {(s["dataset"], s["config"], s["split"], s["offset"]) for s in manifest["held_out"]})
        small = {**manifest, "max_chars": 5, "tuning": [dict(manifest["tuning"][0], rows=150)]}
        asked = []

        class Response:
            def __init__(self, value):
                self.value = value

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(self.value).encode("utf-8")

        def opener(url):
            asked.append(url)
            if url.startswith(m.DATASETS):
                return Response({"sha": "abcdef1234567890"})
            length = int(url.split("length=")[1].split("&")[0])
            return Response({"rows": [{"row": {"text": "0123456789"}}] * length})
        with tempfile.TemporaryDirectory() as folder:
            found = m.fetch(small, folder, open_url=opener)
            self.assertEqual((len(found["web-en"]["texts"]), found["web-en"]["texts"][0]), (150, "01234"))
            self.assertEqual(len(asked), 3)   # the revision, then pages of 100 and 50
            self.assertIn("length=50", asked[-1])
            m.fetch(small, folder, open_url=opener)
            self.assertEqual(len(asked), 3)   # cached
            self.assertIn("web-en HuggingFaceFW/fineweb-edu/default/train rows 0+150 @ abcdef123456",
                          m.describe(small, found))
        failures, waits = [503, 429], []

        def flaky(url):   # the rows API under load: a 503, then a 429, then the answer
            if failures:
                import urllib.error
                raise urllib.error.HTTPError(url, failures.pop(0), "busy", {}, None)
            return Response({"sha": "abc"})
        self.assertEqual(m._get(m.DATASETS + "x", flaky, sleep=waits.append), {"sha": "abc"})
        self.assertEqual(waits, [2, 4])
        with self.assertRaises(Exception):   # a 404 is not retried
            import urllib.error
            m._get("u", lambda url: (_ for _ in ()).throw(urllib.error.HTTPError(url, 404, "no", {}, None)),
                   sleep=waits.append)
        self.assertEqual(waits, [2, 4])
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "corpus.json"
            bad.write_text(json.dumps({**manifest, "held_out": manifest["held_out"][:1]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                m.load_manifest(bad)

    def test_the_expert_store_packs_one_bundle_per_key_and_is_reused(self):
        import struct
        sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))
        sys.path.insert(0, str(ROOT / "inference" / "techniques" / "experts" / "device-expert-cache" / "code"))
        from crit_core.model.safetensors import inspect_model
        m = load("device-expert-cache", "expert_store.py")

        def write(path, tensors):   # {name: (dtype, shape, bytes)}
            header, blob = {}, b""
            for name, (dtype, shape, data) in tensors.items():
                header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(blob), len(blob) + len(data)]}
                blob += data
            raw = json.dumps(header).encode()
            raw += b" " * (-len(raw) % 8)
            path.write_bytes(struct.pack("<Q", len(raw)) + raw + blob)

        def fill(tag, n):
            return bytes((tag * 7 + i) % 251 for i in range(n))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            tensors = {}
            for g in range(2):   # per-expert down matrices (40 bytes) and stacked gate/up rows (3 experts x 24 bytes)
                for e in range(3):
                    tensors[f"layers.{g}.experts.{e}.down"] = ("U8", (5, 8), fill(10 * g + e, 40))
                tensors[f"layers.{g}.experts.gate_up"] = ("U8", (3, 4, 6), fill(100 + g, 72))
            write(folder / "model.safetensors", tensors)
            checkpoint = inspect_model(folder / "model.safetensors")
            components = [m.Component("gate_up", "layers.{group}.experts.gate_up"),
                          m.Component("down", "layers.{group}.experts.{expert}.down")]
            out = folder / "experts.store"
            seen = []
            index = m.build_store(checkpoint, components, 2, 3, out, align=64, progress=lambda g, n: seen.append(g))
            self.assertEqual(index["components"], [
                {"name": "gate_up", "offset": 0, "nbytes": 24, "dtype": "U8", "shape": [4, 6]},
                {"name": "down", "offset": 32, "nbytes": 40, "dtype": "U8", "shape": [5, 8]}])
            self.assertEqual((index["bundle_bytes"], out.stat().st_size, seen), (128, 6 * 128, [1, 2]))
            store = m.open_store(out)
            for g in range(2):
                for e in range(3):
                    key = g * 3 + e
                    self.assertEqual(bytes(store.component(key, "down")), fill(10 * g + e, 40))
                    self.assertEqual(bytes(store.component(key, "gate_up")), fill(100 + g, 72)[24 * e:24 * (e + 1)])
            self.assertGreater(store.address(), 0)
            store.close()
            before = out.stat().st_mtime_ns
            m.build_store(checkpoint, components, 2, 3, out, align=64)
            self.assertEqual(out.stat().st_mtime_ns, before)   # same source and layout: kept
            for bad in (lambda: m.build_store(checkpoint, [m.Component("x", "layers.{group}.nothing")], 2, 3, out),
                        lambda: m.build_store(checkpoint, components, 2, 4, out),   # 4 experts are not stacked
                        lambda: m.layout(checkpoint, components, 2, 3, align=24)):
                with self.assertRaises(ValueError):
                    bad()

    def test_split_picks_the_fastest_measured_split_per_miss_count(self):
        m = load("device-expert-cache", "split.py")
        t = m.SplitTimings(link={0: 0.0, 1: 1.0, 2: 2.5}, cpu={0: 0.0, 1: 1.5, 2: 3.0}, both={(1, 1): 1.6},
                           hit_rate=0.8)
        self.assertEqual(m.best_split(t, 1), (1, 1.0))
        self.assertEqual(m.best_split(t, 2), (1, 1.6))  # together slower than either alone, still the fastest
        table = m.quota_table(t)
        self.assertEqual((len(table), table[:4]), (33, [0, 1, 1, -1]))  # 3 misses: unmeasured, every miss admitted
        tied = m.SplitTimings(link={1: 1.0}, cpu={1: 1.0})
        self.assertEqual(m.best_split(tied, 1), (1, 1.0))  # a tie keeps the miss on the link
        calls = []
        timed = m.calibrate(lambda k: calls.append(("link", k)) or k * 1.0, lambda j: calls.append(("cpu", j)) or j * 2.0,
                            lambda k, j: calls.append(("both", k, j)) or max(k, 2 * j) * 1.1, misses=[2], repeats=3,
                            hit_rate=0.7)
        self.assertEqual(m.quota_table(timed)[2], 2)
        self.assertEqual(len(calls), 5 * 3)  # link 1 and 2, CPU 1 and 2, both (1, 1): three times each
        self.assertFalse(m.needs_recalibration(timed, 0.72))
        self.assertTrue(m.needs_recalibration(timed, 0.8))
        for bad in (lambda: m.SplitTimings(link={40: 1.0}), lambda: m.SplitTimings(both={(0, 1): 1.0}),
                    lambda: m.SplitTimings(cpu={1: -1.0}), lambda: m.calibrate(None, None, None, [0])):
            with self.assertRaises(ValueError):
                bad()



class ExpertStreamedPrefillTests(unittest.TestCase):
    def test_chunk_from_the_rate_curve_knee(self):
        m = load("expert-streamed-prefill", "schedule.py")
        curve = m.RateCurve({16: 100.0, 64: 400.0, 256: 800.0, 512: 850.0})
        self.assertEqual((curve.knee(0.9), curve.knee(1.0)), (256, 512))
        self.assertAlmostEqual(m.expected_touched(1, 8, 128), 8.0)
        self.assertEqual(m.expected_touched(0, 8, 128), 0.0)
        self.assertEqual(m.choose_chunk(curve, 8, 128, 16384), 4096)  # 4096 * 8 / ~128 = 256 rows per expert
        self.assertEqual(m.choose_chunk(curve, 8, 128, 2048), 2048)  # the workspace bound wins
        self.assertTrue(m.fetch_whole_layer(4096, 8, 128))
        self.assertFalse(m.fetch_whole_layer(16, 8, 128))
        self.assertEqual(m.staging_bytes(10, 4096, 8, 128, resident_share=0.25), 960)
        for bad in (lambda: m.RateCurve({}), lambda: m.RateCurve({0: 1.0}), lambda: m.RateCurve({4: 0.0}),
                    lambda: curve.knee(0), lambda: m.expected_touched(4, 9, 8), lambda: m.choose_chunk(curve, 8, 128, 100)):
            with self.assertRaises(ValueError):
                bad()

    def test_the_cpu_reference_decodes_sorts_and_combines(self):
        import struct
        m = load("expert-streamed-prefill", "reference.py")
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

    def test_double_buffered_timeline_and_estimate(self):
        m = load("expert-streamed-prefill", "schedule.py")
        # 1 GB/s: 1e6 bytes copy in 1 ms. Step 1's copy overlaps step 0's compute; step 2's waits for step 0's buffer.
        total, steps = m.timeline([m.Step(3.0, 1_000_000), m.Step(1.0, 1_000_000), m.Step(1.0, 4_000_000)], 1.0)
        self.assertEqual(steps[0], (1.0, 1.0, 4.0))
        self.assertEqual(steps[1], (2.0, 4.0, 5.0))
        self.assertEqual(steps[2], (8.0, 8.0, 9.0))  # copy starts at 4 (step 0 done), ends at 8
        self.assertEqual(total, 9.0)
        rate, ms, link = m.prefill_estimate(4096, 1024, 2, lambda n: 1.0, lambda n: 1_000_000, 1.0)
        self.assertEqual((ms, link), (9.0, 8.0))  # 8 steps of 1 ms copies, the last step's compute after them
        self.assertAlmostEqual(rate, 4096 / 0.009)
        self.assertEqual(m.timeline([], 1.0), (0.0, []))
        for bad in (lambda: m.timeline([m.Step(1.0, 1)], 0.0), lambda: m.timeline([m.Step(-1.0, 1)], 1.0),
                    lambda: m.prefill_estimate(0, 1, 1, abs, abs, 1.0)):
            with self.assertRaises(ValueError):
                bad()


    def test_prompt_layers_run_in_chunks_at_the_knee_over_staged_bundles(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        sys.path.insert(0, str(ROOT / "inference" / "techniques" / "experts" / "expert-streamed-prefill" / "code"))
        self.addCleanup(sys.path.remove, str(ROOT / "inference" / "techniques" / "experts" / "expert-streamed-prefill" / "code"))
        m = load("expert-streamed-prefill", "streamed.py")
        calls = []

        class Experts:   # an experts plugin with forward_bundles whose facts say a route keeps its bits in any call
            def forward_bundles(self, layer, x, ids, weights, store, slots, format):
                calls.append((layer, x.shape[0], store, format))
                return x.float() * 2 + ids.sum(-1, keepdim=True).float() + store

            def facts(self):
                return {"experts": {"row_invariance": {"rows": True, "prompt_rows": True}}}

        curve = m.RateCurve({1: 10.0, 2: 50.0, 4: 100.0, 8: 101.0})
        prefill = m.Streamed(Experts(), curve, top=2, experts_count=64, max_tokens=4096, granularity=64)
        self.assertEqual(prefill.chunk, 128)   # the fewest tokens (of 64s) whose routes reach 4 rows per touched expert
        x = torch.randn(500, 8)
        ids = torch.randint(0, 64, (500, 2))
        staged = []

        def stage(layer, chunk_ids):
            staged.append(chunk_ids.shape[0])
            return torch.tensor(float(len(staged))), None

        out = prefill.layer(3, x, ids, torch.ones(500, 2), stage, "nvfp4")
        self.assertEqual(staged, [128, 128, 128, 116])
        self.assertEqual([c[1] for c in calls], [128, 128, 128, 116])
        self.assertEqual({c[3] for c in calls}, {"nvfp4"})
        # The fake experts add chunk k's store, k + 1, once: so does the expected value (adding k, then 1, rounds twice
        # in FP32 and parts from it by an ulp for about one draw in 50).
        expected = torch.cat([x[i:i + 128] * 2 + ids[i:i + 128].sum(-1, keepdim=True) + (k + 1)
                              for k, i in enumerate(range(0, 500, 128))])
        self.assertTrue(torch.equal(out, expected.float()))

        class Timed:
            def forward_bundles(self, layer, x, ids, weights, store, slots, format):
                return x.float() @ store

        # Points keyed by rows per active expert, what choose_chunk compares with the knee: 56 tokens of top 2 over
        # 64 experts touch about 53 of them, 2.1 rows each (not 56 * 2 // 64 = 1).
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            store = torch.randn(8, 8, device=device)
            measured = m.rate_curve(Timed(), 0, store, None, "bf16", hidden=8, inter=8, top=2, experts_count=64,
                                    tokens=(16, 56, 256), repeats=2)
            self.assertEqual(sorted(measured.points), [1, 2, 8], device)
            self.assertTrue(all(rate > 0 for rate in measured.points.values()))
        untimed = m.rate_curve(Timed(), 0, torch.empty(8, 8, device="meta"), None, "bf16", hidden=8, inter=8, top=2,
                               experts_count=64, tokens=(16,))
        self.assertIsNone(untimed)   # a store nothing here can time: one chunk of the largest size
        self.assertEqual(m.Streamed(Experts(), None, top=2, experts_count=64, max_tokens=1000, granularity=64).chunk,
                         960)

    def test_a_timed_chunk_needs_an_experts_kernel_whose_rows_keep_their_bits(self):
        sys.path.insert(0, str(ROOT / "inference" / "techniques" / "experts" / "expert-streamed-prefill" / "code"))
        self.addCleanup(sys.path.remove, str(ROOT / "inference" / "techniques" / "experts" / "expert-streamed-prefill" / "code"))
        m = load("expert-streamed-prefill", "streamed.py")
        curve = m.RateCurve({1: 10.0, 2: 50.0, 4: 100.0, 8: 101.0})

        class Experts:
            def __init__(self, facts):
                self.declared = facts

            def facts(self):
                return self.declared

        class Undeclared:   # forward_bundles without facts
            pass

        invariant = Experts({"experts": {"row_invariance": {"rows": True, "prompt_rows": True}}})
        self.assertTrue(m.row_invariant(invariant))
        self.assertEqual(m.Streamed(invariant, curve, top=2, experts_count=64, max_tokens=4096, granularity=64).chunk,
                         128)
        for experts in (Undeclared(), Experts({}), Experts({"experts": {"row_invariance": {"rows": True}}}),
                        Experts({"experts": {"row_invariance": {"rows": True, "prompt_rows": False}}}),
                        Experts({"row_invariance": {"prompt_rows": True}})):   # projections' place, not experts'
            self.assertFalse(m.row_invariant(experts))
            with self.assertRaisesRegex(ValueError, "state the chunk"):
                m.Streamed(experts, curve, top=2, experts_count=64, max_tokens=4096, granularity=64)
            # The stated chunk serves any kernel: no curve, chunks of max_tokens.
            self.assertEqual(m.Streamed(experts, None, top=2, experts_count=64, max_tokens=1000, granularity=64).chunk,
                             960)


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
