"""Resident lifetimes use synthetic model bytes and a fake device allocator only."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from support.serve import ServeFixture
from crit_api.engine import EngineError
from crit_api.host import Cancellation, Host
from crit_api.models import DeviceAllocation, ModelContext, ModelPool
from crit.process.ownership import RuntimeOwnership, group_alive, process_identity
from crit_api.residency import ResidentRuntime
from crit.process.tree import ProcessTree
from crit.run.records import file_sha, read_json, verification_scope

class ResidentTests(ServeFixture, unittest.TestCase):
    def test_already_cancelled_generation_does_not_dispatch_or_switch_candidates(self):
        engine = self.engine()
        before = self.ask(engine)
        stop = threading.Event()
        stop.set()
        with patch.object(engine.runtime.link, 'send', wraps=engine.runtime.link.send) as send:
            self.assertEqual(engine.generate([{'role': 'user', 'content': 'hello'}], 128, stop,
                                             candidate_id=self.b), ('cancelled', None, None))
        send.assert_not_called()
        self.assertEqual(engine.status()['engine_loads'], 1)
        after = self.ask(engine)
        self.assertEqual(after['calls'], before['calls'] + 1)
        self.assertEqual(after['device'], before['device'])

    def test_the_status_says_how_the_last_engine_close_went(self):
        # A reload closes the engine first: Core's close report, in brief, is the host's last_close, and a close
        # that did not return its memory is reported as such (Core refuses the next load beside it).
        engine = self.engine(open=False)
        engine.default = self.a
        sent = []
        host = Host(self.root / 'close-host', 1024, 1024, sent.append)
        try:
            host.attach(engine.spec(self.a))
            host.attach(engine.spec(self.b))
            self.assertIsNone(host.last_close)   # the synthetic engine reports no close: nothing to say
            returned = {'returned': True, 'judged': True, 'message': 'returned', 'ranges': []}
            with patch.object(host.engine, 'close', return_value=returned):
                host.attach(engine.spec(self.a))
            self.assertEqual(host.last_close, {'returned': True, 'judged': True, 'message': 'returned', 'close': 2})
            self.assertEqual(sent[-1]['status']['last_close'], host.last_close)
            leaked = {'returned': False, 'judged': True, 'message': 'elastic range attention-state/pages is open'}
            with patch.object(host.engine, 'close', return_value=leaked):
                host.attach(engine.spec(self.b))
            self.assertEqual(host.last_close, {**leaked, 'close': 3})
            self.assertEqual(sent[-1]['status']['last_close']['message'], leaked['message'])
        finally:
            host.handle({'action': 'unload', 'payload': {}}, Cancellation())

    def test_the_status_says_how_long_the_last_load_took_and_where_the_seconds_went(self):
        # Each load's start: the host process's own seconds on its first load only, the model files and the engine,
        # with Core's account of the engine's load (crit_core.start) read from its telemetry, cold where it built.
        engine = self.engine(open=False)
        engine.default = self.a
        sent = []
        host = Host(self.root / 'start-host', 1024, 1024, sent.append)
        try:
            host.attach(engine.spec(self.a))
            first = sent[-1]['status']['start']
            self.assertGreaterEqual(first['process_seconds'], 0)
            self.assertAlmostEqual(first['seconds'], first['process_seconds'] + first['model_files_seconds']
                                   + first['engine_seconds'], delta=.002)
            self.assertFalse(first['model_reused'])
            self.assertIsNone(first['core'])   # the synthetic engine reports no telemetry of its own
            self.assertFalse(first['cold'])
            core = {'seconds': 3.0, 'phases': {'plugins': 3.0}, 'plugins': {}, 'built': {'triton': 2}, 'cold': True}
            from crit_api import host as hosting
            original = hosting.core_engine.resident

            def resident(*args, **kwargs):   # the engine as loaded, its telemetry carrying Core's start
                made = original(*args, **kwargs)
                made.telemetry = lambda: {'load': {'start': core}}
                return made
            with patch.object(hosting.core_engine, 'resident', resident):
                host.attach(engine.spec(self.b))
            second = sent[-1]['status']['start']
            self.assertIsNone(second['process_seconds'])   # the host was running already
            self.assertTrue(second['model_reused'])
            self.assertEqual(second['core'], core)
            self.assertTrue(second['cold'])
        finally:
            host.handle({'action': 'unload', 'payload': {}}, Cancellation())

    def test_load_progress_reports_actual_reads_and_allocation_then_reuse(self):
        engine = self.engine(open=False)
        engine.default = self.a
        host = Host(self.root / 'progress-host', 1024, 1024, lambda message: None)
        try:
            with patch.object(host, 'status', wraps=host.status) as status:
                host.attach(engine.spec(self.a))
                states = [call.args[0] for call in status.call_args_list]
                progress = [call.kwargs['progress'] for call in status.call_args_list if 'progress' in call.kwargs]
                self.assertEqual(progress[0]['completed_bytes'], 0)
                self.assertEqual(progress[-1]['completed_bytes'], self.model.stat().st_size)
                self.assertLess(states.index('loading_model'), states.index('loading_weights'))
                self.assertEqual(states[-1], 'ready')
                self.assertIsNone(host.context.progress)
                generation = host.pool.generation
                status.reset_mock()
                host.attach(engine.spec(self.b))
                self.assertEqual(host.pool.generation, generation)
                self.assertNotIn('loading_weights', [call.args[0] for call in status.call_args_list])
                self.assertFalse(any('progress' in call.kwargs for call in status.call_args_list))
                setup = [call.kwargs for call in status.call_args_list if call.args[0] == 'loading_engine']
                self.assertTrue(all(row['model_reused'] for row in setup))
                self.assertEqual(setup[-1]['model_device_bytes'], self.model.stat().st_size)
        finally:
            host.handle({'action': 'unload', 'payload': {}}, Cancellation())

    def test_a_a_b_a_reuses_model_and_device_but_resets_private_state(self):
        engine = self.engine()
        a = self.ask(engine)
        again = self.ask(engine)
        b = self.ask(engine, candidate=self.b)
        last = self.ask(engine, candidate=self.a)
        for result in (again, b, last):
            self.assertEqual((result['pid'], result['generation'], result['device']),
                             (a['pid'], a['generation'], a['device']))
            self.assertEqual(result['private'], 1)
        self.assertEqual([r['calls'] for r in (a, again, b, last)], [1, 2, 1, 1])
        self.assertEqual(engine.status()['engine_loads'], 3)
        self.assertEqual(engine.status()['device_bytes'], self.model.stat().st_size)
        root = engine.runtime.root
        engine.close()
        self.assertIsNone(process_identity(a['pid']))
        self.assertFalse((root / 'models').exists())
        self.assertFalse(engine.ownership.path.exists())
        restarted = self.ask(self.engine())
        self.assertNotEqual(restarted['generation'], a['generation'])

    def test_requests_are_stateless_and_carry_their_own_limit(self):
        engine = self.engine()
        messages = [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'one'},
                    {'role': 'assistant', 'content': 'two'}, {'role': 'user', 'content': 'hello'}]
        status, assistant, measured = engine.generate(messages, 77, threading.Event())
        data = json.loads(assistant)
        self.assertEqual((data['history'], data['roles'], data['limit']), (4, ['system', 'user', 'assistant', 'user'], 77))
        self.assertEqual(measured['output_tokens'], 4)
        self.assertEqual(self.ask(engine)['history'], 1)
        with self.assertRaisesRegex(EngineError, 'max_tokens'):
            engine.generate(messages, 8192, threading.Event())
        with self.assertRaisesRegex(EngineError, 'does not declare chat-fit-output-v1') as raised:
            engine.generate(messages, 8191, threading.Event(), fit_output=True)
        self.assertEqual(raised.exception.status, 400)

    def test_conversation_size_is_bounded_by_bytes_not_a_character_count(self):
        # A full-context prompt of a 262,144-token model is over a million characters; the bound is the
        # request body's, so it reaches the adapter, and only a larger conversation is refused.
        engine = self.engine()
        long = [{'role': 'user', 'content': 'word ' * 300_000}]
        status, assistant, _ = engine.generate(long, 8, threading.Event())
        self.assertEqual((status, json.loads(assistant)['history']), ('completed', 1))
        with self.assertRaisesRegex(EngineError, 'exceeds 8 MiB'):
            engine.generate([{'role': 'user', 'content': 'x' * (8 << 20)}], 8, threading.Event())

    def test_cooperative_stop_and_switch_keep_the_resident_model(self):
        engine = self.engine()
        original = self.ask(engine)
        stop = threading.Event()
        wait = self.background(engine, 'slow', stop)
        self.generating(engine)
        stop.set()
        self.assertEqual(wait(), ('cancelled', None))
        self.assertEqual(self.ask(engine, candidate=self.b)['generation'], original['generation'])
        self.assertEqual(self.ask(engine, candidate=self.a)['generation'], original['generation'])

    def test_unload_frees_the_weights_in_the_same_host_and_load_brings_them_back(self):
        engine = self.engine()
        first = self.ask(engine)
        self.assertFalse(engine.unload(candidate_id=self.b))  # B is not the loaded engine
        self.assertTrue(engine.unload())
        status = engine.status()
        self.assertEqual((status['state'], status['engine'], status['host_bytes'], status['device_bytes']),
                         ('unloaded', None, 0, 0))
        self.assertFalse(engine.loaded())
        self.assertTrue(engine.ownership.path.exists())  # the server keeps the runtime, and the host its process
        self.assertFalse(engine.unload())
        self.assertEqual(engine.load(threading.Event(), self.b), 'completed')
        self.assertTrue(engine.loaded(self.b))
        self.assertEqual(engine.load(threading.Event(), self.b), 'completed')  # already loaded
        again = self.ask(engine, candidate=self.b)
        self.assertEqual(again['pid'], first['pid'])
        self.assertNotEqual((again['generation'], again['device']), (first['generation'], first['device']))
        self.assertEqual(engine.status()['engine_loads'], 2)

    def test_close_engine_closes_the_engine_alone_and_keeps_the_models_pool_for_the_next_load(self):
        # Eval's close of a served engine (crit run eval): the host closes the engine as a reload does first, keeping
        # the model's pool, and says how the close went; the next request loads it again in the same host.
        engine = self.engine()
        first = self.ask(engine)
        before = engine.status()
        self.assertEqual(engine.close_engine(), engine.last_close())
        status = engine.status()
        self.assertEqual((status['state'], status['engine']), ('unloaded', None))
        self.assertEqual(status['host_bytes'], before['host_bytes'])   # the model's pool stays
        self.assertIsNone(engine.close_engine())   # nothing loaded: nothing to close
        again = self.ask(engine)
        self.assertEqual(again['pid'], first['pid'])
        self.assertEqual(engine.status()['engine_loads'], 2)

    def test_unload_drains_the_active_request_and_holds_later_ones_until_it_is_done(self):
        engine = self.engine()
        self.ask(engine)
        stop = threading.Event()
        wait = self.background(engine, 'slow', stop)
        self.generating(engine)
        unloaded = []
        unloading = threading.Thread(target=lambda: unloaded.append(engine.unload()))
        unloading.start()
        time.sleep(.2)
        queued = self.background(engine, 'hello', threading.Event())
        time.sleep(.2)
        self.assertEqual((unloaded, engine.status()['state']), ([], 'generating'))
        stop.set()
        self.assertEqual(wait(), ('cancelled', None))
        unloading.join(10)
        self.assertEqual(queued(), ('completed', None))
        # The queued request ran after the unload and loaded the engine again.
        self.assertEqual(unloaded, [True])
        self.assertEqual((engine.status()['state'], engine.status()['engine_loads']), ('ready', 2))

    def test_idle_unload_frees_the_weights_after_the_last_request(self):
        with self.assertRaisesRegex(ValueError, 'idle unload'):
            self.engine(open=False, idle_unload=0)
        engine = self.engine(idle_unload=.3)
        stop = threading.Event()
        wait = self.background(engine, 'slow', stop)
        self.generating(engine)
        time.sleep(.8)
        self.assertEqual(engine.status()['state'], 'generating')  # a running request is never idle
        stop.set()
        self.assertEqual(wait(), ('cancelled', None))
        self.assertLess(engine.unloads_at() - time.time(), .4)
        end = time.monotonic() + 10
        while engine.status()['state'] != 'unloaded' and time.monotonic() < end:
            time.sleep(.05)
        self.assertEqual(engine.status()['state'], 'unloaded')
        self.ask(engine)
        self.assertEqual(engine.status()['engine_loads'], 2)

    def test_noncooperative_stop_timeout_crash_and_reset_failure_retire_host(self):
        engine = self.engine()
        for mode, expected in [('hang', 'cancelled'), ('hang', 'timed_out'), ('crash', 'failed'), ('badreset', 'failed')]:
            with self.subTest(mode=mode, expected=expected):
                engine.timeout = .4 if expected == 'timed_out' else 120
                stop = threading.Event()
                wait = self.background(engine, mode, stop)
                if expected == 'cancelled':
                    self.generating(engine)
                    stop.set()
                status, error = wait()
                if expected == 'failed':
                    self.assertIsNotNone(error)
                else:
                    self.assertEqual(status, expected)
                self.assertEqual(engine.status()['state'], 'unloaded')
                self.assertFalse((engine.runtime.root / 'models').exists())
                self.assertTrue(engine.ownership.path.exists())  # The server keeps runtime ownership.
                engine.timeout = 120
                self.ask(engine, candidate=self.b)

    def test_detach_failure_retires_host_before_next_engine_can_run(self):
        engine = self.engine()
        first = self.ask(engine, 'badclose')
        with self.assertRaisesRegex(EngineError, 'detach failure'):
            self.ask(engine, candidate=self.b)
        self.assertIsNone(process_identity(first['pid']))
        self.assertNotEqual(self.ask(engine, candidate=self.b)['generation'], first['generation'])

    def test_serving_blocks_other_clients_until_closed(self):
        engine = self.engine()
        self.ask(engine)
        other = self.engine(open=False)
        with self.assertRaisesRegex(ValueError, 'Another CRIT runtime'):
            other.open()
        with self.assertRaisesRegex(ValueError, 'still alive'):
            RuntimeOwnership().recover()
        engine.close()
        self.ask(self.engine())

    def test_resident_budget_and_source_mutation_do_not_publish_reply(self):
        # --verify-model serves a private copy and leaves the source writable; a change is still detected.
        engine = self.engine(open=False, verify_model=True)
        engine.runtime.host_limit = 1
        with self.assertRaisesRegex(ValueError, 'RAM budget'):
            engine.open()
        self.assertFalse(engine.ownership.path.exists())
        engine.runtime.host_limit = 1024
        engine.open()
        self.ask(engine)
        stop = threading.Event()
        wait = self.background(engine, 'slow', stop)
        self.generating(engine)
        self.model.write_text('changed source')
        stop.set()
        status, error = wait()
        self.assertIsNotNone(error)
        self.assertEqual(engine.status()['state'], 'unloaded')

    def test_changed_sealed_package_fails_the_request(self):
        engine = self.engine()
        self.ask(engine)
        (self.directory / 'candidates' / self.a / 'package/engine.py').write_text('# changed sealed file')
        with self.assertRaisesRegex(EngineError, 'invalid response'):
            self.ask(engine)

    def test_unchanged_sealed_package_is_not_rehashed_between_requests(self):
        package = self.directory / 'candidates' / self.a / 'package/engine.py'
        opens = []
        original = Path.open
        def counted(path, *args, **kwargs):
            if path == package and args and args[0] == 'rb':
                opens.append(path)
            return original(path, *args, **kwargs)
        engine = self.engine(open=False)
        with patch.object(Path, 'open', counted):
            engine.open()
            first = len(opens)
            self.ask(engine)
            self.ask(engine, 'again')
        self.assertGreaterEqual(first, 1)
        self.assertEqual(len(opens), first)

    def test_chat_config_v1_rejects_an_engine_that_ignored_its_configuration(self):
        engine = self.engine()
        frozen = {'batch': 2, 'drafter': 'fp8'}
        self.reported = {'batch': 2}
        candidate, *_ = self.measured(label='Drops a key', configuration=frozen)
        self.store.seal(self.run_id, candidate['candidate_id'], 'completed')
        with self.assertRaisesRegex(EngineError, 'ignored: drafter'):
            self.ask(engine, candidate=candidate['candidate_id'])
        self.reported = {'batch': 2, 'drafter': 'fp8', 'derived': True}
        candidate, *_ = self.measured(label='Applies all keys', configuration=frozen)
        self.store.seal(self.run_id, candidate['candidate_id'], 'completed')
        self.ask(engine, candidate=candidate['candidate_id'])

    def test_unknown_unsealed_and_non_resident_candidates_are_refused(self):
        engine = self.engine()
        with self.assertRaisesRegex(EngineError, 'Unknown candidate'):
            engine.spec('candidate-9999')
        unsealed, *_ = self.measured(label='Unsealed')
        with self.assertRaisesRegex(ValueError, 'sealed'):
            engine.spec(unsealed['candidate_id'])
        self.assertEqual([c['candidate_id'] for c in engine.candidates()], [self.a, self.b])


class LoadBoundTests(ServeFixture, unittest.TestCase):
    def test_load_bound_grows_with_the_model_unless_set(self):
        engine = self.engine(open=False)
        spec = engine.spec(self.a)
        size = sum(row['bytes'] for row in spec['model_manifest'])
        self.assertAlmostEqual(engine.load_seconds(spec), 600 + size / 200e6)
        verifying = self.engine(open=False, verify_model=True)
        self.assertAlmostEqual(verifying.load_seconds(verifying.spec(self.a)), 600 + size / 50e6)
        self.assertEqual(self.engine(open=False, load_timeout=1234).load_seconds(spec), 1234)


class LoadWorkTests(unittest.TestCase):
    """The supervisor's bound on a command whose host reports work (a load), against a host that is only its
    channel: work reported at given seconds after the command, a result at another."""

    def load(self, reports, finishes, timeout, stall):
        from types import SimpleNamespace
        began = time.monotonic()

        class Link:
            failure = None

            def seen(self):
                return [(at, work) for at, work in reports if time.monotonic() - began >= at]

            @property
            def work(self):
                return self.seen()[-1][1] if self.seen() else None

            @property
            def worked(self):
                return began + self.seen()[-1][0] if self.seen() else None

            def register(self, command_id, limit):
                self.command_id = command_id
                return SimpleNamespace(ready=threading.Event())

            def unregister(self, command_id):
                pass

            def send(self, message, limit=None):
                pass

            def take(self, box):
                if time.monotonic() - began < finishes:
                    return [], None
                return [], {"kind": "result", "command_id": self.command_id, "status": "completed", "error": None,
                            "max_concurrent_requests": 1, "cleanup_settled": True}
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "runtime.log").write_bytes(b"")
            runtime = ResidentRuntime(None, 0, 0)
            tree = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
            with contextlib.redirect_stderr(io.StringIO()) as printed:
                result = runtime._call("c", "load", {}, threading.Event(), timeout, None, None, Path(temporary), tree,
                                       Link(), stall=stall)
        return result["status"], runtime.last_work, printed.getvalue()

    def test_a_load_whose_reported_work_advances_outlasts_its_bound(self):
        steps = [(0.1 * n, {"what": "store: parts built", "done": n, "total": 9}) for n in range(1, 10)]
        with patch("crit_api.residency.WORK_REPORT_SECONDS", 0.25):
            status, work, printed = self.load(steps, finishes=1.0, timeout=0.3, stall=0.4)
        self.assertEqual((status, work["done"]), ("completed", 9))
        self.assertIn("crit serve: loading: store: parts built", printed)   # where the load stands, now and then

    def test_a_load_that_reports_nothing_or_stalls_ends_at_its_bound(self):
        self.assertEqual(self.load([], finishes=30, timeout=0.3, stall=0.4)[:2], ("timed_out", None))
        stalled = [(0.1, {"what": "store: parts built", "done": 1, "total": 9})]
        status, work, _ = self.load(stalled, finishes=30, timeout=0.3, stall=0.4)
        self.assertEqual((status, work["done"]), ("timed_out", 1))
        # Without a stall (every command but a load) reported work changes nothing.
        steps = [(0.1 * n, {"what": "store", "done": n}) for n in range(1, 20)]
        self.assertEqual(self.load(steps, finishes=30, timeout=0.3, stall=None)[0], "timed_out")


class LoadFailureTests(ServeFixture, unittest.TestCase):
    """An engine whose load takes two seconds and says nothing."""
    adapter_suffix = r"""
_made = Engine.__init__
def _slow(self, context):
    _made(self, context)
    time.sleep(2)
Engine.__init__ = _slow
"""

    def test_a_load_past_its_bound_says_what_ran_out(self):
        engine = self.engine(open=False, load_timeout=0.5)
        with self.assertRaisesRegex(ValueError, r"did not load within 0\.5 s \(--load-timeout.*it reported no work"):
            engine.open()


class LifecycleTests(ServeFixture, unittest.TestCase):
    def test_cleanup_failure_blocks_requests_and_other_clients_until_closed(self):
        engine = self.engine()
        with patch.object(ProcessTree, 'close', side_effect=OSError('synthetic retirement failure')):
            with self.assertRaises(EngineError):
                self.ask(engine, 'crash')
            self.assertEqual(engine.status()['state'], 'blocked')
            with self.assertRaisesRegex(EngineError, 'cleanup is unresolved'):
                self.ask(engine)
            with self.assertRaisesRegex(ValueError, 'Another CRIT runtime'):
                self.engine(open=False).open()
        engine.close()
        self.assertFalse(engine.ownership.path.exists())
        self.ask(self.engine())

    def test_failed_launch_binding_retains_unbound_guardian_until_cleanup(self):
        engine = self.engine(open=False)
        with patch.object(engine.ownership, 'bind', side_effect=OSError('synthetic bind failure')), \
                patch.object(ProcessTree, 'close', side_effect=OSError('synthetic close failure')):
            with self.assertRaises(OSError):
                engine.open()
            self.assertIsNotNone(engine.ownership.failed_tree)
            self.assertIsNone(read_json(engine.ownership.path)['process'])
        engine.close()
        self.assertFalse(engine.ownership.path.exists())


class EffectiveConfigurationTests(unittest.TestCase):
    def test_every_frozen_key_must_be_applied_unchanged(self):
        from crit_api.host import effective_configuration_problem
        class Reports:
            def __init__(self, value):
                self.effective_configuration = lambda: value
        frozen = {'chunk': 1024, 'native': True}
        self.assertIsNone(effective_configuration_problem(Reports({'chunk': 1024, 'native': True, 'extra': 1}), frozen))
        self.assertIn('ignored: native', effective_configuration_problem(Reports({'chunk': 1024}), frozen))
        self.assertIn('changed: chunk', effective_configuration_problem(Reports({'chunk': 512, 'native': True}), frozen))
        self.assertIn('dictionary', effective_configuration_problem(Reports([1]), frozen))
        self.assertIn('requires', effective_configuration_problem(object(), frozen))




class SnapshotCleanupTests(unittest.TestCase):
    def test_retired_windows_mapping_retries_then_preserves_persistent_failure(self):
        from crit.process import ownership as chat_ownership
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime_id = 'a' * 32
            models = root / 'runtimes' / runtime_id / 'models'
            models.mkdir(parents=True)
            (models / 'weights').write_bytes(b'fixture')
            denied = PermissionError('Synthetic Windows mapping still retiring')
            denied.winerror = 32
            remove = chat_ownership.shutil.rmtree
            calls = []
            def transient(path):
                calls.append(path)
                if len(calls) == 1:
                    raise denied
                remove(path)
            with patch.object(chat_ownership.shutil, 'rmtree', side_effect=transient):
                chat_ownership.clean_snapshots(root, runtime_id)
            self.assertEqual(calls, [models, models])
            self.assertFalse(models.exists())
            models.mkdir()
            (models / 'weights').write_bytes(b'fixture')
            with patch.object(chat_ownership.shutil, 'rmtree', side_effect=denied), \
                    patch.object(chat_ownership.time, 'monotonic', side_effect=[0, 1]):
                with self.assertRaises(PermissionError):
                    chat_ownership.clean_snapshots(root, runtime_id)
            self.assertEqual((models / 'weights').read_bytes(), b'fixture')


class ModelPoolTests(unittest.TestCase):
    def test_read_progress_spans_chunks_and_files_and_is_throttled(self):
        folder = self.root / 'parts'
        folder.mkdir()
        manifest = []
        for name, size in [('one', 17 * 1024**2), ('two', 3)]:
            path = folder / name
            path.write_bytes(b'x' * size)
            manifest.append({'path': name, 'bytes': size, 'sha256': file_sha(path)})
        total = sum(row['bytes'] for row in manifest)
        for native in (False, True):
            with self.subTest(native=native):
                pool = ModelPool(self.root / str(native), total, 0)
                updates = []
                try:
                    clock = {'side_effect': (i * .3 for i in range(100))} if native else {'return_value': 1}
                    with patch('crit_api.models.time.monotonic', **clock):
                        pool.load(folder, manifest, native_files=native, progress=updates.append, verify=True)
                    amounts = [p['completed_bytes'] for p in updates]
                    self.assertEqual(amounts, sorted(amounts))
                    self.assertEqual((amounts[0], amounts[-1]), (0, total))
                    if native:
                        self.assertIn(8 * 1024**2, amounts)  # Progress appears during a slow read.
                    else:
                        # Fast reads publish boundaries, not one disk write per chunk.
                        self.assertEqual(amounts, [0, manifest[0]['bytes'], manifest[0]['bytes'], total])
                        self.assertEqual([p['file_index'] for p in updates], [1, 1, 2, 2])
                    self.assertTrue(all(p['file_count'] == 2 and p['total_bytes'] == total for p in updates))
                    with patch('crit_api.models.time.monotonic', side_effect=AssertionError('No reread on reuse')):
                        self.assertFalse(pool.load(folder, manifest, native_files=native, progress=updates.append,
                                                   verify=True))
                finally:
                    pool.close()
        self.pool.close()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'weights'
        self.source.write_bytes(b'four')
        self.manifest = [{'path': 'weights', 'bytes': 4, 'sha256': file_sha(self.source)}]
        self.pool = ModelPool(self.root / 'pool', 4, 8)
        self.pool.load(self.source, self.manifest, verify=True)  # a hashed private copy
        self.key = dict(device='fake:0', representation='all-weights', dtype='bytes', quantization='none',
                        layout='flat', shape=[4], abi='v1')
        self.events = []

    def allocation(self):
        self.events.append('allocate')
        return DeviceAllocation(object(), 4, lambda: self.events.append('wait'), lambda: self.events.append('free'))

    def test_a_plugins_host_store_stays_in_the_pool_until_the_model_unloads(self):
        # An ablation's two variants of one candidate, built one after the other in the host: the second engine's
        # plugin gets the store the first one built (crit_core.engine.LoadContext.keep under crit serve).
        builds, closed, stores = [], [], []
        for _ in range(2):
            context = ModelContext(self.pool, {})
            stores.append(context.keep("expert-tensors:store", ["checkpoint", "layout"],
                                       lambda: builds.append(1) or object(), closed.append, 4))
            with self.assertRaisesRegex(ValueError, "held by an engine under another key"):
                context.keep("expert-tensors:store", ["checkpoint", "other layout"], object, closed.append)
            context.close()
        self.assertIs(stores[0], stores[1])
        self.assertEqual((len(builds), closed), (1, []))
        self.assertEqual(self.pool.kept.report()["expert-tensors:store"], {"nbytes": 4, "users": 0, "reused": 1})
        held = ModelContext(self.pool, {})
        held.keep("expert-tensors:store", ["checkpoint", "layout"], object, closed.append)
        with self.assertRaisesRegex(ValueError, "while engines hold its kept stores"):
            self.pool.close()
        held.close()
        self.pool.close()
        self.assertEqual(closed, [stores[0]])
        with self.assertRaisesRegex(ValueError, "Load a healthy model"):
            ModelContext(self.pool, {}).keep("expert-tensors:store", [], object)

    def test_native_file_lease_avoids_copy_and_holds_source_until_close(self):
        pool = ModelPool(self.root / 'native', 4, 8)
        pool.load(self.source, self.manifest, native_files=True)
        context = ModelContext(pool, {})
        self.assertEqual(context.model_file('weights'), self.source)
        self.assertEqual(bytes(context.host('weights')), b'four')
        self.assertFalse(any(p.is_file() for p in pool.root.rglob('*')))
        if os.name == 'nt':
            with self.assertRaises(PermissionError):
                self.source.write_bytes(b'new!')
        context.close(); pool.close()
        self.source.write_bytes(b'new!')
        self.pool.close()

    def test_the_model_folder_is_where_the_held_files_are_without_a_config(self):
        # a lone GGUF's checkpoint has no config.json (Core derives it): the folder is the held files' own
        pool = ModelPool(self.root / 'folder', 4, 8)
        pool.load(self.source, self.manifest)
        context = ModelContext(pool, {})
        self.assertEqual(context.model_folder(), self.root)   # in place: the source's folder
        with self.assertRaises(KeyError):
            context.model_file('config.json')
        context.close(); pool.close()
        copied = ModelContext(self.pool, {})                  # a verified private copy: the copy's folder
        self.assertEqual(copied.model_folder(), Path(copied.model_file('weights')).parent)
        copied.close(); self.pool.close()   # Windows deletes no file a pool still holds open

    def test_default_load_checks_sizes_and_maps_in_place_without_reading(self):
        pool = ModelPool(self.root / 'fast', 4, 8)
        with patch('crit_api.models.hashlib') as hashing:
            self.assertTrue(pool.load(self.source, self.manifest))
        hashing.sha256.assert_not_called()  # no model file is read or hashed by default
        context = ModelContext(pool, {})
        self.assertEqual(bytes(context.host('weights')), b'four')
        self.assertEqual(context.model_file('weights'), self.source)
        self.assertFalse(any(p.is_file() for p in pool.root.rglob('*')))  # no private copy
        with patch('crit_api.models.file_sha', side_effect=AssertionError('no re-hash per read')):
            context.host('weights'); pool.verify_sources()
        if os.name == 'nt':
            with self.assertRaises(PermissionError):
                self.source.write_bytes(b'new!')  # the held handle denies writes while serving
        context.close(); pool.close()
        self.pool.close()

    def test_default_load_refuses_wrong_sizes_and_accepts_same_size_bytes_that_only_verify_catches(self):
        wrong_size = [{**self.manifest[0], 'bytes': 5}]
        pool = ModelPool(self.root / 'sizes', 8, 8)
        with self.assertRaisesRegex(ValueError, 'frozen manifest'):
            pool.load(self.source, wrong_size)
        other_bytes = [{**self.manifest[0], 'sha256': hashlib.sha256(b'five').hexdigest()}]
        self.assertTrue(pool.load(self.source, other_bytes))  # the documented cost of skipping the hash
        pool.close()
        with self.assertRaisesRegex(ValueError, 'frozen manifest'):
            pool.load(self.source, other_bytes, verify=True)
        self.pool.close()

    def test_backend_measured_allocation_is_charged_and_reused(self):
        first = self.pool.acquire_device(self.key, None, self.allocation)
        first.close()
        again = self.pool.acquire_device(self.key, None, self.allocation)
        self.assertEqual(self.pool.device_bytes, 4)
        self.assertEqual(self.events.count('allocate'), 1)
        again.close(); self.pool.close()

    def test_a_device_lease_is_listed_on_cores_device_memory_until_the_model_unloads(self):
        # Core's close check measures a closed engine without the allocations the pool keeps past it
        # (crit_plugins.memory.lease): listed while the pool holds them, unlisted once they are freed.
        from crit_plugins import memory
        device = memory.of(self.key['device'])
        lease = self.pool.acquire_device(self.key, None, self.allocation)
        listed = {name: nbytes for name, nbytes in device.leased.items() if name.startswith('model-pool/')}
        self.assertEqual(list(listed.values()), [4])
        lease.close()
        self.assertEqual(len([n for n in device.leased if n.startswith('model-pool/')]), 1)   # the model's still
        self.pool.close()
        self.assertEqual([n for n in device.leased if n.startswith('model-pool/')], [])

    def test_invalid_allocation_metadata_retains_owner_until_process_retirement(self):
        for declared in (None, 4):
            for actual in (None, -1, 0, True, 1.5, float('nan'), 2 ** 61):
                with self.subTest(declared=declared, actual=actual):
                    pool = ModelPool(self.root / 'invalid', 4, 8)
                    pool.load(self.source, self.manifest)
                    allocation = DeviceAllocation(object(), actual, lambda: None,
                                                  lambda: self.events.append('free'))
                    try:
                        with self.assertRaisesRegex(ValueError, 'actual device allocation bytes'):
                            pool.acquire_device(self.key, declared, lambda: allocation)
                        self.assertTrue(pool.blocked)
                        self.assertIs(next(iter(pool.device.values()))['allocation'], allocation)
                        with self.assertRaisesRegex(ValueError, 'retirement'):
                            pool.close()
                        with self.assertRaisesRegex(ValueError, 'healthy'):
                            pool.acquire_device(self.key, 4, self.allocation)
                        self.assertEqual(self.events, [])
                    finally:
                        # Fake owners have no external resources; release fixture mappings.
                        pool.device.clear(); pool.blocked = False; pool.close()
        self.pool.close()

    def test_mismatched_extent_charges_actual_bytes_and_foreign_owner_is_retained(self):
        for allocation, error, charged in (
                (DeviceAllocation(object(), 6, lambda: None, lambda: None), 'contract mismatch', 6),
                (object(), 'owned allocation', 0)):
            pool = ModelPool(self.root / 'mismatch', 4, 8)
            pool.load(self.source, self.manifest)
            try:
                with self.assertRaisesRegex(ValueError, error):
                    pool.acquire_device(self.key, 4, lambda: allocation)
                self.assertTrue(pool.blocked)
                self.assertIs(next(iter(pool.device.values()))['allocation'], allocation)
                self.assertEqual(pool.device_bytes, charged)
            finally:
                pool.device.clear(); pool.device_bytes = 0; pool.blocked = False; pool.close()
        self.pool.close()

    def test_host_snapshot_is_readonly_bounded_content_verified_and_source_checked(self):
        context = ModelContext(self.pool, {})
        view = context.host('weights')
        self.assertEqual(bytes(view), b'four')
        with self.assertRaises(TypeError):
            view[0] = 1
        self.assertFalse(self.pool.load(self.source, self.manifest))
        with self.assertRaises(BufferError):
            self.pool.close()
        context.close()
        stamp = self.source.stat().st_mtime_ns
        self.source.write_bytes(b'new!')
        # Windows file times follow a coarse clock tick, so a rewrite right after setUp can keep the same time.
        os.utime(self.source, ns=(stamp + 10 ** 9, stamp + 10 ** 9))
        with self.assertRaisesRegex(ValueError, 'source changed'):
            self.pool.verify_sources()
        self.pool.close()
        with self.assertRaisesRegex(ValueError, 'frozen manifest'):
            self.pool.load(self.source, self.manifest, verify=True)
        too_small = ModelPool(self.root / 'small', 3, 0)
        with self.assertRaisesRegex(ValueError, 'RAM budget'):
            too_small.load(self.source, self.manifest)

    def test_device_compatible_reuse_incompatible_capacity_and_generation(self):
        a = self.pool.acquire_device(self.key, 4, self.allocation)
        b = self.pool.acquire_device(self.key, 4, self.allocation)
        self.assertIs(a.buffer, b.buffer)
        self.assertEqual(self.events, ['allocate'])
        with self.assertRaisesRegex(ValueError, 'leases remain'):
            self.pool.close()
        a.close(); b.close()
        c = self.pool.acquire_device(self.key | {'layout': 'other'}, 4, self.allocation)
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            self.pool.acquire_device(self.key | {'device': 'fake:1'}, 4, self.allocation)
        with self.assertRaisesRegex(ValueError, 'physical extent'):
            self.pool.acquire_device(self.key, 5, self.allocation)
        c.close(); self.pool.close()
        self.assertEqual(self.events.count('allocate'), 2)
        self.assertEqual(self.events.count('free'), 2)
        with self.assertRaisesRegex(ValueError, 'closed, stale'):
            _ = a.buffer

    def test_device_inputs_join_the_key_by_content(self):
        overlay = self.root / 'drafter.bin'
        overlay.write_bytes(b'encoding one')
        a = self.pool.acquire_device(self.key, 4, self.allocation, inputs=[overlay])
        a.close()
        b = self.pool.acquire_device(self.key, 4, self.allocation, inputs=[overlay])  # same bytes: reused
        self.assertEqual(self.events.count('allocate'), 1)
        b.close()
        overlay.write_bytes(b'encoding two')  # same name and size, different bytes: a new allocation
        c = self.pool.acquire_device(self.key, 4, self.allocation, inputs=[overlay])
        self.assertEqual(self.events.count('allocate'), 2)
        c.close()
        with self.assertRaisesRegex(ValueError, 'not a readable file'):
            self.pool.acquire_device(self.key, 4, self.allocation, inputs=[self.root / 'missing.bin'])
        self.pool.close()

    def test_failed_fence_or_free_quarantines_owners_without_double_free(self):
        def fail():
            self.events.append('failure')
            raise OSError('synthetic fence/free failure')
        lease = self.pool.acquire_device(self.key, 4, lambda: DeviceAllocation(object(), 4, fail, fail))
        with self.assertRaises(OSError):
            lease.close()
        self.assertTrue(self.pool.blocked)
        self.assertEqual(self.pool.device_bytes, 4)
        with self.assertRaisesRegex(ValueError, 'retirement'):
            self.pool.close()
        self.assertEqual(self.events, ['failure'])
        # A second independent pool covers an ambiguous free after a valid fence.
        pool = ModelPool(self.root / 'pool2', 4, 4)
        pool.load(self.source, self.manifest)
        value = pool.acquire_device(self.key, 4, lambda: DeviceAllocation(object(), 4, lambda: None, fail))
        value.close()
        with self.assertRaises(OSError):
            pool.close()
        with self.assertRaisesRegex(ValueError, 'retirement'):
            pool.close()
        self.assertEqual(self.events, ['failure', 'failure'])
        # Tests own fake objects, so release mappings for portable fixture cleanup.
        for item in (self.pool, pool):
            item.blocked = False; item.device.clear(); item.close()

    def test_hash_cache_is_scoped_and_rechecks_changed_files(self):
        original = Path.open
        count = []
        def opened(path, *args, **kwargs):
            if path == self.source and args and args[0] == 'rb': count.append(path)
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', opened):
            with verification_scope():
                first = file_sha(self.source)
                self.assertEqual(file_sha(self.source), first)
                self.source.write_bytes(b'next')
                self.assertNotEqual(file_sha(self.source), first)
            with verification_scope():
                file_sha(self.source)
        self.assertEqual(len(count), 4 if os.name == 'nt' else 3)
        self.pool.close()

    def test_a_verified_copy_keeps_serving_its_bytes_without_rehashing_the_source(self):
        frozen = self.pool.fingerprint(self.source)
        context = ModelContext(self.pool, {})
        try:
            with patch.object(self.pool, 'fingerprint', return_value=frozen), \
                    patch('crit_api.models.file_sha', side_effect=AssertionError('no re-hash per read')):
                self.source.write_bytes(b'next')  # metadata that looks unchanged, as Windows can report
                self.pool.verify_sources()
                self.assertEqual(bytes(context.host('weights')), b'four')  # the private copy, verified at load
        finally:
            context.close()
            self.pool.close()

    @unittest.skipUnless(os.name == 'nt', 'Windows timestamp cache behavior')
    def test_windows_hash_rechecks_bytes_with_unchanged_metadata(self):
        original_stat = Path.stat
        frozen = self.source.stat()
        def unchanged(path, *args, **kwargs):
            return frozen if path == self.source else original_stat(path, *args, **kwargs)
        try:
            with patch.object(Path, 'stat', unchanged), verification_scope():
                first = file_sha(self.source)
                self.source.write_bytes(b'next')
                self.assertNotEqual(file_sha(self.source), first)
        finally:
            self.pool.close()


class RuntimeStatusTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = ResidentRuntime(RuntimeOwnership(self.temp.name), 16, 16)
        self.runtime.tree = Mock()
        self.runtime.tree.process.poll.return_value = None
        self.runtime.link = Mock(status=None)

    def test_status_is_a_copy_of_the_hosts_latest_report(self):
        self.assertEqual(self.runtime.status(), {'state': 'starting', 'host_bytes': 0, 'device_bytes': 0})
        self.runtime.link.status = {'state': 'ready', 'host_bytes': 8, 'device_bytes': 4}
        status = self.runtime.status()
        self.assertEqual(status, {'state': 'ready', 'host_bytes': 8, 'device_bytes': 4})
        status['state'] = 'changed'
        self.assertEqual(self.runtime.link.status['state'], 'ready')
        self.runtime.tree.process.poll.return_value = 3
        self.assertEqual(self.runtime.status()['state'], 'interrupted')
        self.runtime.tree = None
        self.assertEqual(self.runtime.status(), {'state': 'unloaded', 'host_bytes': 0, 'device_bytes': 0})


class OneProcessTests(unittest.TestCase):
    """One engine, one process (crit serve --one-process): another engine than the host holds loads in a fresh host,
    an unload ends the host, and the same engine again keeps it; without the flag one host serves every reload."""

    def runtime(self, one_process):
        from unittest.mock import Mock
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        runtime = ResidentRuntime(RuntimeOwnership(temp.name), 16, 16, one_process=one_process)
        events = []

        def start():
            if runtime.tree is None:
                runtime.hosts += 1
                runtime.tree = Mock()
                events.append(("start", runtime.hosts))

        def close():
            if runtime.tree is not None:
                events.append(("close", runtime.hosts))
            runtime.tree, runtime.attached = None, None

        def command(action, payload, *args, **kwargs):
            start()
            events.append((action, runtime.hosts))
            return {"status": "completed", "error": None, "cleanup_settled": True}
        runtime.start, runtime.close, runtime._command = start, close, command
        return runtime, events

    def spec(self, candidate, context=None):
        return {"run_id": "run", "candidate_id": candidate, "package_sha256": candidate + "-sha",
                "limits": {"context_tokens": context} if context else {}}

    def load(self, runtime, spec):
        return runtime.call("load", {"spec": spec}, threading.Event(), 5)

    def test_an_engine_whose_host_ended_reports_its_close_as_returned_past_the_host(self):
        # crit run counts a reopen's close (crit_plugins.lifetime's report, last_close) and a host that ends with its
        # engine returned everything; the record outlasts the host, numbered by host, and an unload's own report
        # (the host's Core judged it before the host ended) is kept as it was.
        runtime, _ = self.runtime(True)
        runtime.status = lambda: {"state": "ready"}   # the fake host reports no close of its own
        self.load(runtime, self.spec("a"))
        self.assertIsNone(runtime.last_exit)
        self.load(runtime, self.spec("b"))
        self.assertEqual((runtime.last_exit["returned"], runtime.last_exit["close"]), (True, "host-1"))
        self.assertIn("ended with it", runtime.last_exit["message"])
        kept = {"returned": False, "judged": True, "message": "4 captured graph(s) alive", "close": 3}
        runtime.status = lambda: {"state": "ready", "last_close": kept}
        runtime.call("unload", {}, threading.Event(), 5)
        self.assertEqual(runtime.last_exit, {**kept, "close": "host-2", "process_exit": True})

    def test_each_engine_runs_in_a_host_of_its_own_and_an_unload_ends_it(self):
        runtime, events = self.runtime(True)
        self.load(runtime, self.spec("a"))
        self.load(runtime, self.spec("a"))            # the same engine: the same host
        self.load(runtime, self.spec("a", 2048))      # other limits: another engine
        self.load(runtime, self.spec("b"))
        runtime.call("unload", {}, threading.Event(), 5)
        self.assertEqual(events, [("start", 1), ("load", 1), ("load", 1), ("close", 1), ("start", 2), ("load", 2),
                                  ("close", 2), ("start", 3), ("load", 3), ("unload", 3), ("close", 3)])
        self.assertIsNone(runtime.tree)

    def test_the_kept_files_folder_outlasts_each_host_and_goes_with_the_server(self):
        runtime, _ = self.runtime(True)
        folder = runtime.kept_files()
        self.assertEqual(folder.parent, runtime.ownership.directory)
        (folder / "store").parent.mkdir(parents=True)
        (folder / "store").write_bytes(b"bundles")
        runtime.close()
        self.assertTrue((folder / "store").is_file())   # the next host reopens it
        runtime.forget_kept_files()
        self.assertFalse(folder.exists())

    def test_without_it_one_host_serves_every_reload(self):
        runtime, events = self.runtime(False)
        for spec in (self.spec("a"), self.spec("a", 2048), self.spec("b")):
            self.load(runtime, spec)
        runtime.call("unload", {}, threading.Event(), 5)
        self.assertEqual({host for _, host in events}, {1})
        self.assertNotIn("close", [event for event, _ in events])


class OwnershipReadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.owner = RuntimeOwnership(self.temp.name)
        self.owner.token = 'original-owner'

    def test_transient_access_failure_retries_without_using_cached_state(self):
        current = {'token': self.owner.token, 'state': 'blocked', 'error': 'retained work'}
        with patch('crit.process.ownership.read_json', side_effect=[PermissionError('sharing'), current]) as read, \
                patch('crit.process.ownership.time.monotonic', return_value=0), \
                patch('crit.process.ownership.time.sleep') as sleep:
            self.assertIs(self.owner.read_owned(), current)
        self.assertEqual(read.call_count, 2)
        sleep.assert_called_once_with(.005)

    def test_persistent_access_failure_is_bounded_and_keeps_ownership(self):
        failure = PermissionError('persistent access failure')
        with patch('crit.process.ownership.read_json', side_effect=failure) as read, \
                patch('crit.process.ownership.time.monotonic', side_effect=[0, .1, .25]), \
                patch('crit.process.ownership.time.sleep') as sleep:
            with self.assertRaises(PermissionError) as caught:
                self.owner.read_owned()
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.owner.token, 'original-owner')
        self.assertEqual(read.call_count, 2)
        sleep.assert_called_once_with(.005)

    def test_changed_identity_after_retry_is_still_rejected(self):
        with patch('crit.process.ownership.read_json', side_effect=[PermissionError('sharing'), {'token': 'replacement'}]), \
                patch('crit.process.ownership.time.monotonic', return_value=0), \
                patch('crit.process.ownership.time.sleep'):
            with self.assertRaisesRegex(ValueError, 'ownership changed'):
                self.owner.read_owned()
        self.assertEqual(self.owner.token, 'original-owner')

    def test_missing_or_malformed_record_is_not_retried_or_treated_as_idle(self):
        for error in (FileNotFoundError('missing'), ValueError('malformed record')):
            with self.subTest(error=type(error).__name__), \
                    patch('crit.process.ownership.read_json', side_effect=error) as read, \
                    patch('crit.process.ownership.time.sleep') as sleep:
                with self.assertRaises(type(error)):
                    self.owner.read_owned()
                read.assert_called_once_with(self.owner.path)
                sleep.assert_not_called()


# crit as installed for a child process: the CLI package with Core's Python package (a dependency of crit) beside it.
INSTALLED = os.pathsep.join(str(Path(__file__).resolve().parents[1] / folder) for folder in ('cli', 'inference/core/python'))


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process identity and group retirement')
class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.owner = RuntimeOwnership(self.root / 'owner')

    def test_competing_processes_and_live_owner_recovery_fail_closed(self):
        self.owner.acquire()
        self.addCleanup(self.owner.release)
        with self.assertRaises(ValueError):
            RuntimeOwnership(self.owner.directory).acquire()
        with self.assertRaisesRegex(ValueError, 'still alive'):
            RuntimeOwnership(self.owner.directory).recover()
        code = "import os, sys; sys.path[:0] = sys.argv[1].split(os.pathsep); from crit.process.ownership import RuntimeOwnership; RuntimeOwnership(sys.argv[2]).acquire()"
        result = subprocess.run([sys.executable, '-B', '-c', code, INSTALLED, str(self.owner.directory)], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'Another CRIT runtime', result.stderr)

    def test_parent_death_guardian_retires_engine_and_explicit_recovery_releases(self):
        code = r'''
import os, sys, time
from pathlib import Path
sys.path[:0] = sys.argv[1].split(os.pathsep)
from crit.process.ownership import RuntimeOwnership
from crit.process.tree import guarded_tree
root = Path(sys.argv[2])
owner = RuntimeOwnership(root / 'owner'); owner.acquire()
log = (root / 'engine.log').open('wb')
command = [sys.executable, '-B', '-c', "import os,time; from pathlib import Path; Path('pid').write_text(str(os.getpid())); time.sleep(60)"]
tree = guarded_tree(command, root, log, owner, root)
time.sleep(60)
'''
        client = subprocess.Popen([sys.executable, '-B', '-c', code, INSTALLED, str(self.root)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            end = time.monotonic() + 5
            while not (self.root / 'pid').exists() and time.monotonic() < end:
                time.sleep(.02)
            self.assertTrue((self.root / 'pid').exists())
            pid = int((self.root / 'pid').read_text())
            value = read_json(self.owner.path)
            client.kill(); client.wait(timeout=5)
            end = time.monotonic() + 5
            while process_identity(pid) is not None and time.monotonic() < end:
                time.sleep(.02)
            self.assertIsNone(process_identity(pid))
            self.assertFalse(group_alive(value['process']['pid']))
            # The owner is gone and its processes settled: the next owner recovers the runtime itself, one line on
            # stderr, as crit serve --recover-runtime would.
            printed = io.StringIO()
            with contextlib.redirect_stderr(printed):
                self.owner.acquire()
            self.assertIn('crit: recovered the runtime a stopped process left', printed.getvalue())
            self.assertEqual(len(list(self.owner.directory.glob('recovery-*.json'))), 1)
            self.owner.release()
        finally:
            if client.poll() is None: client.kill(); client.wait(timeout=5)
            client.stderr.close()
            if self.owner.path.exists(): self.owner.recover()

    def test_a_dead_owners_record_is_recovered_by_the_next_owner_and_a_live_ones_still_refuses(self):
        self.owner.acquire()
        self.owner.update(owner_pid=99999999, owner_identity='dead-fixture')
        self.owner.token = None
        other = RuntimeOwnership(self.owner.directory)
        with contextlib.redirect_stderr(io.StringIO()):
            other.acquire()
        self.addCleanup(other.release)
        self.assertEqual(read_json(other.path)['owner_pid'], os.getpid())
        with self.assertRaisesRegex(ValueError, r'Another CRIT runtime .*\(The runtime owner is still alive'):
            RuntimeOwnership(self.owner.directory).acquire()

    def test_unbound_dead_owner_recovers_without_starting_engine(self):
        self.owner.acquire()
        self.owner.update(owner_pid=99999999, owner_identity='dead-fixture')
        self.assertEqual(RuntimeOwnership(self.owner.directory).recover()['status'], 'recovered')
        self.owner.token = None
