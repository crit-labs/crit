"""crit_plugins.host: the host's processors as one object. The plan says who runs where; the pool runs every task
of a batch once and serves whoever asks; a handoff's job, posted inside a captured graph, is answered by the host
on every replay (CUDA)."""
import ctypes
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))

from crit_plugins import native  # noqa: E402
from crit_plugins.host import Host, current, memory_bytes  # noqa: E402

try:
    import torch
except ImportError:
    torch = None

# A handoff's handler: payload [0] is the device's input, [1] the host's answer; an input of 0 fails.
SERVE = """
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
extern "C" int serve_triple(void* context, std::uint64_t, void* payload, std::uint64_t bytes, char* error, std::uint64_t n) {
    std::uint32_t in = 0;
    std::memcpy(&in, payload, 4);
    if(in == 0 || bytes < 8) {
        std::strncpy(error, "no input", n - 1);
        return 1;
    }
    if(in == 77) std::this_thread::sleep_for(std::chrono::milliseconds(600));   // a job that does not come back in time
    const std::uint32_t out = 3 * in + 1;
    std::memcpy(static_cast<char*>(payload) + 4, &out, 4);
    ++*static_cast<std::uint64_t*>(context);
    return 0;
}
"""


def buildable():
    try:
        native.compiler()
        return True
    except native.NativeUnavailable:
        return False


class PlanTests(unittest.TestCase):
    def test_the_first_core_is_the_services_and_each_other_core_has_one_worker(self):
        host = Host(cores=[0, 2, 4, 6])
        rest = {"helpers": [6], "torch": 4}   # given cores have one hardware thread each: the last one takes the helpers
        self.assertEqual(host.plan(), {"service": 0, "workers": [2, 4, 6], **rest})
        self.assertEqual(host.plan(workers=2), {"service": 0, "workers": [2, 4], **rest})
        self.assertEqual(host.plan(workers=5), {"service": 0, "workers": [2, 4, 6, -1, -1], **rest})   # past the cores: unpinned
        self.assertEqual(host.plan(workers=3, pin=False),
                         {"service": None, "workers": [-1, -1, -1], "helpers": [], "torch": 4})
        self.assertEqual(Host(cores=[5]).plan(), {"service": 5, "workers": [], "helpers": [5], "torch": 1})
        unknown = Host(cores=[]).plan()   # the OS names no cores: nothing is pinned
        self.assertIsNone(unknown["service"])
        self.assertEqual(set(unknown["workers"]) - {-1}, set())
        self.assertEqual(unknown["helpers"], [])
        report = host.report()
        self.assertEqual(report["cores"], 4)
        self.assertEqual(set(memory_bytes()), {"total", "available", "binding"})
        self.assertNotIn("pool", report)   # nobody asked for the pool: no thread was started


class LibraryBuildTests(unittest.TestCase):
    def test_the_health_check_does_not_wait_for_the_librarys_build(self):
        # The report's first read of the cores builds the pool's library; an engine's health check (failures(), every
        # step) meanwhile answers at once instead of waiting for the compile.
        import threading
        from unittest import mock
        from crit_plugins import host as module
        host, started, go = Host(), threading.Event(), threading.Event()

        def building():
            started.set()
            go.wait(30)
            raise native.NativeUnavailable("no compiler here")
        with mock.patch.object(module, "pool_library", building):
            reading = threading.Thread(target=host.report)
            reading.start()
            self.assertTrue(started.wait(30))
            began = time.perf_counter()
            self.assertEqual(host.failures(), {})
            self.assertLess(time.perf_counter() - began, 5)
            go.set()
            reading.join(30)
        self.assertEqual(host.cores, [])
        self.assertEqual(host.report()["cores"], 0)


@unittest.skipUnless(buildable(), "no C++ compiler for native code built at load")
class PoolTests(unittest.TestCase):
    def test_the_pool_runs_every_task_of_a_batch_once_and_is_one_for_everyone(self):
        host = Host()
        self.addCleanup(host.close)
        pool = host.pool(workers=3, pin=False)
        self.assertIs(host.pool(), pool)
        self.assertIs(host.pool(workers=7), pool)   # the pool as it is serves whoever asks later
        hits = [0] * 400
        for n in (1, 7, 400):
            hits[:n] = [0] * n
            pool.run(n, lambda i: hits.__setitem__(i, hits[i] + 1))
            self.assertEqual(hits[:n], [1] * n)

        def fails(i):
            if i == 7:
                raise ValueError("task 7")
        with self.assertRaisesRegex(ValueError, "task 7"):
            pool.run(10, fails)
        nested = []
        pool.run(4, lambda i: pool.run(3, lambda j: nested.append((i, j))))   # a task's own batch runs on its thread
        self.assertEqual(sorted(nested), [(i, j) for i in range(4) for j in range(3)])
        stats = host.report()["pool"]
        self.assertEqual((stats["workers"], stats["cpus"]), (3, []))
        self.assertGreaterEqual(stats["batches"], 5)
        entry, handle = pool.native
        self.assertTrue(entry and handle)

    def test_the_process_has_one_host_whose_cores_the_os_names(self):
        host = current()
        self.assertIs(current(), host)
        cores = host.cores
        if cores:   # Linux: the plan pins the service to the first core and a worker to each other one
            plan = host.plan()
            self.assertEqual((plan["service"], plan["workers"], plan["torch"]), (cores[0], cores[1:], len(cores)))
            self.assertTrue(plan["helpers"] and not set(plan["helpers"]) & set(cores[:-1]))
            self.assertTrue({*cores, *plan["helpers"]} <= os.sched_getaffinity(0))


class LaneTests(unittest.TestCase):
    def test_a_lane_runs_its_work_on_its_own_threads_and_raises_what_failed(self):
        import gc
        import threading
        host = Host(cores=[0, 2])
        with host.background("test", "work", threads=3) as lane:
            gate = threading.Barrier(3)   # three tasks at once: each on a thread of its own
            names = set(lane.map(lambda _: (gate.wait(30), threading.current_thread().name)[1], range(3)))
            self.assertEqual(names, {"test/work-0", "test/work-1", "test/work-2"})
            self.assertEqual(host.report()["lanes"]["test/work"], {"threads": 3, "of": 3, "kind": "background"})
            with self.assertRaisesRegex(ValueError, "no such layer"):
                lane.submit(self.fail_with, ValueError("no such layer")).result(30)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            lane.submit(int)
        self.assertEqual(host.report()["lanes"]["test/work"]["threads"], 0)
        once = host.background("test", "once")
        self.assertEqual(once.once(sum, [1, 2]).result(30), 3)
        once._alive[0].join(30)
        self.assertFalse(once._alive[0].is_alive())   # its thread ended with its task
        left = host.readers("test", "left", 1)        # a lane its owner lets go of ends its thread
        thread = left.submit(threading.current_thread).result(30)
        del left
        gc.collect()
        thread.join(30)
        self.assertFalse(thread.is_alive())

    def test_a_closed_lane_finishes_its_work_or_drops_it(self):
        import threading
        host, go, ran = Host(cores=[0, 2]), threading.Event(), []
        lane = host.background("test", "queue")
        lane.submit(go.wait, 30)
        kept = lane.submit(ran.append, 1)
        lane.shutdown(wait=False)
        go.set()
        kept.result(30)
        self.assertEqual(ran, [1])
        go.clear()
        lane = host.background("test", "dropped")
        lane.submit(go.wait, 30)
        dropped = lane.submit(ran.append, 2)
        lane.shutdown(wait=False, cancel_futures=True)
        go.set()
        lane.close()
        self.assertTrue(dropped.cancelled())
        self.assertEqual(ran, [1])

    def test_a_lanes_task_runs_with_its_callers_engine_policy(self):
        from crit_plugins import policy
        with policy.Policy().active() as mine, Host(cores=[0, 2]).background("test", "policy") as lane:
            self.assertIs(lane.submit(policy.current).result(30), mine)

    @staticmethod
    def fail_with(error):
        raise error


@unittest.skipUnless(buildable() and hasattr(os, "sched_getaffinity"), "no C++ compiler, or an OS that pins no threads")
class YieldTests(unittest.TestCase):
    def test_background_work_leaves_the_workers_cores_while_batches_run_and_comes_back(self):
        import threading
        host = current()
        pool, plan = host.pool(), host.plan()
        if len(host.cores) < 2:
            self.skipTest("one core")
        everywhere, stop = os.sched_getaffinity(0), threading.Event()
        self.addCleanup(stop.set)
        tids = {}

        def spin(kind):
            tids[kind] = threading.get_native_id()
            while not stop.is_set():
                sum(range(1000))
        with host.background("test", "spin") as computing, host.readers("test", "wait", 1) as reading:
            computing.submit(spin, "computing")
            reading.submit(spin, "reading")
            self.until(lambda: len(tids) == 2 and os.sched_getaffinity(tids["computing"]) == everywhere)
            pool.run(8, lambda i: None)   # the batch's publisher moves it before the batch runs
            self.assertEqual(os.sched_getaffinity(tids["computing"]), set(plan["helpers"]))
            self.assertEqual(os.sched_getaffinity(tids["reading"]), everywhere)
            self.assertGreaterEqual(host.report()["helpers"]["moved"], 1)
            self.until(lambda: os.sched_getaffinity(tids["computing"]) == everywhere)   # none came for 50 ms
            stop.set()

    def test_native_code_starts_its_threads_through_the_host(self):
        from crit_plugins.host import INCLUDE
        host = current()
        source = """
#include "threads.h"
#include <atomic>
#include <unistd.h>
#include <sys/syscall.h>
extern "C" long run_helper(void* start, void* join) {
    using namespace crit::host;
    std::atomic<long> tid{0};
    Helper one(ThreadsRef{reinterpret_cast<ThreadsRef::Start>(start), reinterpret_cast<ThreadsRef::Join>(join)},
               Role::background, [&] { tid = syscall(SYS_gettid); });
    Helper moved(std::move(one));
    moved.join();
    return tid;
}
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "helper.cpp"
            path.write_text(source, encoding="utf-8")
            lib = native.library("crit_test_helper", [path], [INCLUDE])
            lib.run_helper.restype, lib.run_helper.argtypes = ctypes.c_long, [ctypes.c_void_p, ctypes.c_void_p]
            tid = lib.run_helper(*host.native_threads)
        self.assertGreater(tid, 0)
        self.assertNotEqual(tid, os.getpid())
        self.assertEqual(host.report()["helpers"]["computing"], 0)   # it left as it ended

    def until(self, held, seconds=10):
        end = time.monotonic() + seconds
        while not held():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)


class PriceTests(unittest.TestCase):
    def test_a_price_is_a_devices_streams(self):
        with self.assertRaisesRegex(ValueError, "CUDA stream"):
            current().price("cpu", {"nothing": lambda: None})

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "no CUDA device")
    def test_ways_are_priced_in_turns_by_what_they_add_to_the_stream(self):
        x, turns = torch.zeros(2048, 2048, device="cuda"), []

        def products(name, n):
            def way():
                turns.append(name)
                for _ in range(n):
                    x @ x
            return way
        found = current().price("cuda", {"one": products("one", 1), "eight": products("eight", 8)}, trials=8)
        self.assertEqual(turns[:4], ["one", "eight", "eight", "one"])   # every way is first as often as the others
        self.assertEqual({name: price["trials"] for name, price in found.items()}, {"one": 8, "eight": 8})
        self.assertGreater(found["eight"]["us"], 4 * found["one"]["us"])
        self.assertTrue(all(price["low"] <= price["us"] <= price["high"] for price in found.values()))


@unittest.skipUnless(buildable() and torch is not None and torch.cuda.is_available(), "no CUDA device and compiler")
class HandoffTests(unittest.TestCase):
    def test_a_captured_post_and_join_is_answered_by_the_host_on_every_replay(self):
        host = current()
        try:
            joins = host.joins("cuda")
        except native.NativeUnavailable as error:
            self.skipTest(f"Core's handoff does not build here: {error}")
        self.assertIn(joins["choice"], ("stream_wait", "device_poll"))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "serve.cpp"
            source.write_text(SERVE, encoding="utf-8")
            lib = native.library("crit_test_serve", [source])
            served = ctypes.c_uint64(0)
            handoff = host.handoff("cuda", "test", "triple", 2, 64, ctypes.cast(lib.serve_triple, ctypes.c_void_p).value,
                                   ctypes.addressof(served))
            self.addCleanup(handoff.close)
            self.assertEqual(handoff.join_kind, joins["choice"])
            self.assertEqual(host.report()["handoffs"]["test/triple"]["slots"], 2)
            # Mapped memory: the payload's device address is its host address too.
            payload = (ctypes.c_uint32 * 2).from_address(handoff.words(0)[3])
            graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
            payload[0] = 1
            with torch.cuda.stream(stream):
                handoff.post(0)   # the join's path once outside the capture
                handoff.join(0)
            stream.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                handoff.post(0)
                handoff.join(0)
                handoff.skip(1)   # a slot the device answers itself
                handoff.join(1)
            for value in (5, 6, 7):
                payload[0], payload[1] = value, 0
                graph.replay()
                torch.cuda.synchronize()
                self.assertEqual(payload[1], 3 * value + 1)
            self.assertEqual((served.value, handoff.served(), handoff.failed()), (4, 4, False))
            payload[0] = 0   # the handler fails: the join still completes, and the handoff says so
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(handoff.failed())
            self.assertIn("no input", handoff.error())
            handoff.close()
            self.assertNotIn("handoffs", host.report())
            # A job that runs past the service's budget: the watch fails the handoff and the device stops waiting
            # long before the job returns.
            slow = host.handoff("cuda", "test", "slow", 1, 64, ctypes.cast(lib.serve_triple, ctypes.c_void_p).value,
                                ctypes.addressof(served))
            self.addCleanup(slow.close)
            self.addCleanup(host.job_budget, 20000)
            host.job_budget(100)
            self.assertEqual(host.report()["service"]["job_budget_ms"], 100)
            payload = (ctypes.c_uint32 * 2).from_address(slow.words(0)[3])
            payload[0], payload[1] = 77, 0
            started = time.perf_counter()
            with torch.cuda.stream(stream):
                slow.post(0)
                slow.join(0)
            stream.synchronize()
            waited = time.perf_counter() - started
            self.assertLess(waited, 0.5)
            self.assertTrue(slow.failed())
            self.assertIn("job budget", slow.error())
            time.sleep(0.7)   # the job returns late: nothing counts it as served
            self.assertEqual(slow.served(), 0)
            slow.close()
            self.assertEqual(host.report()["native"]["crit_host_handoff"]["source"], "built")


if __name__ == "__main__":
    unittest.main()
