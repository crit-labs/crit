"""crit_kernels.sweep's table choice and crit_kernels.build's lookups, without a GPU: a structure's declared lengths
are swept as part of its shapes, one order group serves every length and row count, the speed knobs follow the length,
and tunings without length ranges load and look up as before."""
import json

import pytest

from crit_kernels import build as kbuild
from crit_kernels import sweep

MANIFEST = {
    "id": "toy",
    "structures": {
        "s": {
            "key": ["D"],
            "lengths": {"field": "N", "values": [4096, 32768]},
            "rows": [1, 64],
            "tune_rows": [1, 16],
            "knobs": {"CHUNK": {"values": [0, 256], "default": 0, "order": True},
                      "STAGES": {"values": [0, 3], "default": 0}},
        }
    },
}


def _results(times):
    """times[(N, rows, CHUNK, STAGES)] -> the sweep's results dict for shape D 64."""
    return {("s", (64, n), r, json.dumps({"CHUNK": c, "STAGES": st}, sort_keys=True)): t
            for (n, r, c, st), t in times.items()}


def _times():
    # CHUNK 256 wins at 4K, 0 at 32K (by more); STAGES 3 wins at 4K, 0 at 32K
    t = {}
    for n in (4096, 32768):
        for r in (1, 16):
            for c in (0, 256):
                for st in (0, 3):
                    base = 10.0 if n == 4096 else 100.0
                    base *= 0.9 if (c == 256) == (n == 4096) else (1.0 if n == 4096 else 1.5)
                    base *= 0.95 if (st == 3) == (n == 4096) else 1.0
                    t[(n, r, c, st)] = base
    return t


def test_declared_lengths_are_swept_as_shapes():
    spec = MANIFEST["structures"]["s"]
    assert sweep._at_lengths(spec, [{"D": 64}]) == [{"D": 64, "N": 4096}, {"D": 64, "N": 32768}]
    assert sweep._at_lengths(spec, [{"D": 64, "N": 7}]) == [{"D": 64, "N": 7}]
    assert sweep._fields(spec) == ["D", "N"]
    assert sweep._fields({"key": ["D"]}) == ["D"]


def test_a_given_shape_without_a_field_of_the_key_is_refused_by_name():
    with pytest.raises(ValueError, match='mma-rows: decode-tile is tuned by weights, N, K; .* gives no weights$'):
        sweep.sweep("mma-rows", shapes={"decode-tile": [{"N": 64, "K": 64, "format": "nvfp4"}]},
                    structures=["decode-tile"], log=lambda line: None)


def test_one_order_group_for_every_length_and_speed_knobs_by_length():
    shapes = {"s": sweep._at_lengths(MANIFEST["structures"]["s"], [{"D": 64}])}
    tuning, report = sweep.choose(MANIFEST, ["s"], shapes, _results(_times()), {}, {"s": object()}, orders=True)
    t = tuning["structures"]["s"]
    picked = [t["configs"][e["config"]] for e in t["table"]]
    assert len({c["CHUNK"] for c in picked}) == 1            # one order group (CHUNK 0: 32K loses least overall)
    assert picked[0]["CHUNK"] == 0
    by_length = {tuple(e["length"]): t["configs"][e["config"]]["STAGES"] for e in t["table"]}
    edge = int((4096 * 32768) ** 0.5)
    assert by_length == {(0, edge): 3, (edge + 1, 1 << 62): 0}
    assert {e["length"] for e in report["structures"]["s"]} == {4096, 32768}
    # the build's lookups: the Python tuning module and the CUDA header take the length
    checked = kbuild.check_tuning(MANIFEST, tuning)
    ns = {}
    exec(kbuild.tuning_module(MANIFEST, checked), ns)
    assert ns["knobs"]("s", {"D": 64}, 1, 4160)["STAGES"] == 3
    assert ns["knobs"]("s", {"D": 64}, 1, 32832)["STAGES"] == 0
    assert ns["knobs"]("s", {"D": 64}, 1)["STAGES"] == 3          # no length: the first entry that holds
    header = kbuild.tuning_header(MANIFEST, checked)
    assert "int rows, long long length = -1)" in header and f"{edge}" in header


def test_a_tuning_without_lengths_loads_and_holds_for_every_length():
    old = {"schema": kbuild.TUNING_SCHEMA, "kernel": "toy",
           "structures": {"s": {"configs": [{"CHUNK": 0, "STAGES": 0}, {"CHUNK": 256, "STAGES": 3}],
                                "table": [{"key": {"D": 64}, "rows": [1, 64], "config": 1}]}}}
    checked = kbuild.check_tuning(MANIFEST, old)
    ns = {}
    exec(kbuild.tuning_module(MANIFEST, checked), ns)
    for length in (None, 1, 1 << 40):
        assert ns["knobs"]("s", {"D": 64}, 8, length) == {"CHUNK": 256, "STAGES": 3}
    assert "{0, 64, 1, 64, 1, 0, 4611686018427387904}" in kbuild.tuning_header(MANIFEST, checked)


def test_a_first_launch_compiles_every_knob_set_its_shape_key_can_read():
    tuning = {"schema": kbuild.TUNING_SCHEMA, "kernel": "toy",
              "structures": {"s": {"configs": [{"CHUNK": 0, "STAGES": 0}, {"CHUNK": 256, "STAGES": 3},
                                               {"CHUNK": 256, "STAGES": 0}],
                                   "table": [{"key": {"D": 64}, "rows": [1, 8], "config": 1},
                                             {"key": {"D": 128}, "rows": [1, 8], "config": 2},
                                             {"key": None, "rows": [9, 64], "config": 2}]}}}
    ns = {}
    exec(kbuild.tuning_module(MANIFEST, kbuild.check_tuning(MANIFEST, tuning)), ns)
    knobs, variants, launch = ns["knobs"], ns["variants"], ns["launch"]
    assert variants("s", {"D": 64}) == [{"CHUNK": 0, "STAGES": 0}, {"CHUNK": 256, "STAGES": 3},
                                        {"CHUNK": 256, "STAGES": 0}]
    assert variants("s", {"D": 32}) == [{"CHUNK": 0, "STAGES": 0}, {"CHUNK": 256, "STAGES": 0}]

    class Kernel:   # a Triton kernel's run(): one compiled object a specialization, launched unless warming
        def __init__(self):
            self.compiled, self.launched = {}, []

        def run(self, *args, grid, warmup, **options):
            if not warmup:
                self.launched.append((grid, args, options))
            return self.compiled.setdefault((args, tuple(options.items())), object())

    kernel = Kernel()
    call = lambda k: ((4 if k["CHUNK"] else 1,), ("x", k["CHUNK"] or 1024), dict(STAGES=k["STAGES"] or 2))
    key = {"D": 64}
    launch(kernel, "s", key, knobs("s", key, 4), call)
    assert kernel.launched == [((4,), ("x", 256), {"STAGES": 3})]     # the call's own knobs, launched once
    assert len(kernel.compiled) == 3                                  # and the key's two other knob sets, compiled
    for rows in (4, 32, 500):
        launch(kernel, "s", key, knobs("s", key, rows), call)
    assert len(kernel.compiled) == 3 and len(kernel.launched) == 4    # another row count compiles nothing
    ns["SELECTED"]["s"] = 1                                           # a sweep's selection: that configuration alone
    assert variants("s", key) == [{"CHUNK": 256, "STAGES": 3}]


def test_without_lengths_the_table_is_as_before():
    manifest = json.loads(json.dumps(MANIFEST))
    del manifest["structures"]["s"]["lengths"]
    times = {k: v for k, v in _times().items() if k[0] == 4096}
    results = {("s", (64,), r, json.dumps({"CHUNK": c, "STAGES": st}, sort_keys=True)): t
               for (_, r, c, st), t in times.items()}
    tuning, report = sweep.choose(manifest, ["s"], {"s": [{"D": 64}]}, results, {}, {"s": object()}, orders=True)
    table = tuning["structures"]["s"]["table"]
    assert table == [{"key": {"D": 64}, "rows": [1, 64], "config": 1}]
    assert tuning["structures"]["s"]["configs"][1] == {"CHUNK": 256, "STAGES": 3}
    assert all("length" not in e for e in report["structures"]["s"])


def test_the_table_keeps_the_summation_order_and_reports_a_faster_one():
    """An order knob changes the engine's results: the sweep's table leaves it at its default and takes the fastest
    speed knobs of that order; the faster order is named, with what it saves, and its table is a separate one."""
    manifest = json.loads(json.dumps(MANIFEST))
    del manifest["structures"]["s"]["lengths"]
    results = {("s", (64,), r, json.dumps({"CHUNK": c, "STAGES": st}, sort_keys=True)): t
               for (n, r, c, st), t in _times().items() if n == 4096}
    given = (manifest, ["s"], {"s": [{"D": 64}]}, results, {}, {"s": object()})
    tuning, report = sweep.choose(*given)
    picked = [tuning["structures"]["s"]["configs"][e["config"]] for e in tuning["structures"]["s"]["table"]]
    assert picked == [{"CHUNK": 0, "STAGES": 3}]
    assert kbuild.changed_orders(manifest, tuning) == {}
    other, faster = sweep.choose(*given, orders=True)
    orders = kbuild.changed_orders(manifest, other)
    assert orders == {"s": {"CHUNK": {"default": 0, "tuned": [256]}}}
    sweep._reordered(report, faster, orders)
    for entry in report["structures"]["s"]:
        assert entry["config"] == {"CHUNK": 0, "STAGES": 3}
        assert entry["reordered"] == {"config": {"CHUNK": 256, "STAGES": 3}, "tuned_us": 8.55, "saves": 0.1}
    # a shape only another order runs keeps the defaults
    only = {k: t for k, t in results.items() if json.loads(k[3])["CHUNK"] == 256}
    assert sweep.choose(manifest, ["s"], {"s": [{"D": 64}]}, only, {}, {"s": object()})[0]["structures"]["s"] == {
        "configs": [{"CHUNK": 0, "STAGES": 0}], "table": []}
    # entries a shipped table filled in are the untuned build's own order, not a change
    assert kbuild.changed_orders(manifest, dict(other, shipped={"s": [{"D": 64}]})) == {}


def test_a_stop_while_measuring_ends_the_measuring_not_the_sweep():
    """SIGINT while measuring is caught and restored after; the sweep then writes what it measured."""
    import os
    import signal
    before = signal.getsignal(signal.SIGINT)
    stop = sweep._Stop()
    os.kill(os.getpid(), signal.SIGINT) if os.name != "nt" else stop._stop()
    assert stop.now
    stop.restore()
    assert signal.getsignal(signal.SIGINT) is before


def test_a_stop_during_the_builds_ends_them_and_writes_the_defaults_table(tmp_path, monkeypatch):
    """SIGTERM or Ctrl+C while the configurations build: the builds not started are cancelled, nothing is measured,
    and the table of every structure's defaults is written, its report saying how far the builds got."""
    import threading
    import torch
    from concurrent.futures import ThreadPoolExecutor
    stops, calls, lock = [], [], threading.Lock()

    class Stop(sweep._Stop):
        def __init__(self):
            super().__init__()
            stops.append(self)

    def build_one(args):
        with lock:
            calls.append(args)
            if len(calls) == 1:
                stops[0]._stop()   # the stop's signal arrives during the first build
        return args[1], None

    monkeypatch.setattr(sweep, "_Stop", Stop)
    monkeypatch.setattr(sweep, "_build_one", build_one)
    monkeypatch.setattr(sweep, "ProcessPoolExecutor",
                        lambda max_workers, initializer, mp_context=None: ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(sweep, "_measure_build", lambda *a, **k: (_ for _ in ()).throw(AssertionError("measured")))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "test device")
    monkeypatch.setattr(kbuild, "device_arch", lambda: ("sm_120", "12.0"))
    shapes = {"gemm": [{"N": 4096, "K": 4096, "format": "Q4_K"}]}
    tuning, report = sweep.sweep("gguf-rows", shapes=shapes, structures=["gemm"], out=tmp_path, chunk=4, log=lambda *_: None)
    assert len(calls) == 1   # one build ran, the rest were cancelled
    assert tuning["structures"]["gemm"] == {"configs": [kbuild.defaults(kbuild.find("gguf-rows")[1], "gemm")], "table": []}
    reasons = set(report["dropped"].values())
    assert len(reasons) == 1 and "the sweep was stopped (1 of" in reasons.pop()
    assert json.loads((tmp_path / "gguf-rows.json").read_text())["structures"]["gemm"]["table"] == []


def _pipeline(monkeypatch, stop_after=None):
    """_measure_all over three builds a thread pool finishes one at a time (each waits for its gate), with fakes for
    the GPU: what was timed, in what order, and whether the GPU lock was held then."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    events, lock_held = [], []
    gates = [threading.Event() for _ in range(3)]
    plan = [("s", [], [(0, {"K": 0})]), ("s", [{"K": 1}], [(1, {"K": 1})]), ("s", [{"K": 2}], [(1, {"K": 2})])]

    class Handle:
        def __init__(self):
            lock_held.append(True)

        def close(self):
            lock_held.append(False)

    def build(i):
        gates[i].wait(10)
        events.append(("built", i))
        return {"s": plan[i][1]}, ("does not compile" if i == 2 else None)

    def measure(kernel_id, root, manifest, item, benches, shape_sets, results, dropped, where, timer, torch,
                measured=None, only=None, modules=None):
        i = plan.index(item)
        events.append(("timed", i, lock_held[-1]))
        if all(("s", json.dumps(c, sort_keys=True)) in dropped for _, c in item[2]):
            return
        results[("s", (1,), 1, json.dumps(item[2][0][1], sort_keys=True))] = 1.0
        if i + 1 < len(gates):
            gates[i + 1].set()   # the next build finishes only once this one was timed: timing does not wait on all

    stopped = sweep._Stop()
    if stop_after is not None:
        def measure_then_stop(*args, **kwargs):
            measure(*args, **kwargs)
            if len([e for e in events if e[0] == "timed"]) == stop_after:
                stopped._stop()
        monkeypatch.setattr(sweep, "_measure_build", measure_then_stop)
    else:
        monkeypatch.setattr(sweep, "_measure_build", measure)
    monkeypatch.setattr(kbuild, "load", lambda *a, **k: "module")
    monkeypatch.setattr(sweep, "_lock", lambda path: Handle())
    monkeypatch.setattr(sweep, "Timer", lambda *a: "timer")
    monkeypatch.setattr(sweep, "choose", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(sweep, "_confirm", lambda *a: events.append(("confirmed", lock_held[-1])))
    monkeypatch.setattr(sweep, "_yardsticks", lambda *a: {})
    results, dropped = {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(build, i): i for i in range(3)}

        def built(future, result):
            if result[1]:
                for _, c in plan[futures[future]][2]:
                    dropped[("s", json.dumps(c, sort_keys=True))] = result[1]
        gates[0].set()
        found = sweep._measure_all("toy", None, "lock", None, 3, 25, {}, plan, ["s"], {"s": []}, {}, results, dropped,
                                   {}, stopped, lambda *_: None, pool, futures, None, built)
        for gate in gates:
            gate.set()
    return found, events, results, dropped


def test_each_build_is_timed_as_it_finishes_under_the_lock(monkeypatch):
    """The sweep times a build's configurations as soon as that build finishes, not after every build: build 1 only
    finishes once build 0 was timed. Timing and the confirmation hold the GPU lock; a build that failed is not timed."""
    (builds, finished), events, results, dropped = _pipeline(monkeypatch)
    assert (builds, finished) == (3, 3)
    assert events[:4] == [("built", 0), ("timed", 0, True), ("built", 1), ("timed", 1, True)]
    assert ("timed", 2, True) in events and events[-1] == ("confirmed", True)
    assert len(results) == 2 and set(dropped.values()) == {"does not compile"}


def test_a_stop_while_builds_run_keeps_what_was_timed(monkeypatch):
    """A stop after the first build was timed ends the builds; the table is chosen from that build's timings and the
    rest is recorded as not measured, saying how many builds were done."""
    (builds, finished), events, results, dropped = _pipeline(monkeypatch, stop_after=1)
    assert len(results) == 1 and ("confirmed", True) not in events
    assert finished <= 2 and builds == 3
    assert all("the sweep was stopped" in why and "builds built" in why for why in dropped.values())
    assert len(dropped) == 2


class _Valid:
    """A bench whose STAGES 3 does not run 256-wide heads and whose CONVERT runs only over 8-bit pages; variants by
    page kind."""

    def valid_for(self, knobs, shape):
        return not (knobs["STAGES"] == 3 and shape["D"] == 256) and not (knobs["CONVERT"] and shape["kind"] == "bf16")

    def variants(self, shape):
        return [{"KIND": {"bf16": 0, "fp8": 1}[shape["kind"]]}]


VALID = {"id": "toy2", "structures": {"s": {"key": ["D"], "knobs": {
    "STAGES": {"values": [0, 3], "default": 0}, "CONVERT": {"values": [0, 1], "default": 0}}}}}


def test_a_row_of_the_library_comparison_ends_its_graphs_before_the_next_captures(monkeypatch):
    # torch frees the capture stream's cuBLAS workspaces when any graph captured on it is destroyed: one destroyed after
    # the next row's capture left that row's graph writing freed memory.
    import torch
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(sweep.kbuild, "select", lambda *a: None)
    live, at_capture = [], []

    class Replay:
        def __init__(self):
            live.append(id(self))

        def __del__(self):
            live.remove(id(self))

    class Timer:
        def graph_of(self, fn):
            at_capture.append(len(live))
            return Replay()

        def __call__(self, replay):
            return 2.0

    class Bench:
        def inputs(self, shape, rows, device):
            return rows

        def yardstick(self, state):
            return lambda: None

    manifest = {"structures": {"s": {"key": ["N"], "tune_rows": [1, 32, 64], "yardstick": {"library": "l"}}}}
    report = {"structures": {"s": [{"shape": {"N": 8}, "rows": r, "config": {"A": 1}} for r in (1, 32, 64)]}}
    found = sweep._yardsticks(manifest, ["s"], {"s": [{"N": 8}]}, {"s": Bench()}, Timer(), report,
                              {("s", json.dumps({"A": 1})): ("module", 0)})
    assert found == {("s", (8,), r): (2.0, "graph", 2.0) for r in (1, 32, 64)}
    assert at_capture == [0, 1] * 3


def test_configurations_that_run_no_shape_are_not_built():
    shapes = [{"D": 256, "kind": "bf16"}, {"D": 256, "kind": "fp8"}]
    found = sweep.configurations(VALID, "s")
    kept, left = sweep.runnable(VALID, "s", found, _Valid(), shapes)
    assert left == 2 and kept == [{"STAGES": 0, "CONVERT": 0}, {"STAGES": 0, "CONVERT": 1}]
    # the defaults are built even where they run nothing (index 0 of every build), a bench without valid_for keeps all
    kept, _ = sweep.runnable(VALID, "s", found, _Valid(), [{"D": 256, "kind": "bf16"}][:0])
    assert kept == [{"STAGES": 0, "CONVERT": 0}]
    assert sweep.runnable(VALID, "s", found, object(), shapes) == (found, 0)


def test_a_mixed_kernels_builds_compile_only_the_variants_their_configurations_run():
    shapes = [{"D": 128, "kind": "bf16"}, {"D": 128, "kind": "fp8"}]
    bench = _Valid()
    variants = sweep._variants(bench, shapes)
    assert variants == [{"KIND": 0}, {"KIND": 1}]
    found = sweep.configurations(VALID, "s")
    needs = {json.dumps(c, sort_keys=True): sweep._needs(bench, c, shapes, variants) for c in found}
    assert needs[json.dumps({"STAGES": 3, "CONVERT": 1}, sort_keys=True)] == (1,)       # fp8 pages only
    assert needs[json.dumps({"STAGES": 3, "CONVERT": 0}, sort_keys=True)] == (0, 1)
    chunks = sweep._chunks(VALID, "s", found, 8, lambda c: needs[json.dumps(c, sort_keys=True)])
    # the defaults first, with those that run both kinds; the CONVERT ones (fp8 only) share a build of their own
    assert [[c for _, c in indices] for _, indices in chunks] == [
        [{"STAGES": 0, "CONVERT": 0}, {"STAGES": 3, "CONVERT": 0}],
        [{"STAGES": 0, "CONVERT": 1}, {"STAGES": 3, "CONVERT": 1}]]
    assert [i for i, _ in chunks[1][1]] == [1, 2]          # their indices in their build (0 is the defaults)
    # without groups: one build in kernel.json's order, as before
    assert [[c for _, c in indices] for _, indices in sweep._chunks(VALID, "s", found, 8)] == [found]


def test_configurations_that_compile_alike_are_next_to_each_other():
    manifest = {"id": "toy3", "structures": {"s": {"knobs": {
        "CHUNK": {"values": [0, 128, 256], "default": 0},
        "WARPS": {"values": [4, 8], "default": 4},
        "RAMP": {"values": [0, 1], "default": 0}}}}}

    class Bench:
        runtime = ("CHUNK", "RAMP")
    found = sweep.configurations(manifest, "s", Bench())
    assert len(found) == 12
    # the compiled knob (WARPS) varies slowest: a build of six holds one compiled tile
    assert [c["WARPS"] for c in found] == [4] * 6 + [8] * 6
    assert [(c["CHUNK"], c["RAMP"]) for c in found[:6]] == [(0, 0), (0, 1), (128, 0), (128, 1), (256, 0), (256, 1)]
    # a bench that names none: kernel.json's product order, as before
    assert [c["WARPS"] for c in sweep.configurations(manifest, "s")[:4]] == [4, 4, 8, 8]


def test_a_configuration_compiles_only_for_the_key_values_its_table_names():
    """crit_reachable_<S>_<field>: the CUDA header says which configurations the lookup can answer for a key value,
    so a kernel instantiated per value (a weight format) compiles only those; every one in a sweep build."""
    manifest = {"id": "toy", "structures": {"s": {"key": ["W", "D"], "rows": [1, 64],
                                                  "knobs": {"CHUNK": {"values": [0, 256, 512], "default": 0}}}}}
    tuning = {"schema": kbuild.TUNING_SCHEMA, "kernel": "toy",
              "structures": {"s": {"configs": [{"CHUNK": 0}, {"CHUNK": 256}, {"CHUNK": 512}],
                                   "table": [{"key": {"W": 1, "D": 64}, "rows": [1, 8], "config": 1},
                                             {"key": {"W": 2, "D": 64}, "rows": [1, 8], "config": 2},
                                             {"key": {"W": 3, "D": 64}, "rows": [9, 64], "config": 2}]}}}
    checked = kbuild.check_tuning(manifest, tuning)
    header = kbuild.tuning_header(manifest, checked)
    weights = header[header.index("crit_reachable_s_W("):]
    weights = weights[:weights.index("}\n") + 1]
    assert "case 0: return true;" in weights
    assert "case 1: return value == 1;" in weights
    assert "case 2: return value == 2 || value == 3;" in weights
    assert "crit_reachable_s_D(" in header
    # an entry for every key reaches every value; a sweep build reaches every configuration
    tuning["structures"]["s"]["table"].append({"key": None, "rows": [1, 64], "config": 1})
    header = kbuild.tuning_header(manifest, kbuild.check_tuning(manifest, tuning))
    assert "case 1: return true;" in header
    swept = kbuild.tuning_header(manifest, checked, sweep=True)
    assert "case 1:" not in swept and "  return true;" in swept


def _faulting_device(conn, spec):
    """A measuring process (sweep._device_main's protocol) whose configurations with "fault" kill it mid-call, as a
    sticky illegal memory access did, and with "lost" report the lost device first."""
    import os
    conn.send(("ready",))
    while True:
        message = conn.recv()
        if message[0] == "measure":
            _, item, dropped = message
            s, _, indices = item
            for _, c in indices:
                cj = json.dumps(c, sort_keys=True)
                if (s, cj) in dropped:
                    continue
                conn.send(("starting", s, cj))
                if c.get("fault"):
                    os._exit(1)
                if c.get("lost"):
                    conn.send(("fault", s, cj, "{'N': 64} rows 32", "AcceleratorError: an illegal memory access"))
                    return
                conn.send(("measured", s, cj, {(s, (64,), 1, cj): 1.0}, {}))
            conn.send(("done",))
        elif message[0] == "finish":
            conn.send(("finished", message[1], {}))
        else:
            return


def test_a_configuration_that_breaks_the_device_is_dropped_and_the_sweep_goes_on():
    """An illegal memory access is sticky: in the sweep's own process it failed every later configuration and ended
    the sweep. The GPU side runs in a process of its own: the faulting configuration is dropped with the fault, the
    process is replaced, and the rest are measured, none twice."""
    configs = [{"K": 0}, {"K": 1, "fault": True}, {"K": 2}, {"K": 3, "lost": True}, {"K": 4}]
    plan = [("s", configs[1:], list(enumerate(configs)))]
    lines = []
    device = sweep._DeviceProcess({"kernel_id": "toy"}, lines.append, target=_faulting_device)
    device.start()
    results, dropped, library = {}, {}, {}
    try:
        device.measure(plan[0], results, dropped)
        device.finish(results, dropped, library)
    finally:
        device.close()
    measured = {json.loads(k[3])["K"] for k in results}
    assert measured == {0, 2, 4}
    assert device.started == 3
    faults = {json.loads(cj)["K"]: why for (_, cj), why in dropped.items()}
    assert set(faults) == {1, 3}
    assert "died" in faults[1] and "illegal memory access" in faults[3] and "rows 32" in faults[3]
    assert any("re-timed" in line for line in lines)


class _Runtime:
    """A bench whose CHUNK is read at run time."""
    runtime = ("CHUNK",)


RUNTIME = {"id": "toy3", "structures": {"s": {"key": ["D"], "tune_rows": [1, 64], "knobs": {
    "WARPS": {"values": [0, 2, 4, 8], "default": 0}, "CHUNK": {"values": [0, 128, 256], "default": 0, "order": True}}}}}


def test_runtime_knobs_are_timed_over_the_fastest_compiled_configurations(monkeypatch):
    """A structure's runtime knobs (a split's positions: the same compiled code) are timed in a second stage, over
    the compiled configurations among the fastest at some shape and row count: every compiled configuration is still
    timed, and every runtime value is, over those (the product of both took hours for paged-kv-attention)."""
    bench = _Runtime()
    configs = sweep.configurations(RUNTIME, "s", bench)
    assert len(configs) == 12
    first = [c for c in configs if not sweep.deferred(RUNTIME, "s", c, bench)]
    assert [c["WARPS"] for c in first] == [0, 2, 4, 8] and all(c["CHUNK"] == 0 for c in first)
    # relative sums: WARPS 8 3 + 1, WARPS 4 1 + 3.5, WARPS 2 4 + 4; top 2: WARPS 8 and 4, and the defaults' (WARPS 0)
    times = {(1, 0): 5.0, (1, 2): 4.0, (1, 4): 1.0, (1, 8): 3.0, (64, 0): 9.0, (64, 2): 8.0, (64, 4): 7.0, (64, 8): 2.0}
    results = {("s", (64,), r, json.dumps({"CHUNK": 0, "WARPS": w}, sort_keys=True)): t for (r, w), t in times.items()}
    picks = sweep.runtime_picks(RUNTIME, ["s"], {"s": [{"D": 64}]}, results, {"s": bench}, top=2)
    assert {json.loads(c)["WARPS"] for c in picks["s"]} == {0, 4, 8}
    # The second stage builds only those: two more runtime values for each of the three picked, none of WARPS 2's.
    later = {"s": [c for c in configs if sweep.deferred(RUNTIME, "s", c, bench)]}
    second = sweep.second_stage(RUNTIME, later, picks, {"s": bench}, chunk=4)
    built = sorted((c["WARPS"], c["CHUNK"]) for _, _, indices in second for _, c in indices)
    assert built == [(0, 128), (0, 256), (4, 128), (4, 256), (8, 128), (8, 256)]
    assert [len(group) for _, group, _ in second] == [4, 2]   # in builds of `chunk`, the defaults built into each


def test_a_triton_build_compiles_in_the_pool_without_launching(monkeypatch):
    """_precompile, the build pool's compile of a Triton build: every configuration's calls on each shape it runs and
    tuned row count go through Triton as compiles (warmup), not launches; a call that fails is left to the timing
    process; Triton's launches are restored after."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")   # a host runner without CUDA has no Triton
    from triton.runtime.jit import JITFunction
    seen = []

    def recorded(self, *call, grid, warmup, **kwargs):
        seen.append(("triton", warmup))

    class Bench:
        def valid_for(self, knobs, shape):
            return not (knobs["K"] == 2 and shape["D"] == 128)

        def inputs(self, shape, rows, device):
            return (shape["D"], rows)

        def run(self, module, state):
            seen.append(("run", module.selected, state))
            JITFunction.run(None, grid=(1,), warmup=False)
            if state == (128, 16):
                raise RuntimeError("an output read before it was computed")

    class Module:
        selected = None
    module = Module()
    monkeypatch.setattr(JITFunction, "run", recorded)
    monkeypatch.setattr(kbuild, "find", lambda *a: (None, None))
    monkeypatch.setattr(kbuild, "load", lambda *a, **k: module)
    monkeypatch.setattr(kbuild, "select", lambda m, s, i: setattr(m, "selected", i))
    monkeypatch.setattr(sweep, "_bench_class", lambda *a: Bench())
    for name in ("set_per_process_memory_fraction", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    manifest = {"structures": {"s": {"bench": "bench.py:Bench", "tune_rows": [1, 16]}}}
    item = ("s", [{"K": 2}], [(0, {"K": 0}), (1, {"K": 2})])
    got = sweep._precompile(("toy", None, manifest, item, [{"D": 64}, {"D": 128}], 0.1))
    assert got == ([{"K": 2}], None)
    runs = [e[1:] for e in seen if e[0] == "run"]
    assert runs == [(0, (64, 1)), (0, (64, 16)), (0, (128, 1)), (0, (128, 16)), (1, (64, 1)), (1, (64, 16))]
    assert {e for e in seen if e[0] == "triton"} == {("triton", True)}   # compiles only
    assert JITFunction.run is recorded and module.selected == -1



def test_the_runtime_stage_takes_the_lowest_summed_relative_times():
    """The second stage takes the RUNTIME_TOP compiled configurations of the lowest sum over the points of their time
    relative to the fastest there (and the defaults'), not every point's fastest: one fastest at one row count but
    slow at the other is left out for two fast at both."""
    bench = _Runtime()
    times = {(1, 0): 2.0, (1, 2): 1.1, (1, 4): 1.0, (1, 8): 1.2,
             (64, 0): 2.0, (64, 2): 1.0, (64, 4): 3.0, (64, 8): 1.05}
    results = {("s", (64,), r, json.dumps({"CHUNK": 0, "WARPS": w}, sort_keys=True)): t for (r, w), t in times.items()}
    picks = sweep.runtime_picks(RUNTIME, ["s"], {"s": [{"D": 64}]}, results, {"s": bench}, top=2)
    # sums: WARPS 2 1.1 + 1.0, WARPS 8 1.2 + 1.05, WARPS 4 1.0 + 3.0, the defaults 2.0 + 2.0
    assert {json.loads(c)["WARPS"] for c in picks["s"]} == {0, 2, 8}


def test_fp8_block_rows_benches_hold_every_token_count_their_structures_tune():
    """Each bench's inputs hold as many activation rows as its structure's tune_rows ask for: a shorter slice told the
    kernel 8,192 tokens over 4,096 rows, which read past them (gemm-staged's illegal accesses and wrong bits)."""
    from pathlib import Path
    import pytest
    folder = Path(__file__).resolve().parents[2] / "techniques" / "projections" / "fp8-block-rows"
    manifest = json.loads((folder / "kernel.json").read_text())
    for name, spec in manifest["structures"].items():
        bench = sweep._bench_class(folder, spec["bench"])
        rows = max(spec["tune_rows"])
        s = bench.inputs({"N": 16, "K": 64}, rows, "cpu")
        assert s["x"].shape[0] == s["xs"].shape[0] == rows, name
        with pytest.raises(ValueError, match="activation rows"):
            bench.inputs({"N": 16, "K": 64}, 10 ** 6, "cpu")
