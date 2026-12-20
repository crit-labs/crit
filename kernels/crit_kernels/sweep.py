"""Tune one of crit's kernels for a model on this GPU: build every knob configuration, check each against its reference,
time it on the model's own shapes, and write the tuning table the kernel's build reads. The shapes the kernel's shipped
table for this GPU's compute capability covers (crit_kernels.shipped) are not swept (shipped=False sweeps them): their
entries and report rows come from the table.

Each structure in kernel.json names a bench (kernel.json "bench": "bench.py:Class" in the kernel's folder), a class
with:

    structure = "<structure id>"
    def shapes(self, model): the shape keys this structure meets in the model (a crit_kernels.model.Model), a list of
        dicts holding the structure's "key" fields (and anything else inputs() needs)
    def inputs(self, shape, rows, device): the call's inputs for that shape and row count; row 0's input must not depend
        on rows (seed each row on its own), so a row's result can be compared alone and batched
    def run(self, module, state): call the kernel's package once and return its output
    def reference(self, state): the expected output (FP64 or FP32, from the operation's reference)
    def check(self, got, want, state): None when got is within the operation's tolerance of want, else the reason
    def first_row(self, out): the part of out that belongs to row 0 (for the row-invariance check)
    def bytes(self, shape, rows): optional, bytes the call must move (for the GB/s column)
    def valid(self, knobs): optional, False for knob combinations that cannot build or run
    def valid_for(self, knobs, shape): optional, False where a configuration cannot run this shape (a split that does
        not divide K): the shape is not timed with it, and a configuration that runs none of the shapes is not built
    runtime: optional, the knobs the kernel reads at run time only (a split's size, not a template argument):
        configurations that differ only in them compile to the same code, so the sweep builds them together
    def variants(self, shape): optional, for a kernel with CUDA sources beside its Triton modules (kernel.json "cuda"):
        the CUDA variants (dicts of its "variant" fields) a call on this shape uses, compiled before the GPU is held
    default: set by the sweep before timing, the kernel's untuned build (its default knobs), for benches that compare
        a configuration's bits with it or plan their calls with it
    def yardstick(self, state): the call of the best vendor or open library at the same arithmetic (kernel.json's
        structure "yardstick" names it), as a function of no arguments ready to time, or None where that library is
        not installed here. A structure with no library at its arithmetic declares "yardstick": null and its report
        rows carry the achieved GB/s (bytes()) against the device instead.

A knob with "order": true changes the kernel's summation order. A row's bits must not depend on the rows beside it
(the operations' invariance contract), so one shape keeps one value of every order knob for all its row counts; the
others (speed only) may differ per row count. Configurations whose result is wrong, or whose row 0 differs from row 0
computed alone (for a structure whose kernel.json "exactness" is row-exact or higher: crit_kernels.exactness), are
dropped. A configuration the bench says runs none of the model's shapes (valid_for) is not built at all (the defaults
always are), a kernel with CUDA sources beside its Triton modules groups a structure's configurations into builds by
the CUDA variants they run, each build compiling only those, and configurations that differ only in the bench's runtime
knobs are built together.

A structure may declare "lengths": {"field": "N", "values": [...]} (a shape field the bench reads: the positions a
row holds, for attention): every shape is swept at each of those lengths (a shape that gives the field keeps its own),
a length is part of the shape's results, and the table keeps one value of every order knob for a shape over all its
lengths and row counts, its speed knobs per length range and row count (table entries' "length": [lo, hi]; the build
looks them up by the call's length, tables without them hold for every length).

Timing: cold L2 (a buffer of twice the L2 is written, then another as large read, before each sample), one call
between CUDA events, the median of `repeat` samples after `warmup` calls. The yardstick library is timed at the end paired with the configuration the
table picked for the same shape and row count, both as CUDA graph replays where they can be captured (a bench whose run
replays its own graph, or cannot be captured, as it runs), the two in turn for YARDSTICK_ROUNDS rounds, the lower
median of each kept: vs_library compares the two the same way and under the same conditions (a GPU that has run the whole sweep may clock lower than at
its start, where the picks were timed first).
"""
import importlib.util
import itertools
import json
import os
import statistics
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from . import build as kbuild
from . import exactness


def _bench_class(folder, ref):
    path, _, name = ref.partition(":")
    spec = importlib.util.spec_from_file_location(f"crit_kernel_bench_{folder.name.replace('-', '_')}", folder / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)()


def configurations(manifest, structure, bench=None):
    """Every knob combination the bench calls valid, those that differ only in the knobs its `runtime` names (read
    at run time: the same compiled code) next to each other, so a build of consecutive ones compiles their code
    once instead of once a configuration."""
    knobs = manifest["structures"][structure].get("knobs", {})
    names = list(knobs)
    out = []
    for values in itertools.product(*(knobs[n]["values"] for n in names)):
        config = dict(zip(names, values))
        if bench is None or not hasattr(bench, "valid") or bench.valid(config):
            out.append(config)
    runtime = set(getattr(bench, "runtime", ()) or ())
    compiled = [n for n in names if n not in runtime]
    if len(compiled) < len(names):
        out.sort(key=lambda c: tuple(knobs[n]["values"].index(c[n]) for n in compiled))   # stable: the rest in order
    return out


def _build_one(args):
    kernel_id, configs, root, *rest = args
    variants = rest[0] if rest else None
    os.environ.setdefault("MAX_JOBS", "1")
    try:
        if configs is None:   # the untuned build (a mixed kernel's CUDA variants the benches call)
            kbuild.build(kernel_id, root=root, variants=variants, shipped=False)
        else:
            kbuild.build(kernel_id, configs=configs, sweep=True, root=root, variants=variants)
        return configs, None
    except Exception as error:  # noqa: BLE001 - a configuration that does not build is dropped with its reason
        return configs, f"{type(error).__name__}: {str(error).strip().splitlines()[-1][:300] if str(error).strip() else ''}"


class Timer:
    def __init__(self, torch, warmup=3, repeat=25):
        self.torch, self.warmup, self.repeat = torch, warmup, repeat
        l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 64 << 20) or (64 << 20)
        self.flush = torch.empty(max(2 * l2, 64 << 20) // 4, dtype=torch.float32, device="cuda").fill_(1)
        # A second buffer as large, read after the write: the flush's dirty lines go back to DRAM before the call,
        # not during it (their write-back took 10-20% of a weight-streaming call's DRAM time on an RTX 5090).
        self.clean = torch.ones_like(self.flush).view(-1, 4096)
        self.sink = torch.empty(4096, dtype=torch.float32, device="cuda")
        self.start = torch.cuda.Event(enable_timing=True)
        self.stop = torch.cuda.Event(enable_timing=True)
        self.spin = int(torch.cuda.get_device_properties(0).clock_rate * 0.2) if hasattr(
            torch.cuda.get_device_properties(0), "clock_rate") else 400_000   # about 200 us of cycles (kHz * 0.2)

    def __call__(self, fn):
        samples = []
        for i in range(self.warmup + self.repeat):
            # A write, not a read: lines a call wrote back (a library's state) stay in L2 through a read flush, so a
            # kernel that writes its inputs would be timed warm against one that only reads them.
            self.flush.zero_()
            self.torch.sum(self.clean, dim=0, out=self.sink)   # then the dirty lines out (__init__)
            # A spin on the GPU while the host queues the call, so the time is the GPU's, not the host's launch path
            # (a Triton launch from Python takes tens of microseconds, more on a busy CPU).
            self.torch.cuda._sleep(self.spin)
            self.start.record()
            fn()
            self.stop.record()
            self.stop.synchronize()
            if i >= self.warmup:
                samples.append(self.start.elapsed_time(self.stop) * 1000.0)
        return statistics.median(samples)

    def graph(self, fn):
        """fn timed as a CUDA graph replay (eager when it cannot be captured): a library call that synchronizes or
        does host work past the spin (a DSL launch path, a tactic lookup) is then timed as the GPU runs it in a
        captured decode step, not with its host path in the sample. Returns (us, "graph" or "eager")."""
        replay = self.graph_of(fn)
        return self(replay), ("eager" if replay is fn else "graph")

    def graph_of(self, fn):
        """fn captured as a CUDA graph: its replay (bound to the graph, which it keeps alive), or fn itself where it
        cannot be captured."""
        torch = self.torch
        try:
            fn()
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001 - not capturable: time it eagerly
            torch.cuda.synchronize()
            return fn
        return graph.replay


def _variants(bench, shapes):
    """A mixed kernel's CUDA variants a bench calls on its shapes (bench.variants(shape), the kernel.json "cuda"
    "variant" fields), each once."""
    found = []
    for shape in shapes:
        for v in (bench.variants(shape) if hasattr(bench, "variants") else []):
            if dict(v) not in found:
                found.append(dict(v))
    return found


YARDSTICK_ROUNDS = 3


def _fields(spec):
    """A structure's result key fields: its key, and its lengths' field where it declares one."""
    fields = list(spec.get("key", []))
    lengths = spec.get("lengths")
    if lengths and lengths["field"] not in fields:
        fields.append(lengths["field"])
    return fields


def _at_lengths(spec, shapes):
    """The shapes at each of the structure's declared lengths (a shape that gives the length field keeps its own)."""
    lengths = spec.get("lengths")
    if not lengths:
        return list(shapes)
    out = []
    for shape in shapes:
        if lengths["field"] in shape:
            out.append(dict(shape))
        else:
            out.extend(dict(shape, **{lengths["field"]: int(v)}) for v in lengths["values"])
    return out


def _key(shape, fields):
    return tuple(int(shape[f]) for f in fields)


def _lock(path):
    if not path:
        return None
    import fcntl
    handle = open(path, "a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def _runs(bench, knobs, shape):
    """Whether the bench says the knobs can run the shape (valid_for; a bench without one, or one that cannot tell,
    runs it)."""
    if not hasattr(bench, "valid_for"):
        return True
    try:
        return bool(bench.valid_for(knobs, shape))
    except Exception:  # noqa: BLE001 - a bench that cannot tell: the configuration is built and _measure decides
        return True


def runnable(manifest, structure, configs, bench, shapes):
    """The configurations that run at least one of the shapes (bench.valid_for), the defaults always: one that runs
    none is never timed, so it is not built either. Returns (kept, how many were left out)."""
    base = kbuild.defaults(manifest, structure)
    kept = [c for c in configs if c == base or any(_runs(bench, c, shape) for shape in shapes)]
    return kept, len(configs) - len(kept)


def _needs(bench, knobs, shapes, variants):
    """The indices of the CUDA variants (variants: the structure's, _variants()) a configuration is timed on: those
    of the shapes it runs (bench.variants(shape))."""
    found = set()
    for shape in shapes:
        if _runs(bench, knobs, shape):
            found.update(variants.index(dict(v)) for v in bench.variants(shape) if dict(v) in variants)
    return tuple(sorted(found))


def _chunks(manifest, structure, configs, size, group_of=None):
    """The structure's configurations in builds of `size`: each build holds the defaults (index 0) and its share of the
    rest in order, so a configuration's index in its build is known (select()). group_of(config): configurations of
    one value share builds (a mixed kernel's: the CUDA variants they run, so a build compiles only those)."""
    base = kbuild.defaults(manifest, structure)
    rest = [c for c in configs if c != base]
    parts = {group_of(base): []} if group_of and base in configs else {}   # the defaults' group first: the first
    for c in rest:                                                            # build holds them
        parts.setdefault(group_of(c) if group_of else None, []).append(c)
    groups = [part[i:i + size] for part in parts.values() if part for i in range(0, len(part), size)] or [[]]
    out = []
    for group in groups:
        indices = [(0, base)] if base in configs and group is groups[0] else []
        indices += [(i + 1, c) for i, c in enumerate(group)]
        out.append((group, indices))
    return out


class _Stop:
    """SIGTERM or Ctrl+C (a timeout, an agent stopping it) ends a sweep's builds, or its measuring after the build in
    hand, instead of the sweep: what was measured is chosen from and written (every structure's defaults when the
    builds were stopped), the rest is recorded as not measured."""

    def __init__(self):
        import signal
        self.now = False
        self._signal = signal
        self._before = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._before[sig] = signal.signal(sig, self._stop)
            except ValueError:   # not the main thread: signals stay as they were
                pass

    def _stop(self, *_):
        self.now = True

    def restore(self):
        for sig, handler in self._before.items():
            self._signal.signal(sig, handler)
        self._before = {}


def _worker_signals():
    """A build worker ends on SIGTERM or Ctrl+C (sent to the sweep's process group) instead of inheriting the sweep's
    _Stop and building on."""
    import signal
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_DFL)


def sweep(kernel_id, *, model=None, shapes=None, structures=None, out=None, jobs=None, root=None, lock=None,
          warmup=3, repeat=25, chunk=24, matrices=None, log=print, shipped=True):
    """Tune kernel_id. model: a checkpoint folder (its shapes come from each bench's shapes()); shapes: {structure:
    [shape dicts]} instead. shipped: leave out the shapes the table the kernel carries for this GPU's compute
    capability covers (crit_kernels.shipped), their entries and report rows taken from it (False: sweep every shape).
    Returns the tuning dict (also written to out/<kernel_id>.json with a report beside it)."""
    import torch
    from .model import Model
    folder, manifest = kbuild.find(kernel_id, root)
    chosen = structures or [s for s, spec in manifest.get("structures", {}).items() if spec.get("bench")]
    if not chosen:
        raise ValueError(f"{kernel_id} declares no structure with a bench to sweep")
    unknown = [s for s in chosen if s not in manifest.get("structures", {})]
    benchless = [s for s in chosen if s not in unknown and not manifest["structures"][s].get("bench")]
    if unknown or benchless:
        swept = sorted(s for s, spec in manifest.get("structures", {}).items() if spec.get("bench"))
        raise ValueError(f"{kernel_id}: " + "; ".join(
            ([f"no structure {', '.join(unknown)}"] if unknown else [])
            + ([f"{', '.join(benchless)} has no bench (an alias is tuned through the structure it aliases)"]
               if benchless else [])) + f"; structures with a bench: {', '.join(swept)}")
    benches = {s: _bench_class(folder, manifest["structures"][s]["bench"]) for s in chosen}
    # matrices: the shapes an engine loaded (crit_kernels.model.loaded_matrices) in place of the checkpoint's own.
    loaded_model = Model(model, matrices) if model else None
    shape_sets = {}
    for s in chosen:
        given = (shapes or {}).get(s) if shapes else None
        found = given if given is not None else (benches[s].shapes(loaded_model) if loaded_model else [])
        found = _at_lengths(manifest["structures"][s], found)
        unique, keys = [], set()
        fields = _fields(manifest["structures"][s])
        for shape in found:
            k = _key(shape, fields)
            if k not in keys:
                keys.add(k)
                unique.append(shape)
        shape_sets[s] = unique
        log(f"{kernel_id}/{s}: {len(unique)} shapes")
    table, covered = _covered(kernel_id, manifest, chosen, shape_sets, root, log) if shipped else (None, {})
    if covered and not any(shape_sets[s] for s in chosen):   # every shape is in the table: nothing to build
        log(f"{kernel_id}: every shape is covered by its shipped tuning: nothing built")
        empty = {"schema": kbuild.TUNING_SCHEMA, "kernel": kernel_id, "structures": {}}
        tuning, report = _with_shipped(manifest, chosen, empty, {"kernel": kernel_id, "structures": {}, "dropped": {}},
                                       table, covered)
        return _finish(kernel_id, root, torch, tuning, report, out)
    # Each structure is swept with the others on their defaults, its configurations in builds of `chunk` (one compile
    # of the binding and the knob-independent sources a build), each picked at run time (select()).
    plan = []   # (structure, configurations the build holds, [(index in the build, configuration)])
    total = 0
    mixed_cuda = set(manifest["cuda"].get("structures", [])) if kbuild._mixed(manifest) else set()
    variants = {s: _variants(benches[s], shape_sets[s]) for s in chosen if s in mixed_cuda}
    needs = {}     # (structure, config json) -> the indices of its structure's variants it is timed on
    for s in chosen:
        if not shape_sets[s]:
            log(f"{kernel_id}/{s}: no shapes, not swept")
            continue
        found, left = runnable(manifest, s, configurations(manifest, s, benches[s]), benches[s], shape_sets[s])
        if left:
            log(f"{kernel_id}/{s}: {left} configurations run none of its shapes (valid_for): not built")
        total += len(found)
        group_of = None
        if variants.get(s):
            for c in found:
                needs[(s, json.dumps(c, sort_keys=True))] = _needs(benches[s], c, shape_sets[s], variants[s])
            group_of = lambda c, s=s: needs[(s, json.dumps(c, sort_keys=True))]
        for group, indices in _chunks(manifest, s, found, chunk, group_of):
            plan.append((s, group, indices))

    def build_variants(item):
        """The CUDA variants a build compiles before the GPU is held: those its configurations are timed on."""
        s, _, indices = item
        wanted = set()
        for _, c in indices:
            wanted.update(needs.get((s, json.dumps(c, sort_keys=True)), ()))
        return [v for i, v in enumerate(variants[s]) if i in wanted]
    # Every structure's defaults first (the first build of each holds them), so a sweep stopped part way has them all.
    firsts = {}
    for item in plan:
        firsts.setdefault(item[0], item)
    plan = list(firsts.values()) + [item for item in plan if firsts[item[0]] is not item]
    log(f"{kernel_id}: building {total} configurations in {len(plan)} builds")
    t0 = time.time()
    failed = {}
    jobs = jobs or max(1, (os.cpu_count() or 2) - 2)
    # The builds run in the pool while the configurations of each finished one are timed on the GPU (under the lock,
    # held only while there is a build to time). A stop (SIGTERM, Ctrl+C) ends the builds and the timing: the table is
    # chosen from what was measured (every structure's defaults first: their builds come first).
    stopped = _Stop()
    results = {}   # (structure, shape key, rows, config json) -> us
    dropped = {}   # (structure, config json) or (structure, config @ shape) -> why it was not measured
    library = {}
    swept = [s for s in chosen if shape_sets[s]]
    # Spawned, not forked: this process has CUDA initialized by now (the benches' valid_for() reads the device), which a
    # forked worker cannot use again, and a mixed kernel's builds read the device's fields.
    import multiprocessing
    with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_signals,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures, untuned = {}, None   # future -> index of its plan item (None: the untuned build)
        if manifest["language"] == "cuda":
            futures = {pool.submit(_build_one, (kernel_id, {s: group}, root)): i
                       for i, (s, group, _) in enumerate(plan)}
        elif kbuild._mixed(manifest):
            # A Triton kernel with CUDA sources: the builds of its CUDA structures compile the variants their benches
            # call (bench.variants(shape)), and the untuned build all of them; the Triton structures' builds need no
            # compile step, so they are timed first.
            # A build compiles only the variants its configurations are timed on (build_variants): its configurations
            # share the variants they run (_chunks' group_of).
            every = [v for s in sorted(variants) for v in variants[s]]
            futures = {pool.submit(_build_one, (kernel_id, {s: group}, root, build_variants(plan[i]))): i
                       for i, (s, group, _) in enumerate(plan) if s in mixed_cuda and variants[s]}
            if every:
                untuned = pool.submit(_build_one, (kernel_id, None, root, every))
                futures[untuned] = None

        def built(future, result):
            error, i = result[1], futures[future]
            if error and i is None:
                log(f"{kernel_id}: the untuned build's CUDA variants did not compile: {error}")
            for _, c in plan[i][2] if error and i is not None else ():
                failed[(plan[i][0], json.dumps(c, sort_keys=True))] = error
                dropped[(plan[i][0], json.dumps(c, sort_keys=True))] = error
        builds, done = _measure_all(kernel_id, root, lock, torch, warmup, repeat, manifest, plan, swept, shape_sets,
                                    benches, results, dropped, library, stopped, log, pool, futures, untuned, built)
    log(f"{kernel_id}: {done} of {builds} builds done, each timed as it finished, in {time.time() - t0:.0f} s; "
        f"{len(failed)} configurations failed to build")
    tuning, report = choose(manifest, swept, shape_sets, results, dropped, benches)
    _add_yardsticks(manifest, report, library)
    if covered:
        tuning, report = _with_shipped(manifest, chosen, tuning, report, table, covered)
    return _finish(kernel_id, root, torch, tuning, report, out)


def _covered(kernel_id, manifest, chosen, shape_sets, root, log, capability=None):
    """(the kernel's shipped table for this GPU or None, {structure: shape keys it covers}), each covered shape taken
    out of shape_sets (crit_kernels.shipped)."""
    from . import shipped as shipped_tables
    table, where = shipped_tables.table(kernel_id, capability or kbuild.device_arch()[1], root)
    covered = {}
    if table is None:
        return None, covered
    for s in chosen:
        spec = manifest["structures"][s]
        have = shipped_tables.keys(table, s)
        found = {shipped_tables.shape_key(spec, shape) for shape in shape_sets[s]}
        hit = found & have
        if not hit:
            continue
        shape_sets[s] = [shape for shape in shape_sets[s] if shipped_tables.shape_key(spec, shape) not in hit]
        covered[s] = hit
        log(f"{kernel_id}/{s}: {len(hit)} of {len(found)} shapes covered by the shipped tuning {where} (compute "
            f"capability {table['capability']}): not swept (--no-shipped sweeps them)")
    return table, covered


def _with_shipped(manifest, chosen, tuning, report, table, covered):
    """The sweep's tuning and report with the shipped table's entries and report rows for the covered shapes, the
    tuning's "shipped" naming those keys (so `crit kernels ship` does not take them for the sweep's own)."""
    from . import shipped as shipped_tables
    filled, taken = shipped_tables.fill(manifest, tuning, table, only=covered)
    structures = {s: filled["structures"][s] for s in chosen if s in tuning["structures"] or s in taken}
    tuning = dict(tuning, structures=structures,
                  shipped={s: [json.loads(k) for k in sorted(keys)] for s, keys in taken.items()})
    rows = dict(report.get("structures") or {})
    for s, keys in taken.items():
        rows[s] = list(rows.get(s) or []) + shipped_tables.report_rows(table, s, manifest["structures"][s], keys)
    return tuning, dict(report, structures=rows)


def _finish(kernel_id, root, torch, tuning, report, out):
    """The tuning with what it was swept on (the kernel's source, the GPU, its compute capability, the day), written
    with its report to out."""
    import datetime
    tuning["source"] = kbuild.source_digest(kernel_id, root)
    tuning["device"] = torch.cuda.get_device_name()
    tuning["capability"] = kbuild.device_arch()[1]
    tuning["date"] = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{kernel_id}.json").write_text(json.dumps(tuning, indent=1) + "\n")
        (out / f"{kernel_id}.report.json").write_text(json.dumps(report, indent=1) + "\n")
    return tuning, report


def _cancel(pool, pending):
    """A stop: the builds not started are cancelled and the running ones ended."""
    for future in pending:
        future.cancel()
    for process in list((getattr(pool, "_processes", None) or {}).values()):
        process.terminate()
    pool.shutdown(wait=False, cancel_futures=True)


def _measure_all(kernel_id, root, lock, torch, warmup, repeat, manifest, plan, swept, shape_sets, benches,
                 results, dropped, library, stopped, log, pool=None, futures=None, untuned=None, built=None):
    """Every build's configurations timed on the GPU as its build finishes, then the picks confirmed and the
    yardsticks timed. futures: {future of a build in `pool`: the index of its plan item (None: the untuned build)};
    a plan item without one needs no build. Each finished build's result goes to built(future, result). The GPU lock
    is held while a finished build is timed and given back while the next is still building. A stop ends the builds
    and the timing after the build in hand (results and dropped say what was measured). Returns (builds, finished)."""
    import heapq
    futures = futures or {}
    waiting = {i for i in futures.values() if i is not None}
    ready = [i for i in range(len(plan)) if i not in waiting]   # plan items to time, the earliest first
    heapq.heapify(ready)
    pending, finished = set(futures), 0
    default_module, handle, timer = None, None, None
    where = {}     # (structure, config json) -> (module, index in its build)
    timed = set()  # the plan items timed
    t0 = time.time()

    def take(done):
        nonlocal finished
        for future in done:
            try:
                result = future.result()
            except Exception:  # noqa: BLE001 - a worker ended by the stop's signal breaks the pool
                if stopped.now:
                    continue
                raise
            finished += 1
            if built is not None:
                built(future, result)
            if futures[future] is not None:
                heapq.heappush(ready, futures[future])
    try:
        while not stopped.now:
            if pending:
                done, pending = wait(pending, timeout=0 if ready else 0.5, return_when=FIRST_COMPLETED)
                take(done)
                if stopped.now:
                    break
            if default_module is None and (untuned is None or untuned.done()):
                # The untuned build: benches may compare bits with it or plan calls with it.
                default_module = kbuild.load(kernel_id, root=root, shipped=False)
                for bench in benches.values():
                    bench.default = default_module
            if ready and default_module is not None:
                if handle is None:
                    handle = _lock(lock)
                if timer is None:
                    timer = Timer(torch, warmup, repeat)
                i = heapq.heappop(ready)
                _measure_build(kernel_id, root, manifest, plan[i], benches, shape_sets, results, dropped, where, timer,
                               torch)
                timed.add(i)
                log(f"{kernel_id}: build {len(timed)} of {len(plan)} timed ({plan[i][0]}, {len(plan[i][2])} "
                    f"configurations) at {time.time() - t0:.0f} s, {finished} of {len(futures)} builds done")
                continue
            if not pending:
                break
            if handle is not None:   # nothing built to time: the GPU is the machine's while the builds go on
                handle.close()
                handle = None
        if pending:
            take({f for f in pending if f.done() and not f.cancelled()})   # those that finished as the stop came
            pending = {f for f in pending if not f.done()}
            if pool is not None:
                _cancel(pool, pending)
        stopped.restore()
        if stopped.now:
            for s, _, indices in (item for i, item in enumerate(plan) if i not in timed):
                for _, c in indices:
                    dropped.setdefault((s, json.dumps(c, sort_keys=True)),
                                       f"not measured: the sweep was stopped ({finished} of {len(futures)} builds "
                                       "built)")
        log(f"{kernel_id}: measured in {time.time() - t0:.0f} s, {len(dropped)} configurations dropped"
            + ("; stopped part way: the table is chosen from what was measured" if stopped.now else ""))
        # A median can still catch other work on the GPU: re-time the defaults and every pick once more and keep the
        # lower of the two medians, then choose again with them (a stopped sweep writes its table without them).
        if not stopped.now and timer is not None:
            if handle is None:
                handle = _lock(lock)
            tuning, report = choose(manifest, swept, shape_sets, results, dropped, benches)
            _confirm(tuning, manifest, swept, shape_sets, results, dropped, where, benches, timer)
            tuning, report = choose(manifest, swept, shape_sets, results, dropped, benches)
            library.update(_yardsticks(manifest, swept, shape_sets, benches, timer, report, where, results))
    finally:
        if handle:
            handle.close()
    return len(futures), finished


def _measure_build(kernel_id, root, manifest, item, benches, shape_sets, results, dropped, where, timer, torch):
    """One build's configurations, each checked and timed on every shape (the GPU lock held)."""
    s, group, indices = item
    if indices and all((s, json.dumps(c, sort_keys=True)) in dropped for _, c in indices):
        return   # its build failed: nothing to time
    try:
        module = kbuild.load(kernel_id, configs={s: group}, sweep=True, root=root)
    except Exception as error:  # noqa: BLE001 - a configuration that does not load is dropped with the error
        for _, c in indices:
            dropped.setdefault((s, json.dumps(c, sort_keys=True)), f"load: {error}")
        return
    for index, config in indices:
        cj = json.dumps(config, sort_keys=True)
        if (s, cj) not in dropped:
            kbuild.select(module, s, index)
            _measure(s, cj, module, manifest, benches, shape_sets, results, dropped, timer, torch)
            where[(s, cj)] = (module, index)
    kbuild.select(module, s, -1)


def _yardsticks(manifest, swept, shape_sets, benches, timer, report=None, where=None, results=None):
    """Time each structure's yardstick library on every shape and tuned row count: (structure, key, rows) -> (us,
    "graph" or "eager", the pick's us timed beside it or None), or a reason it was not timed. Where the report names
    the configuration the table picked (and the sweep still holds its build), the library and the pick are timed in
    turn, YARDSTICK_ROUNDS rounds, the lower median of each kept (the pick's only for vs_library: the table keeps
    the sweep's times, every configuration's taken the same way)."""
    import torch
    picks = {}
    for s2, rows_report in ((report or {}).get("structures") or {}).items():
        spec = manifest["structures"][s2]
        for entry in rows_report:
            k = tuple(int(entry["shape"][f]) for f in _fields(spec))
            picks[(s2, k, entry["rows"])] = json.dumps(entry["config"], sort_keys=True)
    found = {}
    for s in swept:
        spec = manifest["structures"][s]
        fields = _fields(spec)
        bench = benches[s]
        for shape in shape_sets[s]:
            for rows in spec.get("tune_rows", [1]):
                k = (s, _key(shape, fields), rows)
                if not spec.get("yardstick") or not hasattr(bench, "yardstick"):
                    continue
                try:
                    state = bench.inputs(shape, rows, "cuda")
                    call = bench.yardstick(state)
                    if call is None:
                        found[k] = "not installed here"
                        continue
                    replay = timer.graph_of(call)
                    how = "eager" if replay is call else "graph"
                    lib = timer(replay)
                    cj = picks.get(k)
                    pick = None
                    if cj is not None and where is not None and (s, cj) in where:
                        module, index = where[(s, cj)]
                        kbuild.select(module, s, index)
                        # the pick captured too where it can be (as the library is), else as the sweep timed it
                        mine = timer.graph_of(lambda: bench.run(module, state))
                        for _ in range(YARDSTICK_ROUNDS):
                            t = timer(mine)
                            pick = t if pick is None else min(pick, t)
                            lib = min(lib, timer(replay))
                        torch.cuda.synchronize()
                        kbuild.select(module, s, -1)
                    found[k] = (lib, how, pick)
                except Exception as error:  # noqa: BLE001 - a library that cannot take the shape is a fact to report
                    found[k] = f"{type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}"
    return found


def _add_yardsticks(manifest, report, library):
    """Each report row gains its yardstick: the library's name, its time and the tuned kernel's time against it."""
    for s, rows_report in report["structures"].items():
        spec = manifest["structures"][s]
        name = (spec.get("yardstick") or {}).get("library")
        for entry in rows_report:
            entry["library"] = name
            if not name:
                continue
            k = (s, tuple(int(entry["shape"][f]) for f in _fields(spec)), entry["rows"])
            value = library.get(k)
            if isinstance(value, tuple):
                entry["library_us"] = round(value[0], 3)
                entry["library_timed"] = value[1]
                # against the pick timed beside the library (the same conditions) where it was, else its sweep time
                mine = value[2] if len(value) > 2 and value[2] else entry["tuned_us"]
                if len(value) > 2 and value[2]:
                    entry["paired_us"] = round(value[2], 3)
                entry["vs_library"] = round(value[0] / mine, 3)
            elif value:
                entry["library_us"] = None
                entry["library_note"] = value


def _confirm(tuning, manifest, swept, shape_sets, results, dropped, where, benches, timer):
    """Re-time each structure's defaults and the configurations its table picked, on every shape and tuned row count,
    keeping the lower median."""
    for s in swept:
        spec = manifest["structures"][s]
        fields = _fields(spec)
        picked = {json.dumps(c, sort_keys=True) for c in tuning["structures"][s]["configs"]}
        for cj in sorted(picked):
            if (s, cj) in dropped or (s, cj) not in where:
                continue
            module, index = where[(s, cj)]
            kbuild.select(module, s, index)
            for shape in shape_sets[s]:
                k = _key(shape, fields)
                for rows in spec.get("tune_rows", [1]):
                    if (s, k, rows, cj) in results:
                        state = benches[s].inputs(shape, rows, "cuda")
                        again = timer(lambda: benches[s].run(module, state))
                        results[(s, k, rows, cj)] = min(results[(s, k, rows, cj)], again)
            kbuild.select(module, s, -1)


def _measure(s, cj, module, manifest, benches, shape_sets, results, dropped, timer, torch):
    """Check one configuration on every shape and tuned row count, and time it where it passes. A wrong result or a
    bench error drops the configuration for that shape, with its reason, and the sweep goes on; a shape the bench says
    the knobs cannot run (valid_for(knobs, shape) False) is skipped for it."""
    spec = manifest["structures"][s]
    bench, fields = benches[s], _fields(spec)
    invariant = exactness.keeps(spec, "row-exact")
    knobs = json.loads(cj)
    for shape in shape_sets[s]:
        if hasattr(bench, "valid_for") and not bench.valid_for(knobs, shape):
            continue
        where = (s, f"{cj} @ {json.dumps({f: shape[f] for f in spec.get('key', [])}, sort_keys=True)}")
        first = None
        for rows in spec.get("tune_rows", [1]):
            try:
                state = bench.inputs(shape, rows, "cuda")
                got = bench.run(module, state)
                torch.cuda.synchronize()
                reason = bench.check(got, bench.reference(state), state)
                if reason:
                    dropped[where] = f"{shape} rows {rows}: {reason}"
                    break
                row0 = bench.first_row(got).clone()
                if invariant:
                    if first is None:
                        alone = bench.inputs(shape, 1, "cuda")
                        first = bench.first_row(bench.run(module, alone)).clone()
                    if not torch.equal(row0.view(torch.uint8) if row0.dtype.is_floating_point else row0,
                                       first.view(torch.uint8) if first.dtype.is_floating_point else first):
                        dropped[where] = f"{shape} rows {rows}: row 0 differs from row 0 alone"
                        break
                results[(s, _key(shape, fields), rows, cj)] = timer(lambda: bench.run(module, state))
            except Exception as error:  # noqa: BLE001 - one configuration's failure on one shape, not the sweep's
                dropped[where] = f"{shape} rows {rows}: {type(error).__name__}: {str(error).splitlines()[0][:300] if str(error) else ''}"
                break


def choose(manifest, chosen, shape_sets, results, dropped, benches):
    """The tuning table: per structure and shape, one value of every order knob (the lowest sum over the tuned row
    counts, and the declared lengths, of time relative to that count's best), and per row count (and length) the
    fastest configuration with it. Row ranges run from one tuned count to the next, length ranges likewise."""
    tuning = {"schema": kbuild.TUNING_SCHEMA, "kernel": manifest["id"], "structures": {}}
    report = {"kernel": manifest["id"], "structures": {}, "dropped": {f"{s} {c}": r for (s, c), r in dropped.items()}}
    for s in chosen:
        spec = manifest["structures"][s]
        fields, knobs = spec.get("key", []), spec.get("knobs", {})
        lengths = spec.get("lengths")
        all_fields = _fields(spec)
        order = [n for n, k in knobs.items() if k.get("order")]
        default = json.dumps(kbuild.defaults(manifest, s), sort_keys=True)
        tune_rows = sorted(spec.get("tune_rows", [1]))
        lo_all, hi_all = spec.get("rows", [1, tune_rows[-1]])
        configs, table, rows_report = [json.loads(default)], [], []
        # the shapes by their key, each at its lengths (one length, None, without declared lengths)
        by_key = {}
        for shape in shape_sets[s]:
            by_key.setdefault(_key(shape, fields), []).append(shape)
        for k, shapes in by_key.items():
            at = sorted(shapes, key=lambda sh: int(sh[lengths["field"]]) if lengths else 0)
            points = [(_key(sh, all_fields), r) for sh in at for r in tune_rows]
            candidates = {c for (s2, k2, _, c) in results if s2 == s and k2 in {p for p, _ in points}}
            complete = [c for c in candidates if all((s, p, r, c) in results for p, r in points)]
            if not complete:
                continue
            groups = {}
            for c in complete:
                g = tuple(json.loads(c)[n] for n in order)
                groups.setdefault(g, []).append(c)
            # Each row count weighs the same unless the structure gives tune_weights (and each length the same): the
            # order-knob group whose picks lose least against each point's best.
            best_at = {(p, r): min(results[(s, p, r, c)] for c in complete) for p, r in points}
            weight = dict(zip(tune_rows, spec.get("tune_weights") or [1] * len(tune_rows)))
            best_total, best_pick = None, None
            for members in groups.values():
                pick = {(p, r): min(members, key=lambda c: results[(s, p, r, c)]) for p, r in points}
                total = sum(weight[r] * results[(s, p, r, pick[(p, r)])] / best_at[(p, r)] for p, r in points)
                if best_total is None or total < best_total:
                    best_total, best_pick = total, pick
            # a length's range runs to the geometric middle between it and the next one (a call's length, the
            # positions its tables hold, is a little past the length its rows reach)
            length_lo = 0
            for j, shape in enumerate(at):
                p = _key(shape, all_fields)
                length = int(shape[lengths["field"]]) if lengths else None
                nxt = int(at[j + 1][lengths["field"]]) if j + 1 < len(at) else None
                length_hi = (1 << 62) if nxt is None else int((length * nxt) ** 0.5)
                previous = lo_all - 1
                for i, r in enumerate(tune_rows):
                    c = best_pick[(p, r)]
                    hi = hi_all if i == len(tune_rows) - 1 else r
                    config = json.loads(c)
                    if config not in configs:
                        configs.append(config)
                    index = configs.index(config)
                    key = {f: int(shape[f]) for f in fields}
                    span = [length_lo, length_hi] if lengths else None
                    last = table[-1] if table else None
                    if last and last["key"] == key and last["config"] == index and last["rows"][1] == previous and \
                            last.get("length") == span:
                        last["rows"][1] = hi
                    else:
                        entry = {"key": key, "rows": [previous + 1, hi], "config": index}
                        if span:
                            entry["length"] = span
                        table.append(entry)
                    previous = hi
                    base = results.get((s, p, r, default))
                    tuned = results[(s, p, r, c)]
                    shown = {f: int(shape[f]) for f in all_fields}
                    entry = {"shape": shown, "rows": r, "tuned_us": round(tuned, 3), "config": config,
                             "default_us": round(base, 3) if base else None,
                             "speedup": round(base / tuned, 3) if base else None}
                    if lengths:
                        entry["length"] = length
                    bench = benches[s]
                    if hasattr(bench, "bytes"):
                        try:
                            entry["tuned_GBs"] = round(bench.bytes(shape, r) / tuned / 1e3, 1)
                        except Exception:  # noqa: BLE001, S110 - the GB/s column is a courtesy
                            pass
                    rows_report.append(entry)
                if lengths:
                    length_lo = length_hi + 1
        tuning["structures"][s] = {"configs": configs, "table": table}
        report["structures"][s] = rows_report
    return tuning, report


__all__ = ["choose", "configurations", "sweep"]
