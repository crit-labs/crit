"""A plugin's own tests: helpers for writing them, and the runner crit plugins test uses (each plugin's tests in a
process of their own, so plugins never share imports, device state or a failure)."""
from contextlib import contextmanager
import copy
import functools
import inspect
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

from .assemble import Registry, assemble, plugins_root
from .device import DECODE, PREFILL, StepBatch, pool_missing
from .manifest import HOST, MANIFEST, PluginError
from .memory import POISON, of as device_memory
from .native import NativeUnavailable
from .slots import compare, model_problems


@contextmanager
def compiles():
    """Every kernel compile and extension build while the block runs, as a list of descriptions it fills
    (crit_plugins.compiles.Watch: Triton JIT compiles, Triton cache entries made outside triton.jit, torch extension
    builds and loads). It uses only what is already loaded (triton, torch's cpp_extension), so it reads nothing a
    device without them would have. A plugin compiles at load, never on a request: a test wraps a request after load
    in it and expects no entry, as Core's loader watches every engine once it serves."""
    from .compiles import Watch
    found = []
    watch = Watch()
    try:
        yield found
    finally:
        found.extend(watch.stop())


def _device_of(context):
    """The device a test's assembly goes on, whose memory its close is measured on: the context's, else CUDA where
    torch has it (a device form's tests run there), else the CPU (whose memory cannot be read: the ranges, givers
    and graphs are judged)."""
    found = context.get("device") if isinstance(context, dict) else getattr(context, "device", None)
    if found is not None:
        return str(found)
    torch = sys.modules.get("torch")
    return "cuda" if torch is not None and torch.cuda.is_available() else "cpu"


@functools.lru_cache(maxsize=None)
def _plugin_folder(path):
    for folder in Path(path).resolve().parents:
        if (folder / MANIFEST).is_file():
            return folder
    raise ValueError(f"{path} lies in no plugin folder")


# A skip that leaves the plugin's correctness unchecked says so in its reason (unchecked()): the plugin's comparison
# with its reference, or the engine run on Core's runtime, did not run although the plugin runs on a device here.
# crit plugins test fails such a skip. Any other skip is the machine's (a CUDA-only plugin's tests without CUDA) and
# passes, listed.
UNCHECKED = "unchecked: "
NO_CORE_RUNTIME = ("Core's runtime crit_core_steps is not built: `crit core build` builds it "
                   "(CRIT_CORE_STEP_LIBRARY names another)")


def unchecked(reason):
    """A unittest.SkipTest that crit plugins test fails: raise it where a test skips without checking what the plugin
    is tested for (a model plugin's comparison with its reference, the engine run on Core's runtime) although the
    plugin runs on a device here. A skip because no device the plugin runs on is here stays a plain skipTest()."""
    return unittest.SkipTest(UNCHECKED + reason)


def core_runtime():
    """The crit_core_steps library a test that runs the engine on Core's runtime loads (crit_core.native's
    step_library: CRIT_CORE_STEP_LIBRARY, else the checkout's build, else the one `crit core build` built). Without
    one it raises unchecked(NO_CORE_RUNTIME): the engine does not run, so the test checks nothing, and crit plugins
    test fails, saying how to build it. For setUpClass; a test method calls PluginTestCase.core_runtime()."""
    from crit_core.native import step_library
    found = step_library()
    if found is None:
        raise unchecked(NO_CORE_RUNTIME)
    return found


# A test process reads its plugins folder's manifests once: discovery stats and reads every plugin's files, which took
# almost all of a device test's time where the checkout sits on a slow file system (a Windows drive seen from WSL).
# Each test gets its own copy, so a test that changes a manifest it was given changes nothing for the next.
_DISCOVERED = {}


def routing_grid(window=16, widest=64):
    """The phase x length grid a routing-conformance test drives a device plugin over (assertRoutesByPhase): [(name,
    rows)], rows (sequence, first position, token count, phase) of one step each. Prompt chunks of one token, of the
    window, past it and past `widest` (a reader's most columns), decode rows, verify windows of several widths up to the
    window, and mixed steps, so every threshold a plugin might route by falls inside some row on either side. A row at
    position `first` reads positions before it: a route writes them first."""
    P, D = PREFILL, DECODE
    return [("a one-token prompt chunk", [("a", 40, 1, P)]),
            ("a prompt chunk of the window", [("a", 40, window, P)]),
            ("a prompt chunk past the window", [("a", 40, window + 1, P)]),
            ("a prompt chunk past the widest", [("a", 0, widest + 9, P)]),
            ("decode rows", [("a", 40, 1, D), ("b", 7, 1, D), ("c", 3, 1, D)]),
            ("verify windows", [("a", 40, 2, D), ("b", 7, 5, D), ("c", 3, window, D)]),
            ("a mixed step", [("a", 40, 1, D), ("b", 7, 4, D), ("c", 3, 1, P), ("d", 0, window, P),
                              ("e", 9, widest + 1, P)]),
            ("short prompt chunks beside decode rows", [("a", 40, 1, D), ("b", 7, 2, P), ("c", 3, 3, P)])]


def long_call(x, projections):
    """The phase of a projections test's call of x's rows written against the slot's old size rule: a prompt chunk past
    16 rows (or the rows every matrix's decode call takes, where fewer), decode rows within them. The slot takes the
    phase as data (matmul's required `prompt`); a test that means a phase of its own passes it."""
    from .device import invariant_rows
    return x.shape[0] > min(16, invariant_rows(projections))


def path_calls(holder):
    """assertProjectionsRouteByPhase's `record` for a matrix, or a plugin whose matrices share them, that lists its
    `paths` (crit_plugins.arithmetic): each run of one of them, by its kernel's name in the facts."""
    from contextlib import contextmanager

    @contextmanager
    def record():
        calls, paths = [], holder.paths

        def recorded(path):
            def run(x, *given, **hook):
                calls.append((path.kernel, x.shape[0]))
                return path.run(x, *given, **hook)
            return path._replace(run=run)
        holder.paths = {phase: tuple(map(recorded, found)) for phase, found in paths.items()}
        try:
            yield calls
        finally:
            holder.paths = paths
    return record


def long_route_call(ids, experts):
    """The phase of an experts test's call of ids's tokens written against an experts plugin's old size rule: a prompt
    chunk past its max_tokens tokens, decode rows within them (forward's required `prompt`)."""
    return ids.shape[0] > int(experts.options["max_tokens"])


class _AtOnce:
    """An engine's parts whose every plugin provides captures:<slot> (assertCapturesAtOnce)."""

    @staticmethod
    def facts(slot):
        return (f"captures:{slot}",)


def _tensors(output):
    """Copies of the tensors a pass returned, in order (a tensor, or tuples, lists and dicts of them; None left out)."""
    if isinstance(output, dict):
        output = list(output.values())
    if isinstance(output, (list, tuple)):
        return [tensor for part in output for tensor in _tensors(part)]
    return [] if output is None else [output.clone()]


class PluginTestCase(unittest.TestCase):
    """A test of the plugin whose folder holds the test file. assemble() creates it (with the plugins and engine facts
    it needs, which a test supplies); reference() creates its reference plugins in the same slots, and
    assertMatchesReference() compares the two on the cases crit keeps for those slots (crit_plugins.slots)."""

    def plugin_folder(self):
        return _plugin_folder(inspect.getfile(type(self)))

    def registry(self):
        """The plugins beside it: those of the folder of plugins it lies in (an engine's plugins folder, or crit's
        Inference folder for a technique of crit's library), whatever group each lies in."""
        root = plugins_root(self.plugin_folder())
        found = _DISCOVERED.get(str(root))
        if found is None:
            found = _DISCOVERED[str(root)] = Registry.discover(root)
        return Registry(copy.deepcopy(list(found.manifests.values())))

    def plugin_id(self):
        return self.plugin_folder().name

    def assemble(self, use=None, options=None, context=None, facts=(), budget=None, use_options=None):
        """The plugin assembled in its own slots, beside `use` (slot -> other plugin) for what it needs. options: its
        own; use_options: the other plugins', by id."""
        registry = self.registry()
        own = {slot: self.plugin_id() for slot in registry[self.plugin_id()]["fills"]}
        selection = {"use": {**(use or {}), **own},
                     "options": {**(use_options or {}), self.plugin_id(): options or {}}}
        return self._assembled(selection, registry, context, facts, budget)

    def _assembled(self, selection, registry, context, facts, budget=None):
        """assemble(), held to Core's close: the device's level is taken before the plugins are made, and the test's
        cleanup closes the assembly and asserts the close returned its memory (crit_plugins.lifetime: every elastic
        range, giver and captured graph the plugins made gone, torch's bytes back), as Core's engine close does, so
        every plugin's own tests hold its close to it. The plugin objects are followed by weak references: one
        still alive at a close that kept memory is named with what holds it."""
        from . import lifetime
        memory = device_memory(_device_of(context))
        memory.leaking = None   # each test answers for its own close: an earlier test's leak was reported there
        opened = lifetime.Opened(memory)
        memory.opened.append(opened)
        try:
            assembly = assemble(selection, registry, context, facts, budget)
        except BaseException:
            memory.opened.remove(opened)
            raise
        opened.watch(dict(assembly.instances))
        held = [assembly]
        self.addCleanup(self._close_assembly, held, opened, set(vars(self)))
        return assembly

    def _close_assembly(self, held, opened, before=None):
        """Close the assembly a test made, drop the harness's own reference to it and the test's attributes set
        since it was made (its plugins, their pools and tensors: `self.kv = parts["kv_cache"]` in a setUp, which the
        test object keeps past its run), and fail the test where the close did not return its memory (the report names
        what holds it). As Core's engine close does, the device's step pool retires after the plugins close (a test
        that ran steps through the device's step frames leaves its last one)."""
        for name in set(vars(self)) - set(before or vars(self)):
            delattr(self, name)
        try:
            held.pop().close()
        finally:
            try:
                opened.memory.retire_pool()
            except AttributeError:   # a device memory without step pools (a test's stand-in)
                pass
            report = opened.close(quiet=True)
            opened.memory.leaking = None
        if report["returned"] is False:
            self.fail(f"{self.plugin_id()}: closing what the test assembled did not return its memory: "
                      f"{report['message']}")

    def reference(self, use=None, options=None, context=None, facts=(), use_options=None):
        """The plugin's reference (its manifest's `reference`) in its slots: for a fused plugin the separate plugins it
        must equal, for another the plugin it replaces. use: other slots, as for assemble(); options: the reference
        plugins', by id; use_options: the other plugins', by id."""
        registry = self.registry()
        selection = {"use": {**(use or {}), **registry.reference_use(self.plugin_id())},
                     "options": {**(use_options or {}), **(options or {})}}
        return self._assembled(selection, registry, context, facts)

    def core_runtime(self):
        """The crit_core_steps library a test that runs the engine on Core's runtime loads (crit_core.native's
        step_library: CRIT_CORE_STEP_LIBRARY, else the checkout's build, else the one `crit core build` built). The
        test is skipped, with how to build it, when there is none, and crit plugins test fails that skip
        (core_runtime(): unchecked)."""
        return core_runtime()

    def skipUnchecked(self, reason):
        """Skip the test as unchecked(reason), which crit plugins test fails: for a skip that leaves the plugin's
        correctness unchecked although it runs here, never for a missing device (skipTest, device())."""
        raise unchecked(reason)

    def device(self):
        """The device a test of a plugin's device form runs on, one of the devices its manifest names: CUDA when the
        plugin runs there and torch has it, else torch's CPU when the plugin runs there; a policy plugin running on the
        host (or a host reference) takes CUDA when torch has it, else the CPU. The test is skipped without torch, and
        when none of the plugin's devices is here (a CUDA plugin on a machine without CUDA)."""
        try:
            import torch
        except ImportError:
            self.skipTest("the device form's tensors are torch's, which is not installed")
        devices = self.registry()[self.plugin_id()]["devices"]
        cuda = torch.cuda.is_available()
        if not devices or HOST in devices:
            return "cuda" if cuda else "cpu"
        if "cuda" in devices and cuda:
            return "cuda"
        if "cpu" in devices:
            return "cpu"
        self.skipTest(f"{self.plugin_id()} runs on {', '.join(devices)}, none of which this machine has")

    def cache_folder(self):
        """A folder of the test's own for the files plugins keep, with a ledger of its own (crit_plugins.disk_cache) and
        no floor of free disk space. It goes with the test."""
        import tempfile
        from unittest import mock
        from . import disk_cache
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        ledger = mock.patch.dict(os.environ, {disk_cache.LEDGER_ENV: str(Path(folder.name) / "ledger.json"),
                                              disk_cache.FLOOR_ENV: "0"})
        ledger.start()
        self.addCleanup(ledger.stop)
        self.addCleanup(disk_cache.flush_touches)   # before the ledger's folder goes
        return Path(folder.name) / "cache"

    def started(self, cache=None, after=None):
        """What an engine's start gives a plugin that keeps files, as its factory's context (crit_core.engine's
        LoadContext): the `cache` folder (None: none), the load's reader, which follows the order the start `after` took
        its files in, and the store of prepared tensors. Both end with the test."""
        from types import SimpleNamespace
        from .load_reads import LoadReads
        from .prepared import Prepared
        device = self.device()
        reads = LoadReads(device, device_memory(device))
        self.addCleanup(reads.finish)
        if after is not None:
            reads.follow(after.reads.order())
        prepared = Prepared(cache, reads)
        self.addCleanup(prepared.close)
        return SimpleNamespace(cache=cache, device=device, reads=reads, prepared=prepared)

    def assertNoCompileAfter(self, function, *args, **kwargs):
        """function(*args, **kwargs), failing when it compiles a kernel or builds an extension (compiles()): a plugin
        compiles every kernel it calls at load (or at the warm-up its model runs at load), never on a request.
        Returns what the function returns."""
        with compiles() as found:
            result = function(*args, **kwargs)
        if found:
            self.fail("compiled after load: " + "; ".join(found))
        return result

    def assertCapturesAtOnce(self, *passes, ready=lambda: None):
        """The fact captures:<slot> (crit_plugins.graphs): each of `passes`, calls of the plugin over tensors made
        before them, the largest first and none of them run before, is captured in one run of its Python into one graph
        memory and leaves nothing there but what it returns; then each graph's replay gives an eager run's bits,
        whichever graph replayed before it. ready() puts the plugin's state back before every run. Give a plugin that
        nothing has called yet, else a buffer an earlier call made hides one that a captured call makes. Returns the
        graphs."""
        import torch
        from .graphs import Capturing
        if not torch.cuda.is_available():
            self.skipTest("CUDA graphs")
        capturing, runs = Capturing(torch.device("cuda"), "test", _AtOnce(), share_pool=True), []

        def counted(index):
            runs.append((index, torch.cuda.is_current_stream_capturing()))
            return passes[index]()
        found = [capturing.capture(f"call {i}", functools.partial(counted, i), ready) for i in range(len(passes))]
        self.assertEqual(capturing.raised, {}, "a call raised inside its capture: it ran eagerly and was captured again")
        self.assertEqual(runs, [(i, True) for i in range(len(passes))], "each call is captured in one run")
        given = []
        for _ in range(2):   # each graph after every other
            for graph in found:
                ready()
                graph.graph.replay()
                given.append(_tensors(graph.output))
        for index, tensors in enumerate(given):
            ready()
            for a, b in zip(tensors, _tensors(passes[index % len(passes)]()), strict=True):
                self.assertTrue(torch.equal(a, b), f"call {index % len(passes)}: a replay's bits are not an eager run's")
        return found

    def assertImplements(self, assembly=None):
        """The plugin's object in each slot it fills has the slot's interface methods (crit_plugins.slots), and a
        plugin that runs on a device also the slot's device form (crit_plugins.device); a model plugin also declares
        what Core's concurrent runtime needs to batch it (model_problems)."""
        assembly = assembly or self.assemble()
        registry = self.registry()
        contracts = registry.contracts
        manifest = registry[self.plugin_id()]
        self.assertStatesExactness(assembly)
        on_device = [d for d in manifest["devices"] if d != HOST]
        for slot in manifest["fills"]:
            lacking = contracts.host_missing(slot, assembly[slot])
            if lacking:
                self.fail(f"{self.plugin_id()} in {slot} lacks {', '.join(lacking)} of the {slot} interface")
            lacking = contracts.device_missing(slot, assembly[slot]) if on_device else []
            if lacking:
                self.fail(f"{self.plugin_id()} runs on {', '.join(on_device)} but lacks {', '.join(lacking)} of the "
                          f"{slot} device form")
            if slot == "kv_cache" and on_device:
                self.assertKeepsKV(assembly[slot])
            if slot == "projections" and on_device:
                self.assertKeepsRows(assembly[slot])
            if slot == "model":
                problems = model_problems(assembly[slot])
                if problems:
                    self.fail(f"{self.plugin_id()}: Core cannot run it: {'; '.join(problems)}")
            for fact in manifest["provides"]:
                if not contracts.known(fact):
                    continue
                lacking = contracts.extension_missing(fact, assembly[slot],
                                                      self._made(slot, assembly[slot], fact, contracts))
                if lacking:
                    self.fail(f"{self.plugin_id()} provides {fact} but lacks {', '.join(lacking)} "
                              f"(crit_plugins.contracts: {contracts.by.get(('the fact', fact), 'Core')} defines it)")

    def assertStatesExactness(self, assembly):
        """A plugin in a slot that computes the rows' numbers (crit_plugins.exactness.computes_rows) states a level, or
        None where it computes none of a phase's, for every phase (exactness()): as the assembly made it, and made again
        beside the same plugins with each value of each of its choice and bool options, under each setting an engine
        may ask (strict, relaxed, none), since an option left on auto takes its path by the levels asked. Core labels
        an engine whose plugin leaves a phase out relaxed, and a strict engine refuses it ([Exactness]
        docs/PLUGINS.md#exactness). An option value the plugin refuses beside these plugins (PluginError, ValueError,
        ImportError: a kernel or a package not here) is passed over; the plugin's own tests judge its options. A model
        plugin is checked as assembled only: making it again loads its checkpoint, and its levels are its blocks'
        (model-template's tests hold each block's on each path)."""
        from . import kernels
        from .exactness import LEVELS, PHASES, computes_rows
        registry, plugin_id = self.registry(), self.plugin_id()
        manifest = registry[plugin_id]
        if not computes_rows(manifest["fills"]):
            return

        def check(plugin, where):
            stated = getattr(plugin, "exactness", None)
            if not callable(stated):
                self.fail(f"{plugin_id} computes the rows of {', '.join(manifest['fills'])} and has no exactness() "
                          f"({where}): state the level its rows keep per phase (docs/PLUGINS.md#exactness)")
            found = stated() or {}
            missing = [phase for phase in PHASES if phase not in found]
            wrong = [f"{phase} {found[phase]!r}" for phase in PHASES
                     if phase in found and found[phase] is not None and found[phase] not in LEVELS]
            if missing or wrong:
                self.fail(f"{plugin_id}'s exactness() {where} " + "; ".join(
                    ([f"leaves out {', '.join(missing)}"] if missing else []) +
                    ([f"states {', '.join(wrong)}, not a level ({', '.join(LEVELS)}) or None"] if wrong else [])))
        instances = getattr(assembly, "instances", None)
        if instances is None:   # assertImplements given the slots' instances alone: each as given, no options to vary
            for slot in manifest["fills"]:
                if slot in assembly:
                    check(assembly[slot], "as given")
            return
        check(instances[plugin_id], "as assembled")
        if "model" in manifest["fills"]:
            return
        own = dict(assembly.options.get(plugin_id) or {})
        variants = [{}]
        for name, option in (manifest.get("options") or {}).items():
            values = option.get("choices") if option.get("type") == "choice" else                 (True, False) if option.get("type") == "bool" else ()
            variants += [{name: value} for value in values if own.get(name) != value]
        asked_before = kernels.exactness()
        for asked in ("strict", "relaxed", None):
            for variant in variants:
                where = f"with {variant or 'its options'}, asked {asked or 'nothing'}"
                selection = {"use": dict(assembly.use), "options": {**assembly.options, plugin_id: {**own, **variant}}}
                kernels.use_exactness(asked)
                try:
                    made = assemble(selection, registry, *assembly.made_with)
                except (PluginError, ValueError, ImportError, NativeUnavailable):   # a variant this host cannot make
                    continue
                finally:
                    kernels.use_exactness(asked_before)
                try:
                    check(made.instances[plugin_id], where)
                finally:
                    made.close()

    def _made(self, slot, plugin, fact, contracts):
        """The objects the slot's device form returns that a pool fact's methods live on (the fact's pool): a small
        pool."""
        if contracts.pools.get(fact) != slot:
            return ()
        device = self.device()
        if slot == "kv_cache":
            return (plugin.pool([0], 1, 8, 64, device),)
        return (plugin.pool([0], 1, 4, 4, device),)

    def assertRoutesByPhase(self, route, window=16, widest=64, vary=(), device="cpu"):
        """Routing conformance: a row's path through the plugin follows its phase (StepBatch.prompt_row), never its
        length or the rows beside it. route(batch) runs one step of a StepBatch through the plugin (its pools made and
        each row's earlier positions written afresh) with recording kernels in place of its own, and returns one label
        a token: the path that computed it (a kernel, a reader, a call). Over routing_grid(window, widest), every
        token of a phase has one label, and each row has the labels it has in a step alone; a phase in `vary` (a size
        choice within that phase the plugin's facts declare: row_invariance) may take other labels at other lengths,
        but still those of the row alone."""
        found = {}
        for name, rows in routing_grid(window, widest):
            batch = StepBatch.build(rows, device)
            labels = list(route(batch))
            if len(labels) != batch.tokens:
                self.fail(f"{self.plugin_id()}: route gave {len(labels)} labels for {batch.tokens} tokens ({name})")
            for r, row in enumerate(rows):
                first, count = batch.starts[r], rows[r][2]
                mine = labels[first:first + count]
                if len(rows) > 1:
                    alone = list(route(StepBatch.build([row], device)))
                    if mine != alone:
                        self.fail(f"{self.plugin_id()}: row {row} took {sorted(set(mine))} in a step of {len(rows)} "
                                  f"rows ({name}) but {sorted(set(alone))} alone: its path follows the rows beside it")
                found.setdefault(row[3], {}).setdefault(tuple(sorted(set(mine), key=repr)), []).append((name, row))
        for phase, paths in found.items():
            if phase not in vary and len(paths) > 1:
                described = "; ".join(f"{list(path)} for {rows_[0][1]} ({rows_[0][0]})" for path, rows_ in paths.items())
                self.fail(f"{self.plugin_id()}: its {phase} rows take other paths at other lengths: {described}")
        return found

    def assertProjectionsRouteByPhase(self, plugin, matrix, width, record, device="cpu"):
        """Routing conformance of a projections plugin (assertRoutesByPhase): each step of the grid multiplied as a
        model multiplies it (crit_plugins.row_groups: a prompt chunk alone with prompt=True, decode tokens in calls of
        the rows a decode call of the matrix takes with prompt=False). record() is a context manager over the plugin's
        kernels that yields a list it appends (label, rows) to, a kernel call each, in the order the calls compute the
        call's rows (a call whose kernel calls take one label is that label's, padded rows and all). A decode row's
        kernel never follows its length or the rows beside it; a prompt row's may follow its chunk's length only where
        the facts do not say row_invariance prompt_rows."""
        import torch
        from .row_groups import RowGroups
        rows = RowGroups(plugin)
        facts = plugin.facts() if callable(getattr(plugin, "facts", None)) else {}

        def route(batch):
            x = torch.zeros(batch.tokens, width, dtype=torch.bfloat16, device=device)
            labels = []
            for first, end, prompt in rows.calls(matrix, rows.of(batch)):
                with record() as calls:
                    plugin.matmul(x[first:end], matrix, prompt=prompt)
                made = [label for label, n in calls for _ in range(n)]
                if len({label for label, _ in calls}) == 1:   # one kernel (a padded call's rows past the call's too)
                    made = [calls[0][0]] * (end - first)
                if len(made) != end - first:
                    self.fail(f"{self.plugin_id()}: its recorded calls cover {len(made)} of a call's {end - first} rows")
                labels += made
            return labels
        vary = () if (facts.get("row_invariance") or {}).get("prompt_rows") else (PREFILL,)
        return self.assertRoutesByPhase(route, vary=vary, device=device)

    def assertPathsCompute(self, paths, matrix, columns, rows=70):
        """A matrix's `paths` (crit_plugins.arithmetic: {phase: its paths}, over rows of `columns` values) compute what
        they say, which the matrix's routing, its facts and its level are read off: a path whose order is named gives
        every row the bits of the row alone, whatever rows share its run, and paths of one Arithmetic give a row the
        same bits, in BF16 and in FP32."""
        import torch
        x = torch.randn(rows, columns, generator=torch.Generator().manual_seed(9)).to(self.device(), torch.bfloat16)
        found = {}
        for phase, path, dtype in ((phase, path, dtype) for phase in paths for path in paths[phase]
                                   for dtype in (None, torch.float32) if path.arithmetic.order is not None):
            alone = torch.cat([path.run(x[r:r + 1].clone(), matrix, dtype) for r in range(rows)])
            most = min(rows, path.rows or rows)
            for first, count in ((0, most), (rows - most, most), (5, most // 2 or 1)):
                if not torch.equal(path.run(x[first:first + count].clone(), matrix, dtype), alone[first:first + count]):
                    self.fail(f"{self.plugin_id()}: {phase} rows on {path.kernel} have other bits in a run of {count} "
                              f"than alone ({dtype}), and its arithmetic names an order: {path.arithmetic}")
            kernel, same = found.setdefault((path.arithmetic, dtype), (path.kernel, alone))
            if not torch.equal(alone, same):
                self.fail(f"{self.plugin_id()}: {path.kernel} and {kernel} give a row other bits ({dtype}) and name "
                          f"one arithmetic: {path.arithmetic}")

    def assertKeepsRows(self, plugin):
        """The projections plugin's matmul keeps each row's bits whatever rows share a decode call of up to the rows it
        takes (crit_plugins.row_groups: DECODE_ROWS, or what the plugin says of the matrix or in its facts, up to 64
        here), on a BF16 matrix, every plugin's format; where its facts say row_invariance prompt_rows, whatever rows
        share a prompt chunk (slices of a long one against it); and where they say prompt_exact, a long chunk's rows
        equal the same rows decoded alone."""
        import torch
        from .row_groups import RowGroups
        device = self.device()
        generator = torch.Generator().manual_seed(9)
        matrix = plugin.load({"weight": torch.randn(48, 256, generator=generator).to(device) * 0.05}, "bf16")
        x = torch.randn(300, 256, generator=generator).to(device).to(torch.bfloat16)
        facts = plugin.facts() if callable(getattr(plugin, "facts", None)) else {}
        most = min(64, RowGroups(plugin).most(matrix))
        for out_dtype in (None, torch.float32):
            alone = [plugin.matmul(x[r:r + 1].clone(), matrix, out_dtype, prompt=False)[0] for r in range(most)]
            for rows in range(2, most + 1):
                batch = plugin.matmul(x[:rows], matrix, out_dtype, prompt=False)
                for r in range(rows):
                    if not torch.equal(batch[r], alone[r]):
                        self.fail(f"{self.plugin_id()}: row {r} of a {rows}-row matmul differs from the row alone "
                                  f"({out_dtype or 'default'} out): batched decoding would not match serial")
        if (facts.get("row_invariance") or {}).get("prompt_rows"):
            whole = plugin.matmul(x, matrix, prompt=True)
            for first, rows in ((0, most + 1), (7, 40), (100, 200)):
                if not torch.equal(plugin.matmul(x[first:first + rows].clone(), matrix, prompt=True),
                                   whole[first:first + rows]):
                    self.fail(f"{self.plugin_id()} says its prompt rows keep their bits, but rows {first}.. of "
                              f"{rows} differ from the same rows in a call of {len(x)}")
        if (facts.get("row_invariance") or {}).get("prompt_exact"):
            whole = plugin.matmul(x, matrix, prompt=True)
            for r in (0, 1, most, 150, len(x) - 1):
                if not torch.equal(whole[r], plugin.matmul(x[r:r + 1].clone(), matrix, prompt=False)[0]):
                    self.fail(f"{self.plugin_id()} says its prompt rows have the decode rows' bits, but row {r} of a "
                              f"call of {len(x)} differs from the row alone")

    def assertKeepsKV(self, plugin):
        """The kv_cache plugin's pool keeps crit_plugins.device.KV_POOL: every method and attribute, and what a step
        writes is what gather() reads, across a fork and a rollback."""
        import torch
        device = self.device()
        pool = plugin.pool([0], 2, 8, 64, device)
        lacking = pool_missing(pool)
        if lacking:
            self.fail(f"{self.plugin_id()}'s pool lacks {', '.join(lacking)} of crit_plugins.device.KV_POOL")
        generator = torch.Generator().manual_seed(5)
        keys = torch.randn(5, 2, 8, generator=generator).to(device)
        values = torch.randn(5, 2, pool.value_dim, generator=generator).to(device)
        pool.open("a")
        pool.write(0, pool.reserve(StepBatch.build([("a", 0, 5, PREFILL)], device)), keys, values)
        pool.keep("a", 5)
        pool.fork("a", "b")
        pool.write(0, pool.reserve(StepBatch.build([("b", 3, 1, DECODE)], device)), keys[:1] * 2, values[:1] * 2)
        pool.keep("b", 4)
        found = {name: pool.gather(0, name, pool.length(name)) for name in ("a", "b")}
        expected = {"a": (keys, values), "b": (torch.cat([keys[:3], keys[:1] * 2]), torch.cat([values[:3], values[:1] * 2]))}
        for name, (k, v) in expected.items():
            got_k, got_v = found[name]
            self.assertEqual((tuple(got_k.shape), tuple(got_v.shape)), (tuple(k.shape), tuple(v.shape)), name)
            torch.testing.assert_close(got_k.float(), k.float(), atol=0.07, rtol=0.02)
            torch.testing.assert_close(got_v.float(), v.float(), atol=0.07, rtol=0.02)
        pool.close("a")
        pool.close("b")

    def assertMatchesReference(self, use=None, options=None, context=None, facts=(), atol=1e-9, rtol=1e-7,
                               reference_options=None, cases=None, use_options=None):
        """The plugin and its reference give the same values on the cases of every slot it fills that crit keeps
        cases for (token ids exactly, numbers within atol + rtol * |expected|). use: the plugins of other slots both
        need, e.g. {"kv_cache": "attention-state"} for an attention plugin, and use_options their options by id.
        cases: the slots whose cases to run instead, for a plugin seen through another slot (an expert_source through
        the experts cases)."""
        registry = self.registry()
        fills = registry[self.plugin_id()]["fills"]
        slots = [slot for slot in (cases or fills) if registry.contracts.case(slot) is not None]
        if not slots:
            self.fail(f"crit keeps no cases for {', '.join(cases or fills)}: compare the plugin with its reference in "
                      "its own tests, or name the slots whose cases see it (cases=)")
        for slot in slots:
            plugin = self.assemble(use, options, context, facts, use_options=use_options)
            reference = self.reference(use, reference_options, context, facts, use_options)
            made = registry.contracts.case(slot)
            found = compare(made(plugin), made(reference), atol, rtol, slot)
            if found:
                self.fail(f"{self.plugin_id()} differs from its reference: {found}")

    def assertClose(self, actual, expected, atol=1e-6, rtol=1e-5, path="value"):
        """Numbers, or nested lists and tuples of them, equal within atol + rtol * |expected| element by element."""
        if isinstance(expected, (list, tuple)):
            self.assertIsInstance(actual, (list, tuple), path)
            self.assertEqual(len(actual), len(expected), f"{path}: length")
            for i, (a, e) in enumerate(zip(actual, expected)):
                self.assertClose(a, e, atol, rtol, f"{path}[{i}]")
            return
        if not (math.isfinite(actual) and abs(actual - expected) <= atol + rtol * abs(expected)):
            self.fail(f"{path}: {actual!r} differs from {expected!r} by more than atol {atol} + rtol {rtol}")


RAN = re.compile(r"^Ran (\d+) tests? in", re.M)
# A skipped test in unittest's verbose output: "name (module.Class.name)", its docstring's first line on the next
# line when it has one, then " ... skipped 'reason'".
SKIPPED = re.compile(r"^(\w+) \(([\w.]+?)(?:\.\1)?\)(?:\n[^\n]*?)? \.\.\. skipped (.*)$", re.M)


def _skips(output):
    """[{test, reason, unchecked}] of the tests unittest's verbose output reports skipped; unchecked: the skip was
    unchecked()'s (its UNCHECKED prefix taken off the reason)."""
    import ast
    found = []
    for name, where, reason in SKIPPED.findall(output):
        try:
            reason = str(ast.literal_eval(reason))
        except (ValueError, SyntaxError):
            pass   # shown as printed
        hides = reason.startswith(UNCHECKED)
        found.append({"test": f"{where}.{name}", "reason": reason[len(UNCHECKED):] if hides else reason,
                      "unchecked": hides})
    return found


# A failed or erroring test in unittest's output: its "FAIL: name (where)" header, its traceback and the error's last line.
FAILED = re.compile(r"^(FAIL|ERROR): (.+?)\n-+\n(.*?)(?=^=+$|^-+\nRan |\Z)", re.M | re.S)


def _failures(output):
    """["FAIL test (where): the error's last line", ...] of the tests unittest's output reports failed or erroring."""
    found = []
    for kind, test, trace in FAILED.findall(output):
        last = next((line.strip() for line in reversed(trace.strip().splitlines()) if line.strip()), "")
        found.append(f"{kind} {test}: {last}"[:600])
    return found


def _skip_line(skip):
    return (f"           skipped {skip['test']}: {skip['reason']}"
            + (" (unchecked: fails the plugin)" if skip.get("unchecked") else ""))


def _tree_hash(digest, folder):
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(path.read_bytes())


def _environment():
    """What a plugin's test result depends on beside its files: Python, torch and its CUDA, the device, the kernel
    tuning named (CRIT_KERNEL_TUNING) and the transformers and provider packages' versions."""
    import importlib.metadata as metadata
    found = {"python": sys.version.split()[0], "kernel_tuning": os.environ.get("CRIT_KERNEL_TUNING", "")}
    for name in ("torch", "transformers", "flash-linear-attention", "flashinfer-python", "triton"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    torch = sys.modules.get("torch")
    if found["torch"] is not None:
        try:
            import torch
            found["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        except Exception:   # noqa: BLE001 - an environment without a usable device is keyed as such
            found["device"] = "unknown"
    return found


def test_key(registry, manifest):
    """The key of a plugin's test result: its folder's files, those of the plugins its tests name (reference, test_with),
    the source of crit's kernels it declares, crit's own plugin and Core packages (crit_plugins, crit_core) and the
    environment (_environment). A passing result under the same key is that test's result again."""
    import hashlib
    import json
    digest = hashlib.sha256()
    _tree_hash(digest, manifest["folder"])
    for other in sorted(set(manifest.get("reference") or ()) | set(manifest.get("test_with") or ())):
        if other in registry:
            _tree_hash(digest, registry[other]["folder"])
    if manifest.get("kernels"):
        try:
            from crit_kernels.build import manifests
            library = manifests()
        except ImportError:   # without crit's kernel library the plugin tests its fallbacks
            library = {}
        for kernel in sorted(k["name"] for k in manifest["kernels"]):
            digest.update(kernel.encode())
            if kernel in library:
                _tree_hash(digest, library[kernel][0])
    package_root = Path(__file__).resolve().parents[1]
    for package in ("crit_plugins", "crit_core"):
        if (package_root / package).is_dir():
            _tree_hash(digest, package_root / package)
    digest.update(json.dumps(_environment(), sort_keys=True).encode())
    return digest.hexdigest()


def cache_folder():
    """Where passing plugin test results are kept: CRIT_PLUGIN_TEST_CACHE, else crit_core.cache_home()'s plugin-tests."""
    from crit_core import cache_home
    return Path(os.environ.get("CRIT_PLUGIN_TEST_CACHE") or cache_home("plugin-tests"))


# Plugins whose tests run at once (one process each): CRIT_PLUGIN_TEST_JOBS, else half the cores up to 4 (a plugin's
# tests may use the GPU, which the processes share).
TEST_JOBS = "CRIT_PLUGIN_TEST_JOBS"


def test_jobs():
    given = os.environ.get(TEST_JOBS, "").strip()
    if given:
        return max(1, int(given))
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def run_tests(registry, only=None, timeout=600, log=print, cache=False, jobs=None):
    """Each plugin's tests (unittest files test*.py in its tests folder), one plugin per process, `jobs` plugins at
    once (test_jobs()). Returns one item per plugin, in the registry's order, each logged in that order:
    {name, state, detail, seconds, skipped}; a plugin without tests fails, since every plugin is checked on its
    own. skipped lists the tests that skipped ({test, reason, unchecked}), each also logged. The machine's skip is no
    failure (a CUDA-only plugin's tests skip without CUDA), but "passed" does not cover what it skipped; an unchecked
    skip (unchecked(): Core's runtime missing, a model plugin's reference comparison not run) fails a plugin whose
    tests otherwise passed, and its item lists those skips again as `unchecked`.
    cache: skip a plugin whose tests passed before under the same key (test_key: its files, the plugins its tests
    use, crit's packages and the environment), reported as passed with `cached` true, and keep each new pass
    (cache_folder()); a library plugin copied unchanged into engine after engine is tested once per machine.
    A plugin whose tests failed while other plugins' test processes ran beside it (they share the device) runs them
    again alone once the others are done, and its item is that run's, with `beside` (how many ran beside it and that
    first failure's detail) and a detail naming both: passed alone after failing beside N others, or failed alone
    too."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    if not isinstance(registry, Registry):
        registry = Registry.discover(registry)
    package_root = str(Path(__file__).resolve().parents[1])
    chosen = [m for m in registry if not only or m["id"] in only]
    jobs = max(1, jobs or test_jobs())
    # The plugins whose test processes run now, each with the most other test processes seen running beside it.
    running, guard = {}, threading.Lock()

    def one(manifest):
        """(item, its log lines); item's "beside" is the most other plugins' test processes that ran while its own
        did, kept only while run_tests decides whether to run it again alone."""
        lines = []
        key = test_key(registry, manifest) if cache else None
        stored = cache_folder() / f"{key}.json" if key else None
        if stored is not None and stored.is_file():
            import json
            try:
                found = json.loads(stored.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                found = None
            if found and found.get("state") == "passed":
                skipped = found.get("skipped") or []
                lines.append(f" passed  {manifest['id']:<32}   cached  {found.get('detail', '')} (unchanged since they "
                             "passed)")
                lines += [_skip_line(skip) for skip in skipped]
                return {"name": manifest["id"], "state": "passed", "detail": found.get("detail", ""),
                        "seconds": 0.0, "cached": True, "skipped": skipped}, lines
        started = time.perf_counter()
        tests = Path(manifest["tests"]).resolve()   # the tests run in the plugin's folder, so never relative
        files = sorted(tests.glob("test*.py")) if tests.is_dir() else []
        if not files:
            return {"name": manifest["id"], "state": "failed", "seconds": 0.0,
                    "detail": f"no tests: write unittest files test*.py in {tests.name}/, against the plugin's "
                              "reference" + (" plugins" if manifest["reference"] else "")}, \
                [f" failed  {manifest['id']}: no tests"]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([package_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.setdefault(POISON, "1")   # a scratch hands out poisoned bytes: no call may read what another left
        with guard:
            running[manifest["id"]] = len(running)
            for other in running:
                running[other] = max(running[other], len(running) - 1)
        try:
            done = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-v", "-s", str(tests),
                                   "-t", str(tests), "-p", "test*.py"], cwd=Path(manifest["folder"]).resolve(),
                                  env=env, capture_output=True, text=True, timeout=timeout)
            output = done.stdout + done.stderr
            ran = RAN.search(output)
            count = int(ran.group(1)) if ran else 0
            ran = done.returncode == 0 and count > 0
            skipped = _skips(output)
            failures = [] if ran else _failures(output)
            hidden = [skip for skip in skipped if skip["unchecked"]] if ran else []
            passed = ran and not hidden
            detail = (f"{count} tests" + (f", {len(skipped)} skipped" if skipped else "") if ran
                      else f"exit code {done.returncode}\n{output.strip()[-2000:]}".rstrip())
            if hidden:
                reasons = {}
                for skip in hidden:
                    reasons.setdefault(skip["reason"], []).append(skip["test"])
                detail += f"; {len(hidden)} of them leave its correctness unchecked: " + "; ".join(
                    f"{reason} ({tests[0]}" + (f" and {len(tests) - 1} more)" if len(tests) > 1 else ")")
                    for reason, tests in reasons.items())
        except subprocess.TimeoutExpired:
            passed, detail, skipped, hidden, failures = False, f"the tests ran past {timeout:g} s", [], [], []
        finally:
            with guard:
                beside = running.pop(manifest["id"])
        seconds = time.perf_counter() - started
        item = {"name": manifest["id"], "state": "passed" if passed else "failed", "detail": detail,
                "seconds": round(seconds, 2), "skipped": skipped, **({"unchecked": hidden} if hidden else {}),
                "beside": beside}
        if passed and stored is not None:
            import json
            try:
                stored.parent.mkdir(parents=True, exist_ok=True)
                stored.write_text(json.dumps({"state": "passed", "detail": detail, "plugin": manifest["id"],
                                              "skipped": skipped}), encoding="utf-8")
            except OSError:
                pass   # a cache that cannot be written leaves the next run to test again
        lines.append(f" {'passed' if passed else 'failed'}  {manifest['id']:<32} {seconds:6.2f}s  "
                     f"{detail if passed or hidden else detail.splitlines()[-1]}")
        # Each failed test with its error, so the log names every failure and not only the output's last line.
        lines += [f"           {failure}" for failure in failures]
        lines += [_skip_line(skip) for skip in skipped]
        return item, lines

    items = []
    with ThreadPoolExecutor(max_workers=min(jobs, max(1, len(chosen)))) as pool:
        for item, lines in pool.map(one, chosen):   # in the registry's order, each as soon as those before it are
            items.append(item)
            for line in lines:
                log(line)
    # A failure beside other test processes may be theirs (device memory, a shared device's timing): run it again
    # alone, once, and report both outcomes. Unchecked skips are no such failure.
    for index, item in enumerate(items):
        beside = item.pop("beside", 0)
        if item["state"] != "failed" or not beside or item.get("unchecked"):
            continue
        log(f" again   {item['name']:<32}   alone: its tests failed while {beside} other plugin test "
            f"process{'es' if beside > 1 else ''} ran beside it")
        alone, lines = one(next(m for m in chosen if m["id"] == item["name"]))
        alone.pop("beside", None)
        for line in lines:
            log(line)
        first = item["detail"].splitlines()[-1] if item["detail"] else ""
        alone["beside"] = {"processes": beside, "state": "failed", "detail": item["detail"]}
        alone["detail"] = (f"passed alone after failing beside {beside} other test process"
                           f"{'es' if beside > 1 else ''} ({first}); alone: {alone['detail']}"
                           if alone["state"] == "passed" else
                           f"failed alone too, after failing beside {beside} other test process"
                           f"{'es' if beside > 1 else ''}: {alone['detail']}")
        items[index] = alone
    return items


class _Cases:
    """The comparison cases of the slots of the library a test file lies in, by slot (cases_for)."""

    def __init__(self, path):
        self._path = path
        self._found = None

    def _contracts(self):
        if self._found is None:
            from .contracts import Contracts
            self._found = Contracts.of(Registry.discover(plugins_root(_plugin_folder(self._path))))
        return self._found

    def __getitem__(self, slot):
        found = self._contracts().case(slot)
        if found is None:
            raise KeyError(f"no plugin of the library defines cases for {slot}")
        return found

    def __contains__(self, slot):
        return self._contracts().case(slot) is not None

    def __iter__(self):
        return iter(self._contracts().cases)

    def module(self, slot):
        """The module of `slot`'s cases, with the helpers they share (Contracts.case_module)."""
        return self._contracts().case_module(slot)


def cases_for(path):
    """The comparison cases of the slots of the folder of plugins the file at `path` lies in, as {slot:
    function(parts)}: Core's slots' and those its plugins define (crit_plugins.contracts)."""
    return _Cases(path)
