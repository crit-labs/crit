"""Gates a kernel passes beyond its reference check, each proven by a planted control: a kernel built to fail it.

crit kernels gates ID runs them over a kernel's structures on the model's shapes (or given shapes), with the sweep's
benches (crit_kernels.sweep: inputs, run, reference, check, first_row), on the kernel's default build or a tuning:

    nonfinite  A NaN planted in row 0 of every row input reaches row 0's output (a kernel that drops a NaN, as a max
               by fmax does, fails) and leaves every other row's bytes as they were (a kernel whose shared reduction or
               tile lets it leak fails). A bench whose outputs keep a stated rule (routing that ranks a NaN below every
               number) says nan_rule = "contained": its row 0 is then not required to carry the NaN. A causal
               structure, whose rows are a sequence's tokens and each sees the ones before it (a recurrent scan, a
               prompt chunk), says nan_rule = "causal": the NaN goes into its last row instead, which must carry it,
               and every earlier row must keep its bytes (a scan that leaks backwards fails). A chunked causal
               form whose chunks multiply their tokens' triangular matrices densely (0 x NaN is NaN) also says
               nan_block = B: the gate then runs B + 3 rows, and the rows of every chunk before the NaN's must keep
               their bytes (its own chunk may carry it).
    repeat     Five calls on the same inputs give the same bytes, and the inputs are as they were after them: a sum
               by atomic adds or a write into an input fails. A structure declared "repeatable": false in kernel.json
               keeps only the second check. A bench's scratch buffers (bench.scratch, names in the state) are exempt.
    edges      The rows a structure serves are run at 1, 2, 3 and at every power of two from 4 on, less one, itself
               and plus one, up to the most rows it serves (capped by its tune_rows): each against the reference, so a
               tail a tile drops fails where whole tiles pass.
    sums       For a bench that offers integer_inputs(shape, rows, device) (None where a shape has none) and
               integer_reference(state): integer operands whose partial sums pass
               FP16's range and BF16's precision while every FP32 sum is exact in any order, and a result that is
               small. The output must equal the exact sum rounded to its type, so a sum kept in 16 bits fails.
    limits     The kernel built for every architecture its kernel.json claims, every function's registers and static
               shared memory read from the binaries (cuobjdump --dump-resource-usage) against each architecture's
               limits, with no GPU. Register spills (local memory) are reported, not failed. Triton kernels compile
               on first use and are not covered.
    pdl        The same build's SASS (cuobjdump -sass, no GPU): a function that waits on the kernel before it
               (griddepcontrol.wait, ACQBULK in SASS: a programmatic dependent, which starts before that kernel is
               done) writes no global memory before its first wait, and loads none before it unless kernel.json's
               loads_before_wait names it ({function: what it reads early}, data no kernel of a run writes, such as
               weights); every name there must be a function that waits. It also lets the launch after it in
               (griddepcontrol.launch_dependents, PREEXIT in SASS): without that, the next kernel's blocks start only
               when its own last block has ended. A declared function that loads nothing before its wait in some
               build (the compiler moved the wait up) has lost the overlap it was written for: reported, not
               failed. Program order stands for execution order, and a launch's attribute is not read: the gate
               checks the device code a programmatic launch runs. Triton kernels are not covered.

A gate reports pass, fail (with the reason) or na (the structure gives the gate nothing to check). controls() runs
the planted controls; a run where a control passes its gate is a failed run, because then the gate proves nothing.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

from . import build as kbuild

GATES = ("nonfinite", "repeat", "edges", "sums", "limits", "pdl")
BUILD_GATES = ("limits", "pdl")   # read from a build for every architecture, with no GPU

# Per architecture (nvcc's number): the most registers a thread, the most static shared bytes a block and the most
# shared bytes a block may opt into (CUDA C Programming Guide, compute capabilities table).
ARCH_LIMITS = {
    "80": (255, 48 * 1024, 163 * 1024), "86": (255, 48 * 1024, 99 * 1024), "87": (255, 48 * 1024, 163 * 1024),
    "89": (255, 48 * 1024, 99 * 1024), "90": (255, 48 * 1024, 227 * 1024), "100": (255, 48 * 1024, 227 * 1024),
    "101": (255, 48 * 1024, 227 * 1024), "103": (255, 48 * 1024, 227 * 1024), "110": (255, 48 * 1024, 227 * 1024),
    "120": (255, 48 * 1024, 99 * 1024), "121": (255, 48 * 1024, 99 * 1024),
}

# The shared bytes the system reserves a block from sm_90 on, which cuobjdump's SHARED counts beside the kernel's own
# (a kernel of 48 KiB static shared reads 50176 there, and compiles and launches): no part of the static limit.
RESERVED_SHARED = 1024

_SMEM = {}   # the answer of shared_memory_optin(), once a process


def shared_memory_optin():
    """The most shared memory a block may opt into on this machine's GPU, in bytes, for a bench's valid(): the GPU's
    own figure, never one GPU's constant, so a sweep on a GPU with more (an A100's 163 KiB, an H100's or B200's 227
    KiB) tries the deeper rings that fit there. Read from nvidia-smi's compute capability and ARCH_LIMITS, so the
    sweep's process does not initialize CUDA before it forks its build workers (torch's device properties where CUDA
    is already initialized); 99 KiB, the least of crit's architectures, when neither answers."""
    if "bytes" not in _SMEM:
        found = None
        try:
            import torch
            if torch.cuda.is_initialized():
                found = int(getattr(torch.cuda.get_device_properties(torch.cuda.current_device()),
                                    "shared_memory_per_block_optin", 0)) or None
        except Exception:  # noqa: BLE001 - no torch or no device: ask nvidia-smi
            found = None
        if found is None:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=30).stdout.split()
                major, minor = out[0].strip().split(".")
                limits = ARCH_LIMITS.get(f"{int(major)}{int(minor)}")
                found = limits[2] if limits else None
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                found = None
        _SMEM["bytes"] = found or 99 * 1024
    return _SMEM["bytes"]


def _tensors(obj, name=""):
    """(name, tensor) for every tensor a state holds, nested in dicts, lists and tuples."""
    import torch
    if isinstance(obj, torch.Tensor):
        yield name, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _tensors(v, f"{name}.{k}" if name else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _tensors(v, f"{name}[{i}]")


def _span(t):
    start = t.data_ptr()
    return start, start + t.untyped_storage().nbytes() - t.storage_offset() * t.element_size()


def _overlaps(a, b):
    (a0, a1), (b0, b1) = _span(a), _span(b)
    return a0 < b1 and b0 < a1


def _snapshot(out):
    return [(n, t.detach().clone()) for n, t in _tensors(out)]


def _equal_bits(a, b):
    import torch
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.contiguous().view(width), b.contiguous().view(width))
    return torch.equal(a, b)


def _scratch(bench):
    return set(getattr(bench, "scratch", ())) | set(getattr(bench, "restore", ()))


_RESTORE = {}


def _run(bench, module, state):
    """bench.run, with the state's in-place buffers (bench.restore: names in the state a call updates in place, as a
    residual stream it adds into) put back to their values before the state's first call, so every call sees the same
    inputs. Those buffers are neither inputs a call must keep nor rows a NaN goes into."""
    names = getattr(bench, "restore", ())
    if names:
        kept = _RESTORE.get(id(state))
        if kept is None or kept[0] is not state:
            kept = _RESTORE[id(state)] = (state, {n: state[n].clone() for n in names if state.get(n) is not None})
        for n, t in kept[1].items():
            state[n].copy_(t)
    return bench.run(module, state)


def _inputs(bench, state, outputs):
    """The state's tensors that are not scratch and share no memory with an output: what a call must leave as it was."""
    scratch = _scratch(bench)
    return [(n, t) for n, t in _tensors(state)
            if n.split(".")[0].split("[")[0] not in scratch and not any(_overlaps(t, o) for _, o in outputs)]


def _verdict(gate, ok, reason=None):
    return {"gate": gate, "verdict": "pass" if ok else "fail", **({} if ok else {"reason": reason})}


def _reason(error):
    """An error as a gate's reason: its first line and, where that only announces a compiler's output, the first error
    in it."""
    lines = str(error).splitlines() or [""]
    found = next((line.strip() for line in lines[1:] if "error" in line.lower()), "") if lines[0].endswith(":") else ""
    return f"{type(error).__name__}: {lines[0][:300]}{' ' + found[-300:] if found else ''}"


def _na(gate, reason):
    return {"gate": gate, "verdict": "na", "reason": reason}


def _rows_range(spec):
    lo, hi = (spec.get("rows") or [1, max(spec.get("tune_rows", [1]))])[:2]
    cap = max(spec.get("tune_rows", [hi]))
    return int(lo), int(min(hi, max(cap, lo)))


def edge_rows(lo, hi):
    """Row counts the edges gate runs: 1, 2, 3, every power of two t from 4 on as t - 1, t, t + 1, and the most."""
    found = {1, 2, 3, hi}
    t = 4
    while t <= hi + 1:
        found.update((t - 1, t, t + 1))
        t *= 2
    return sorted(r for r in found if lo <= r <= hi)


def gate_repeat(bench, module, shape, rows, repeatable=True):
    import torch
    state = bench.inputs(shape, rows, "cuda")
    raw = _run(bench, module, state)
    first = _snapshot(raw)
    torch.cuda.synchronize()
    inputs = [(n, t.detach().clone(), t) for n, t in _inputs(bench, state, list(_tensors(raw)))]
    for attempt in range(4):
        again = _snapshot(_run(bench, module, state))
        torch.cuda.synchronize()
        if repeatable and not all(_equal_bits(a, b) for (_, a), (_, b) in zip(first, again)):
            return _verdict("repeat", False, f"rows {rows}: call {attempt + 2} gave other bytes than call 1")
    changed = [n for n, before, now in inputs if not _equal_bits(before, now)]
    if changed:
        return _verdict("repeat", False, f"rows {rows}: the calls changed input {', '.join(changed)}")
    return _verdict("repeat", True)


def gate_edges(bench, module, shape, lo, hi):
    import torch
    for rows in edge_rows(lo, hi):
        state = bench.inputs(shape, rows, "cuda")
        got = _run(bench, module, state)
        torch.cuda.synchronize()
        reason = bench.check(got, bench.reference(state), state)
        if reason:
            return _verdict("edges", False, f"rows {rows}: {reason}")
    return _verdict("edges", True)


def gate_nonfinite(bench, module, shape, rows, repeatable=True, most=None):
    import torch
    rule, block = getattr(bench, "nan_rule", "propagate"), int(getattr(bench, "nan_block", 0) or 0)
    if rule == "causal" and block:
        rows = min(block + 3, most or block + 3)
    if rows < 2:
        return _na("nonfinite", "a structure of one row has no other row to keep")
    state = bench.inputs(shape, rows, "cuda")
    raw = _run(bench, module, state)
    clean = _snapshot(raw)
    twice = _snapshot(_run(bench, module, state))
    torch.cuda.synchronize()
    # A kernel whose clean calls differ (atomics) is judged by where its outputs are finite, not by their bytes.
    repeatable = repeatable and all(_equal_bits(a, b) for (_, a), (_, b) in zip(clean, twice))
    targets = [(n, t) for n, t in _inputs(bench, state, list(_tensors(raw)))   # the output buffers themselves, not copies
               if t.dtype.is_floating_point and t.dim() >= 1 and t.shape[0] == rows and t.numel()]
    if not targets:
        return _na("nonfinite", "no floating input with one row a call row")
    at = rows - 1 if rule == "causal" else 0           # the row the NaN goes into
    others = slice(0, rows - 1) if rule == "causal" else slice(1, rows)
    if rule == "causal" and block:
        others = slice(0, at // block * block)          # the chunks before the NaN's
    kept = [(t, t[at].clone()) for _, t in targets]
    try:
        for t, _ in kept:
            t[at].view(-1)[0] = float("nan")
        poisoned = _snapshot(_run(bench, module, state))
        torch.cuda.synchronize()
    finally:
        for t, row in kept:   # benches cache their inputs: put the row back
            t[at].copy_(row)
    per_row = [(n, a, b) for (n, a), (_, b) in zip(clean, poisoned) if a.dim() >= 1 and a.shape[0] == rows]
    if not per_row:
        return _na("nonfinite", "no output with one row a call row")
    for n, a, b in per_row:
        if repeatable and not _equal_bits(a[others], b[others]):
            return _verdict("nonfinite", False, f"rows {rows}: a NaN in row {at} changed other rows of output {n}")
        if not repeatable and b[others].is_floating_point() and not torch.equal(torch.isfinite(a[others]),
                                                                                torch.isfinite(b[others])):
            return _verdict("nonfinite", False, f"rows {rows}: a NaN in row {at} reached other rows of output {n}")
    if rule in ("propagate", "causal"):
        floating = [(n, b) for n, _, b in per_row if b.is_floating_point()]
        if floating and not any(bool((~torch.isfinite(b[at])).any()) for _, b in floating):
            return _verdict("nonfinite", False, f"rows {rows}: a NaN in row {at}'s inputs left its outputs finite")
    return _verdict("nonfinite", True)


def gate_sums(bench, module, shape, rows):
    import torch
    if not hasattr(bench, "integer_inputs"):
        return _na("sums", "the bench offers no integer inputs")
    state = bench.integer_inputs(shape, rows, "cuda")
    if state is None:
        return _na("sums", "the bench offers no integer inputs for this shape")
    got = _run(bench, module, state)
    torch.cuda.synchronize()
    exact = bench.integer_reference(state)
    got_t = got if isinstance(got, torch.Tensor) else next(t for _, t in _tensors(got))
    want = exact.to(got_t.dtype)
    if not _equal_bits(got_t.contiguous(), want.contiguous()):
        bad = int((got_t.double() != want.double()).sum())
        return _verdict("sums", False, f"rows {rows}: {bad} outputs differ from the exact sum: a sum not kept in FP32")
    return _verdict("sums", True)


_FUNCTION = re.compile(r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
_ARCH = re.compile(r"arch\s*=\s*sm_(\d+)")


def resource_usage(text):
    """[(arch, function, registers, static shared bytes, local bytes)] from cuobjdump --dump-resource-usage."""
    found, arch = [], None
    for part in re.split(r"(?=arch\s*=\s*sm_\d+)", text):
        m = _ARCH.search(part)
        if m:
            arch = m.group(1)
        for f in _FUNCTION.finditer(part):
            found.append((arch, f.group(1), int(f.group(2)), int(f.group(4)), int(f.group(5))))
    return found


def check_limits(records):
    """(failures, spills) of resource_usage() records against ARCH_LIMITS."""
    failures, spills = [], []
    for arch, function, registers, shared, local in records:
        number = str(arch).rstrip("af")
        regs, static, _ = ARCH_LIMITS.get(number, ARCH_LIMITS["80"])
        shared -= RESERVED_SHARED if number.isdigit() and int(number) >= 90 else 0
        if registers > regs:
            failures.append(f"sm_{arch} {function}: {registers} registers a thread, the most is {regs}")
        if shared > static:
            failures.append(f"sm_{arch} {function}: {shared} static shared bytes, the most is {static}")
        if local:
            spills.append(f"sm_{arch} {function}: {local} bytes of local memory (spills)")
    return failures, spills


def _cuobjdump():
    """cuobjdump from CUDA_HOME, CUDA_PATH, PATH or torch's CUDA home."""
    import os
    exe = "cuobjdump.exe" if os.name == "nt" else "cuobjdump"
    homes = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    try:
        from torch.utils.cpp_extension import CUDA_HOME
        homes.append(CUDA_HOME)
    except ImportError:
        pass
    for home in homes:
        if home and (Path(home) / "bin" / exe).exists():
            return str(Path(home) / "bin" / exe)
    found = shutil.which(exe)
    if not found:
        raise RuntimeError("the limits and pdl gates read the binaries with cuobjdump: none in CUDA_HOME or on PATH")
    return found


def _read_build(kernel_id, archs, root, flag, read):
    """(manifest, records, unread): read(text) of cuobjdump flag's output for every binary of kernel_id built for
    archs (default: every capability its kernel.json claims; a build cached once serves both gates), one binary at a
    time, and what cuobjdump said where it could read none of them. records is None for a Triton kernel, which
    compiles on first use."""
    folder, manifest = kbuild.find(kernel_id, root)
    if manifest["language"] != "cuda" and not manifest.get("cuda"):
        return manifest, None, []
    tool = _cuobjdump()
    archs = archs or [c.replace(".", "") for c in manifest.get("capabilities", [])]   # "10.0a" -> nvcc's "100a"
    out, _, _ = kbuild.build(kernel_id, archs=archs, root=root)
    records, errors, readable = [], [], False
    for b in sorted(p for p in out.rglob("*") if p.suffix in (".so", ".pyd", ".cubin", ".fatbin", ".o")):
        run = subprocess.run([tool, flag, str(b)], capture_output=True, text=True)
        if run.returncode == 0:
            readable = True
            records.extend(read(run.stdout))
        else:
            errors.append(f"{b.name}: {(run.stderr or run.stdout).strip()[:300]}")
    return manifest, records, [] if readable else errors


def gate_limits(kernel_id, archs=None, root=None):
    _, records, _ = _read_build(kernel_id, archs, root, "--dump-resource-usage", resource_usage)
    if records is None:
        return _na("limits", "a Triton kernel compiles on first use")
    if not records:
        return _na("limits", "no device functions found in the build")
    failures, spills = check_limits(records)
    result = _verdict("limits", not failures, "; ".join(failures[:8]))
    result["functions"] = len(records)
    if spills:
        result["spills"] = spills[:16]
    return result


# The opcodes (without their suffixes) that read or write global memory, as cuobjdump -sass prints them from sm_80 to
# sm_121: generic loads and stores count, since they may reach it. A wait on the kernel before it is ACQBULK.
_LOADS = frozenset(("LDG", "LD", "LDGSTS", "LDGMC", "UTMALDG", "UTMAPF", "UBLKCP", "CCTL"))
_WRITES = frozenset(("STG", "ST", "RED", "REDG", "ATOM", "ATOMG", "UTMASTG", "UTMAREDG", "UBLKRED"))
_INSTRUCTION = re.compile(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);")
_PREDICATE = re.compile(r"^@!?U?P\w+\s+")
_CODE_FOR = re.compile(r"code for sm_(\w+)")


def function_name(symbol):
    """A device function's name as written, from its symbol: the last name of an Itanium-mangled nested name, without
    namespaces or template arguments (fp4_kernel from _ZN4crit7kernels8mma_rows..10fp4_kernelILi8E..); an extern "C"
    function's symbol is its name."""
    head = re.match(r"_Z(N?)[LK]*", symbol)
    if not head:
        return symbol
    at, name = head.end(), symbol
    while True:
        length = re.match(r"L?(\d+)", symbol[at:])
        if not length:
            return name
        start = at + length.end()
        name, at = symbol[start:start + int(length.group(1))], start + int(length.group(1))
        if not head.group(1):   # _Z<length><name>: a function at namespace scope
            return name


def _before_wait(arch, symbol, body):
    wait, loads, writes, next_in = None, [], [], False
    for found in _INSTRUCTION.finditer(body):
        offset, text = found.group(1), " ".join(found.group(2).split())
        op = _PREDICATE.sub("", text).split(" ")[0].split(".")[0]
        if op == "PREEXIT":
            next_in = True
        elif wait:
            continue
        elif op == "ACQBULK":
            wait = f"0x{offset}"
        elif op in _LOADS:
            loads.append((f"0x{offset}", text))
        elif op in _WRITES:
            writes.append((f"0x{offset}", text))
    return (arch, symbol, wait, loads, writes, next_in) if wait else (arch, symbol, None, [], [], next_in)


def prewait(text):
    """[(arch, symbol, wait, loads, writes, next_in)] for every function in cuobjdump -sass output: the offset of its
    first wait on the kernel before it (griddepcontrol.wait, ACQBULK; None where it has none), the global loads and
    writes before that wait in program order, [(offset, instruction)] each, and whether it lets the launch after it in
    (griddepcontrol.launch_dependents, PREEXIT)."""
    found, arch = [], None
    for i, part in enumerate(re.split(r"\n[ \t]*Function : ", "\n" + text)):
        if i:
            symbol, _, body = part.partition("\n")
            found.append(_before_wait(arch, symbol.strip(), body))
        marks = _CODE_FOR.findall(part)   # an ELF's architecture, named before its first function
        if marks:
            arch = marks[-1]
    return found


def check_pdl(records, declared):
    """(failures, lost) of prewait() records against declared, the functions kernel.json's loads_before_wait names. A
    function that writes global memory before its wait fails (the kernel before it may still read or write there), as
    does one that loads before it and is not declared (it may read what that kernel has not written yet), one that
    never lets the launch after it in, and a declared name no waiting function has. A declared function that loads
    nothing before its wait has lost the overlap it was written for (the compiler moved the wait up): reported, not
    failed. One line an architecture and function, with how many of its builds (template instances) it holds for."""
    builds, failures, lost, waiting = {}, {}, {}, set()
    for arch, symbol, wait, loads, writes, next_in in records:
        if wait is None:
            continue
        name = function_name(symbol)
        where = f"sm_{arch} {name}"
        waiting.add(name)
        builds[where] = builds.get(where, 0) + 1
        if writes:
            reason = f"writes global memory before its wait ({writes[0][1]} at {writes[0][0]}, the wait at {wait})"
        elif loads and name not in declared:
            reason = (f"loads global memory before its wait ({loads[0][1]} at {loads[0][0]}, the wait at {wait}) and "
                      "loads_before_wait does not name it")
        elif not next_in:
            reason = ("never lets the launch after it in (griddep_start, or griddep_launch_dependents once its inputs are "
                      "read), so that kernel's blocks start only when its own last one has ended")
        else:
            reason = None
        if reason:
            failures.setdefault(where, [reason, 0])[1] += 1
        elif name in declared and not loads:
            lost.setdefault(where, [f"declared to load before its wait, and loads nothing before it (the wait at "
                                    f"{wait}): the overlap with the kernel before it is lost", 0])[1] += 1
    found = [f"{w}: {r} in {n} of its {builds[w]} builds" for w, (r, n) in failures.items()]
    found += [f"loads_before_wait names {n}, and no function of the build by that name waits on the kernel before it"
              for n in sorted(set(declared) - waiting)]
    return found, [f"{w}: {r} in {n} of its {builds[w]} builds" for w, (r, n) in lost.items()]


def gate_pdl(kernel_id, archs=None, root=None):
    manifest, records, unread = _read_build(kernel_id, archs, root, "-sass", prewait)
    if records is None:
        return _na("pdl", "a Triton kernel compiles on first use")
    if unread:   # cuobjdump -sass runs nvdisasm, which it finds beside itself or on PATH
        raise RuntimeError("cuobjdump -sass read none of the binaries: " + "; ".join(unread[:3]))
    records = list({(r[0], r[1]): r for r in records}.values())   # a function in an object and in its library: once
    waiting = [r for r in records if r[2] is not None]
    if not waiting:
        return _na("pdl", "no function waits on the kernel before it (griddepcontrol.wait)")
    failures, lost = check_pdl(records, manifest.get("loads_before_wait") or {})
    result = _verdict("pdl", not failures, "; ".join(failures[:8]))
    result["functions"] = len(waiting)
    result["early"] = sum(1 for r in waiting if r[3])
    if lost:
        result["lost"] = lost[:16]
    return result


def run_structure(bench, module, spec, shape):
    """Gates nonfinite, repeat, edges and sums for one structure on one shape."""
    lo, hi = _rows_range(spec)
    repeatable = spec.get("repeatable", True)
    rows = min(max(3, lo), hi)
    results = []
    for gate, call in (("nonfinite", lambda: gate_nonfinite(bench, module, shape, rows, repeatable, hi)),
                       ("repeat", lambda: gate_repeat(bench, module, shape, rows, repeatable)),
                       ("edges", lambda: gate_edges(bench, module, shape, lo, hi)),
                       ("sums", lambda: gate_sums(bench, module, shape, rows))):
        try:
            results.append(call())
        except Exception as error:  # noqa: BLE001 - a gate's failure on one shape, reported with its reason
            results.append(_verdict(gate, False, _reason(error)))
    return results


def gates(kernel_id, *, model=None, shapes=None, structures=None, tuning=None, archs=None, root=None, limits=True,
          log=print):
    """Run the gates over kernel_id's structures. Returns {"kernel", "structures": {structure: [{"shape", "gates"}]},
    "limits", "pdl", "passed"}. limits: also the gates read from a build for every architecture (limits and pdl)."""
    from .model import Model
    from .sweep import _bench_class
    folder, manifest = kbuild.find(kernel_id, root)
    chosen = structures or [s for s, spec in manifest.get("structures", {}).items() if spec.get("bench")]
    loaded = Model(model) if model else None
    module = kbuild.load(kernel_id, tuning=tuning, root=root)
    # The untuned build, as the sweep hands it to its benches (bench.default): some compare bits with it.
    default = kbuild.load(kernel_id, root=root, shipped=False)
    report = {"kernel": kernel_id, "structures": {}}
    for s in chosen:
        spec = manifest["structures"][s]
        if not spec.get("bench"):
            continue
        bench = _bench_class(folder, spec["bench"])
        bench.default = default
        found = (shapes or {}).get(s) if shapes else (bench.shapes(loaded) if loaded else [])
        seen, rows = set(), []
        for shape in found or []:
            key = json.dumps({f: shape.get(f) for f in spec.get("key", [])}, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            results = run_structure(bench, module, spec, shape)
            rows.append({"shape": {f: shape.get(f) for f in spec.get("key", [])}, "gates": results})
            log(f"{kernel_id}/{s} {key}: " + ", ".join(f"{r['gate']} {r['verdict']}" for r in results))
        report["structures"][s] = rows
        _RESTORE.clear()
    if limits:
        report.update(build_gates(kernel_id, archs, root, log))
    verdicts = [g["verdict"] for rows in report["structures"].values() for r in rows for g in r["gates"]]
    verdicts += [report[g]["verdict"] for g in BUILD_GATES if g in report]
    report["passed"] = "fail" not in verdicts
    return report



def build_gates(kernel_id, archs=None, root=None, log=print):
    """{"limits": verdict, "pdl": verdict}: the gates read from kernel_id's build for every architecture. The build
    and cuobjdump serve both (built once, cached): where the first gate could not build or read it, the second fails
    with the same reason without trying again."""
    found, failed = {}, None
    for gate, call in (("limits", gate_limits), ("pdl", gate_pdl)):
        if failed:
            found[gate] = _verdict(gate, False, failed)
        else:
            try:
                found[gate] = call(kernel_id, archs, root)
            except Exception as error:  # noqa: BLE001 - a build or a read that failed, reported with its reason
                failed = _reason(error)
                found[gate] = _verdict(gate, False, failed)
        log(f"{kernel_id} {gate}: {found[gate]['verdict']}")
    return found


# Planted controls: each a bench whose kernel breaks one gate (torch ops stand in for the kernel). controls() runs every
# gate on each and reports which gates it failed; its control's gate must be among them, and only the control's gate
# for the clean control.

class _RowSum:
    """Row sums of a [rows, K] FP32 matrix: the clean control, which passes every gate."""
    structure = "control-clean"
    K = 4099   # not a multiple of the tile below

    def inputs(self, shape, rows, device):
        import torch
        g = torch.Generator(device="cpu").manual_seed(7)
        x = torch.randn(rows, self.K, generator=g).to(device)
        return {"x": x, "out": torch.empty(rows, device=device)}

    def run(self, module, s):
        import torch
        torch.sum(s["x"], dim=1, out=s["out"])
        return s["out"]

    def reference(self, s):
        return s["x"].double().sum(1)

    def check(self, got, want, s):
        bad = int(((got.double() - want).abs() > 1e-3 * (1 + want.abs())).sum())
        return None if bad == 0 else f"{bad} sums off"

    def first_row(self, out):
        return out[0]


class _DropsNan(_RowSum):
    """A row maximum that skips NaN, as fmax does: fails nonfinite."""
    structure = "control-drops-nan"

    def run(self, module, s):
        import torch
        s["out"].copy_(torch.nan_to_num(s["x"], nan=float("-inf")).amax(1))
        return s["out"]

    def reference(self, s):
        return s["x"].double().amax(1)


class _RunningSum(_RowSum):
    """A running sum over the rows (row t the sum of rows 0 .. t), a causal structure: clean under nan_rule causal."""
    structure = "control-causal"
    nan_rule = "causal"
    K = 64

    def run(self, module, s):
        import torch
        torch.cumsum(s["x"].sum(1), dim=0, out=s["out"])
        return s["out"]

    def reference(self, s):
        return s["x"].double().sum(1).cumsum(0)


class _LeaksBackwards(_RunningSum):
    """A running sum taken from the last row back, a causal structure that leaks: fails nonfinite."""
    structure = "control-leaks-backwards"

    def run(self, module, s):
        import torch
        s["out"].copy_(torch.flip(torch.cumsum(torch.flip(s["x"].sum(1), [0]), 0), [0]))
        return s["out"]

    def reference(self, s):
        return s["x"].double().sum(1).flip(0).cumsum(0).flip(0)


class _ChunkMixes(_RunningSum):
    """A running sum whose chunks of 4 rows mix each row with its whole chunk (a NaN reaches its chunk's earlier
    rows, never an earlier chunk's): clean under nan_block 4."""
    structure = "control-chunk-mixes"
    nan_block = 4

    def run(self, module, s):
        import torch
        rows = s["x"].shape[0]
        sums = s["x"].sum(1)
        chunk = torch.arange(rows, device=sums.device) // 4
        own = torch.zeros(int(chunk.max()) + 1, device=sums.device).index_add_(0, chunk, sums * 0.0)  # 0 x NaN
        torch.cumsum(sums, dim=0, out=s["out"])
        s["out"].add_(own[chunk])
        return s["out"]


class _Atomic(_RowSum):
    """Row sums by atomic adds in an order that changes from call to call: fails repeat. Its terms are positive, so no
    sum cancels to near zero, where the order's rounding alone would pass check's tolerance and fail edges too."""
    structure = "control-atomic"
    K = 1 << 16

    def inputs(self, shape, rows, device):
        s = _RowSum.inputs(self, shape, rows, device)
        s["x"].abs_()
        return s

    def run(self, module, s):
        import torch
        rows = s["x"].shape[0]
        index = torch.arange(rows, device=s["x"].device).repeat_interleave(self.K)
        s["out"].zero_().index_add_(0, index, s["x"].reshape(-1))
        return s["out"]


class _WritesInput(_RowSum):
    """Row sums that write into their input: fails repeat."""
    structure = "control-writes-input"

    def run(self, module, s):
        s["x"][0, 1] += 1.0
        return _RowSum.run(self, module, s)


class _DropsTail(_RowSum):
    """Row sums that run rows in tiles of 16 and skip a partial last tile: fails edges at 17 rows (passes at 16)."""
    structure = "control-drops-tail"

    def run(self, module, s):
        import torch
        rows = s["x"].shape[0]
        whole = rows // 16 * 16 if rows >= 16 else rows
        s["out"].zero_()
        torch.sum(s["x"][:whole], dim=1, out=s["out"][:whole])
        return s["out"]


class _HalfDot:
    """A dot product of integer operands summed in FP16: fails sums (the clean twin sums in FP32)."""
    structure = "control-half-sum"
    K, N = 8192, 64
    half = True

    def _make(self, rows, device):
        import torch
        g = torch.Generator(device="cpu").manual_seed(3)
        x = torch.randint(0, 16, (rows, self.K), generator=g).float()
        w = torch.randint(0, 16, (self.N, self.K), generator=g).float()
        w[:, self.K // 2:] = -w[:, :self.K // 2]   # the second half mirrors the first: partial sums large, result 0
        w[:, -1] += torch.arange(self.N).float() % 7
        return x.to(device), w.to(device)

    def inputs(self, shape, rows, device):
        import torch
        x, w = self._make(rows, device)
        return {"x": x, "w": w, "out": torch.empty(rows, self.N, device=device)}

    integer_inputs = inputs

    def integer_reference(self, s):
        return s["x"].double() @ s["w"].double().t()

    def reference(self, s):
        return self.integer_reference(s)

    def run(self, module, s):
        import torch
        if not self.half:
            s["out"].copy_(s["x"] @ s["w"].t())
            return s["out"]
        acc = torch.zeros_like(s["out"], dtype=torch.float16)
        for lo in range(0, self.K, 128):   # each chunk's 128 terms in FP32, the running sum in FP16
            acc = acc + (s["x"][:, lo:lo + 128] @ s["w"][:, lo:lo + 128].t()).half()
        s["out"].copy_(acc.float())
        return s["out"]

    def check(self, got, want, s):
        return None

    def first_row(self, out):
        return out[0]


class _FloatDot(_HalfDot):
    structure = "control-fp32-sum"
    half = False


CONTROLS = {"control-clean": (_RowSum, None), "control-drops-nan": (_DropsNan, "nonfinite"),
            "control-atomic": (_Atomic, "repeat"), "control-writes-input": (_WritesInput, "repeat"),
            "control-drops-tail": (_DropsTail, "edges"), "control-half-sum": (_HalfDot, "sums"),
            "control-fp32-sum": (_FloatDot, None), "control-causal": (_RunningSum, None),
            "control-leaks-backwards": (_LeaksBackwards, "nonfinite"), "control-chunk-mixes": (_ChunkMixes, None)}

LIMITS_CONTROL = """
Fatbin elf code:
================
arch = sm_120
code version = [1,8]

Resource usage:
 Function control_too_many_registers:
  REG:300 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function control_too_much_shared:
  REG:32 STACK:0 SHARED:65536 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function control_fits:
  REG:64 STACK:0 SHARED:1024 LOCAL:16 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
"""


# The pdl gate's control: SASS of six functions under a declaration {control_declared, control_lost, control_gone}.
# Three fail (a store before the wait; an undeclared load before it; the launch after it never let in), control_gone is
# declared and does not exist (a fourth failure), control_lost is declared and its wait comes first (lost), and the
# rest pass.
PDL_CONTROL = """
Fatbin elf code:
================
arch = sm_120a
code version = [1,8]

    code for sm_120a
        Function : _Z20control_writes_earlyPfPKf
        /*0000*/                   LDC R1, c[0x0][0x37c] ;                     /* 0x0000df00ff017b82 */
        /*0010*/                   STG.E desc[UR4][R2.64], RZ ;                /* 0x000000ff02007986 */
        /*0020*/                   ACQBULK ;                                   /* 0x000000000000782e */
        /*0030*/                   PREEXIT ;                                   /* 0x000000000000782d */
        /*0040*/                   EXIT ;                                      /* 0x000000000000794d */
        Function : _ZN4crit7kernels7control19control_loads_earlyILi4EEEvPfPKf
        /*0000*/                   LDC R1, c[0x0][0x37c] ;                     /* 0x0000df00ff017b82 */
        /*0010*/               @P0 LDG.E.128 R4, desc[UR4][R2.64] ;            /* 0x0000000402040981 */
        /*0020*/                   ACQBULK ;                                   /* 0x000000000000782e */
        /*0030*/                   PREEXIT ;                                   /* 0x000000000000782d */
        /*0040*/                   STG.E desc[UR4][R6.64], R4 ;                /* 0x0000000406007986 */
        Function : _ZN4crit7kernels7control16control_declaredILi4EEEvPfPKf
        /*0000*/                   LDG.E.128 R4, desc[UR4][R2.64] ;            /* 0x0000000402047981 */
        /*0010*/                   ACQBULK ;                                   /* 0x000000000000782e */
        /*0020*/                   PREEXIT ;                                   /* 0x000000000000782d */
        /*0030*/                   STG.E desc[UR4][R6.64], R4 ;                /* 0x0000000406007986 */
        Function : _ZN4crit7kernels7control12control_lostILi4EEEvPfPKf
        /*0000*/                   ACQBULK ;                                   /* 0x000000000000782e */
        /*0010*/                   PREEXIT ;                                   /* 0x000000000000782d */
        /*0020*/                   LDG.E.128 R4, desc[UR4][R2.64] ;            /* 0x0000000402047981 */
        /*0030*/                   STG.E desc[UR4][R6.64], R4 ;                /* 0x0000000406007986 */
        Function : _ZN4crit7kernels7control18control_holds_nextILi4EEEvPfPKf
        /*0000*/                   ACQBULK ;                                   /* 0x000000000000782e */
        /*0010*/                   LDG.E.128 R4, desc[UR4][R2.64] ;            /* 0x0000000402047981 */
        /*0020*/                   STG.E desc[UR4][R6.64], R4 ;                /* 0x0000000406007986 */
        Function : control_never_waits
        /*0000*/                   LDG.E R4, desc[UR4][R2.64] ;                /* 0x0000000402047981 */
        /*0010*/                   STG.E desc[UR4][R6.64], R4 ;                /* 0x0000000406007986 */
"""
PDL_CONTROL_DECLARED = {"control_declared": "weights", "control_lost": "weights", "control_gone": "weights"}


def controls():
    """Every planted control through every gate: {control: {"failed": [gates], "expected": gate or None, "ok": bool}},
    and "control-limits" and "control-pdl": the build gates' controls. A control is ok when it fails exactly the gate
    it was built for."""
    spec = {"rows": [1, 64], "tune_rows": [64]}
    report = {}
    for name, (cls, expected) in CONTROLS.items():
        bench = cls()
        failed = [r["gate"] for r in run_structure(bench, None, spec, {}) if r["verdict"] == "fail"]
        report[name] = {"failed": failed, "expected": expected,
                        "ok": failed == ([expected] if expected else [])}
    failures, spills = check_limits(resource_usage(LIMITS_CONTROL))
    report["control-limits"] = {"failed": failures, "spills": spills, "ok": len(failures) == 2 and len(spills) == 1}
    failures, lost = check_pdl(prewait(PDL_CONTROL), PDL_CONTROL_DECLARED)
    report["control-pdl"] = {"failed": failures, "lost": lost, "ok": len(failures) == 4 and len(lost) == 1}
    return report
