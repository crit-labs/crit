# Writing a kernel template

crit's kernels live in `kernels/techniques/<family>/<id>/`: source only, built for the engine's device
(`crit kernels build`), with knobs a sweep tunes for its model (`crit kernels sweep`). This page is the contract
every kernel follows. `projections/decode-gemv` (structure `gemv-cuda`) is the worked example.

## Folder

```text
kernels/techniques/<family>/<id>/
  kernel.json        what it is, its operations, sources, structures and their knobs
  bench.py           one bench class per tunable structure (crit_kernels.sweep's interface)
  TECHNIQUE.md       its page for any engine: the problem, when it helps, how it works, how to port it, sources
  entry.json         its facts, which the search and the symptom index read (../inference/README.md#writing-a-technique)
  README.md          what it computes, formats, GPUs, numerics, how it was checked, and the vendor or open library
                     it is measured against at the same arithmetic (a measured number names device, model, workload)
  <sources>          CUDA/C++ sources (a CUDA kernel), named in kernel.json. A file with no device code (the torch
                     glue that checks tensors and calls a launcher) is a .cpp, compiled by the host compiler, and takes
                     torch from "crit_kcore/torch.cuh", not <torch/torch.h>: that header is all of libtorch's C++
                     frontend, about 40 s of nvcc a file, most of a kernel's first build. A kernel template
                     instantiated for many run options (formats, types, row counts) puts each option's instances in a
                     file of its own (decode-gemv's gemv_<format>.cu), so a first build compiles them side by side;
                     kernel.json lists the device files that take longest to compile first (a build starts them first)
  torch-ext/
    torch_binding.cpp, torch_binding.h   the ops (TORCH_LIBRARY_EXPAND / REGISTER_EXTENSION, registration.h)
    <package>/       the Python package plugins import: __init__.py and any Triton modules
  tests/             pytest against the operation's reference, loading the kernel with crit_kernels.build.load
  tunings/           optional: <capability>.json, sweeps' tables for one compute capability (crit kernels ship;
                     README.md#shipped-tunings), outside the kernel's source digest
```

Families: `projections`, `attention`, `recurrence`, `experts`, `norms`, `sampling`.

**Engines hold on to the Python package.** An engine package carries copies of its plugins, never of the kernels: a
copy taken from an earlier crit calls the functions of the installed one. So a function a plugin calls keeps its name,
its parameters keep their names and places, and both keep their meaning. A new parameter goes at the end, one that
lost its use stays and is not read, and the kernel's tests hold the older call to today's bits (mma-rows' `mm_rows`
and `plan`).

## The kernel core

A kernel is a technique composed from the core's building blocks ([core/README.md](core/README.md)): include
`crit_kcore/<area>.cuh` in CUDA (the build puts `kernels/core/include` on every kernel's include path) or
`from crit_kcore import <area>` in Triton. Use a core block instead of a private copy: a decoder, an MMA wrapper, a
pipeline or a reduction improved in the core improves every kernel that uses it. A block that more than one technique
needs, or that a new GPU generation changes, belongs in the core with a device test in `core/tests/`; what only one
technique's algorithm does stays in that technique. A change to the core rebuilds every kernel and stales its tuning.

## Kernels that fuse

A decode kernel's work is often smaller than the launches around it: at a few rows a GEMV reads its weights in
microseconds, and the element-wise kernels before and after it (a gated activation, a split-K sum, gates) each cost
a launch and a gap for a few kilobytes. Write a kernel so its neighbours can join it:

- **A core loop between two hooks.** The kernel's heavy loop (decode, dot, accumulate) is one function; a `PRO`
  constexpr picks how it loads its operand (plain, or made from the inputs of the call before it, such as `act(gate) *
  up`), an `EPI` constexpr how it finishes each output where it is complete (a plain store, or the call after it, such
  as silu_gates' activation and gates). Each hook calls the kernel core's one definition (`crit_kcore.epilogue`:
  `act_mul`, `silu_gates`, `act`) on the same rounded values the separate kernel sees, and the separate kernel calls the
  same definition, so the fused and separate forms give the same bits. A split reduce applies the epilogue where the sum
  completes (decode-gemv's `_reduce_kernel`). A prologue runs in every program that reads the operand, so its work is
  repeated by the output's programs: time it against the separate kernel before a plugin offers it (decode-gemv's
  act_mul prologue is 2 to 4 times slower than the launch it saves; its epilogue is faster). In a CUDA kernel the hook
  is a value of the launch (mma-rows' `Epilogue`): one compiled kernel takes every hook.
- **Programmatic dependent launch.** On compute capability 9.0 and newer a dependent kernel may start before the
  one it reads finishes. A product loads what does not depend on the previous kernel (its first weights), waits, then
  lets the next kernel in (`griddep_start` in `crit_kcore/load.cuh`; `gdc_wait` and `gdc_launch_dependents` from
  `crit_kcore.load`, no-ops where Triton lacks them): the next kernel's blocks start as this one's leave the GPU, and
  wait there themselves. A small kernel that loads nothing before its wait (a norm, a sum, gates) lets the next one in
  first, then waits (`gdc_relay` from `crit_kcore.load`): the product behind a chain of them loads its first weights
  while they run. A product that lets the next one in before its wait is slower, their loads queue together; a kernel
  that never lets it in holds it back until its own last block has ended. Launch with `launch_pdl=True` (Triton) or the
  programmatic attribute (CUDA, `launch_programmatic`). It changes no value; keep a module switch (decode-gemv's
  `triton_any.PDL`) for the A/B.
- **Same bits, or relaxed only.** A hook that keeps the separate calls' bits is free in every exactness setting and
  is offered through the plugins' fused-call contract ([Fused calls](../docs/PLUGINS.md#fused-calls)). A fusion
  that changes arithmetic (a norm summed in the GEMV's order, an activation quantized another way) is a numerics
  change: it sits behind a plugin option only `relaxed` allows, and Eval measures it.
- **Test the fused form against the separate kernels**, bit for bit, at every row count and split plan, with and
  without programmatic launch, and once inside a captured graph (decode-gemv's tests).

Count a decode round's launches before choosing what to fuse (an nsys trace with `--cuda-graph-trace=node`): the
kernels that run once per projection or layer for a few microseconds are the candidates, the heavy loops are not.

## Kernels a step launches often

A decode step is a chain of hundreds of launches, each waiting for the one before it, most of them a few microseconds
long. What makes them fast there (mma-rows' row tile, measured in captured rounds on an RTX 5090):

- **Few launches.** One more in the chain costs about 0.5 us however little it does. Take the neighbour's work in, and
  give a CTA whole outputs and its warps the parts of their sums: the parts meet in shared memory, while parts in
  several CTAs go through L2 and wait for the last of them.
- **Loads before the wait** of everything no kernel of a run writes: the first step of weights is in flight while the
  launch ahead ends.
- **Every CTA resident at once.** Size the grid by `multiprocessors()` or `resident_ctas()` (`crit_kcore/device.cuh`):
  CTAs the GPU has no room for start when others have ended (208 whole-multiprocessor CTAs on 170 multiprocessors made
  a step 9% slower). Up to 128 registers a thread, a multiprocessor holds 16 warps.
- **The L2 for what is read again.** A step reads gigabytes of weights once each. Loaded with `ldg16_once` their lines
  leave the L2 first, and the rows every CTA reads stay: 1 to 3% off a step. A kernel whose CTAs read a weight again
  (mma-rows' prompt tile) loads them plainly.
- **Whole cache lines from L1.** It delivers one a clock, and a quad whose lanes each read a run of their own takes four
  a load. Where a CTA reads many rows, let the four read a line together and exchange its pieces (`quad_exchange`): 10
  to 25% off NVFP4 products of 8 and 16 rows, a loss for few rows.
- **Small code.** One kernel for every shape, its sizes values of the launch and its rare paths out of its loops: 10 KB
  more in the FP8 row tile made a step 8% slower.

Judge a change in the engine's own rounds, drafted ones too. A bench that goes round a few matrices finds a part of them
still in the L2, which no step does: it showed 7 to 13% for the load above that a step gains 1 to 3% by.

## kernel.json

```json
{
  "schema": "crit-kernel-v1",
  "id": "decode-gemv",
  "family": "projections",
  "title": "one line",
  "package": "decode_gemv",
  "language": "cuda",
  "launches": ["crit::kernels::decode_gemv::", "_decode_kernel"],
  "operations": ["nvfp4-projection", "fp8-row-projection"],
  "sources": ["decode_gemv_cuda/gemv_nvfp4.cu", "decode_gemv_cuda/binding.cpp", "torch-ext/torch_binding.cpp"],
  "capabilities": ["8.0", "8.6", "8.9", "9.0", "10.0a", "12.0a"],
  "libraries": [],
  "structures": {
    "gemv-cuda": {
      "what": "one line",
      "call": "the package function the bench calls",
      "rows": [1, 16],
      "tune_rows": [1, 2, 4, 8, 16],
      "key": ["weights", "N", "K"],
      "exactness": "row-exact",
      "knobs": {
        "WARPS": {"values": [2, 4, 8], "default": 4, "what": "warps a block"},
        "WPR": {"values": [1, 2, 4], "default": 1, "order": true, "what": "..."}
      },
      "default_rows": [{"rows": [3, 4], "knobs": {"WARPS": 8}}],
      "yardstick": {"library": "cuBLAS (torch.matmul) on the weights widened to BF16 once"},
      "bench": "bench.py:GemvCuda"
    }
  }
}
```

- `operations`: ids from a technique's `operations.json` the kernel computes (an Inference technique's or a model
  technique's; the operation's reference and tolerance live there, and as code in `crit_kernels/contracts.py`). A
  structure that computes only some of them names those in its own `operations` (a page write beside attention readers,
  a convolution beside scans); CI's `contracts.problems()` refuses a kernel that names none or one no technique defines.
- `launches`: the kernels it launches as a kernel trace names them (`crit eval kernels`, `crit run ... profile`), so
  `crit kernels rank --trace TRACE` gives each kernel its share of an engine's GPU time and names the kernels that
  launched nothing: a crit namespace with `::` (every kernel under it), or a name as written (a Triton kernel's
  function, a CUDA kernel outside crit's namespaces), read without template arguments and anonymous namespaces.
  `crit_kernels/tests/test_launches.py` holds it to the sources.
- `profile_family` (optional): the family `crit profile` files its kernels under where its folder's family does not
  say what they compute (an experts template's matrix products, which dense projections run too, are `gemm`; its
  routing kernels stay `routing`), one of `crit.profile.PROFILE_FAMILIES`.
- `launch_families` (optional): `{entry of launches: family}` for a launch that does other work than the template's
  family says, which `crit profile` and `crit run ... profile` both file under that family (an expert cache's fills,
  copies of bundles read from mapped host memory over the link, are `copies`, beside its plan, which is `routing`).
  A family both profiles have: `copies`, `attention`, `recurrence`, `norms` or `routing`
  (`crit_kernels.launches.declared_family`).
- `language`: `cuda` (compiled with torch's extension builder for the current GPU) or `triton` (no compile step;
  CUDA sources beside the Triton modules: `cuda` below).
  CUDA is the backend built today; another backend adds its language and capability names.
- `capabilities`: compute capabilities it builds and runs on; an `a` suffix where it uses architecture-specific
  instructions. `crit kernels build ID --arch 80 --arch 86 --arch 89 --arch 90a --arch 100a --arch 120a` checks the
  build for each, and CI's kernels workflow builds every one listed. A build is not a run: the README says which
  GPUs the kernel was run and measured on.
- `formats` (optional, CUDA): `{weight format: [the sources only that format needs]}` for a kernel that serves
  several weight formats, `[]` for a format whose code shares files with the others'. A build compiles the formats its
  engine's loads asked for (crit_plugins records them, `CRIT_KERNEL_FORMATS` carries them to the build) and leaves the
  others' files out; `crit_formats.h` defines `CRIT_FORMAT_<format>` 1 or 0 (other characters than letters, digits
  and `_` as `_`), so the dispatch instantiates and calls only the compiled ones (`#if CRIT_FORMAT_nvfp4`), and the
  package's Python calls take their ops from `_crit_formats.ops_for(format)`: a format the build lacks gets a build
  of every format with the same tuning, the same bits, on its first call. Include `crit_formats.h` in every file that
  tests a `CRIT_FORMAT_*`, so a missing header fails the build instead of dropping formats. A sweep, a build for
  other architectures (`--arch`) and a build outside an engine compile every format. decode-gemv (a file a format),
  mma-rows (two a format) and grouped-experts (one file, a switch) declare them.
- `loads_before_wait` (optional): `{function: what it reads}` for a kernel that reads global memory before its
  programmatic launch's wait (`griddep_wait`), to overlap the kernel before it: only data no kernel of a run writes,
  such as weights. The pdl gate fails any other read before a wait, and reports a named function whose build reads
  nothing before it (the compiler moved the wait up).
- A **structure** is one way of computing an operation (a CUDA-core GEMV, a tensor-core tile, a split-K reader). Its
  `knobs` are the constants that only change speed (warps, rows a warp owns, tiles, stages, splits, loads in flight,
  Triton's `BLOCK_*`, `num_warps`, `num_stages`). Mark a knob `"order": true` when it changes the summation order: a
  shape then keeps one value of it for every row count, so a row's bits never depend on the rows beside it, and
  a sweep's table leaves it at its default (the faster order goes to a table apart, `orders/ID.json`). A knob a
  per-matrix plan reads (one choice a matrix, whatever the row count) is marked the same way.
- `exactness`: what the bits of a row may depend on, the structure's promise
  ([the levels](README.md#exactness), `crit_kernels/exactness.py`). `declared`: the kernel's declared order, the bits
  every implementation of that order gives (the CPU tier's rows, the decode rows, a prompt GEMM in the same order).
  `exact`: the bits of another structure of the kernel, which `bits_of` names (a prompt tile with its decode tile's
  bits, a fused launch with the split launch's). `row-exact`: an order of its own that follows the shape and the
  tuning only, so a row's bits never depend on the rows beside it, the row count or a prompt chunk's length.
  `repeatable`: the same call gives the same bits again and nothing more (a split of K that follows the row count,
  the tensor cores' own order over a tile that follows the token count); say the order it sums in under `order`. A
  level keeps what the levels below it keep. Every structure states one, the fast ones too: an engine chooses
  between them by the level it asks for, and the sweep drops a configuration of a row-exact or higher structure
  whose row 0 differs from row 0 computed alone. Precision is not a level: quantized activations or 16-bit operands
  are the structure's arithmetic, in its `what`.
- `default` knobs plus `default_rows` (knob overrides by row range, shape independent) are what an untuned build runs. A
  constant that becomes a knob keeps its value as the default, so untuned engines keep their bits and speed.
- `yardstick`: the best vendor or open library at the structure's arithmetic, which the sweep times on the same
  shapes beside the tuned kernel (the bench's `yardstick(state)`), or `null` where none computes it; the report then
  gives the kernel's achieved GB/s against the device. A template earns its place by matching or beating it.
- `cuda` (a Triton kernel with CUDA sources beside its Triton modules, `attention/paged-kv-attention`): the sources
  are compiled like a CUDA kernel's (the build's cache and key, its device's architecture or `--arch`'s, its
  `crit_tuning.h` and sweep builds of a chunk of configurations each, `select()`), one shared library a **variant**,
  the compile-time choices the package's code makes a call by (query dtype, page kind, head widths), on the variant's
  first call or ahead of it; the Triton modules load as before. Fields:

  ```json
  "cuda": {
    "sources": ["torch-ext/paged_kv_attention/cuda_window.cu"],
    "structures": ["cuda-window", "cuda-fused", "cuda-prefill"],
    "variant": {"T": [0, 1], "KIND": [0, 1, 2, 3], "D": [64, 128, 256], "DV": [64, 128, 256]},
    "device": {"SMEM": "shared_memory_per_block_optin"},
    "check": [{"T": 0, "KIND": 0, "D": 256, "DV": 256}],
    "flags": []
  }
  ```

  `sources`: paths in the kernel's folder, compiled together with nvcc into one library a variant (`-shared`, C++17,
  `-I` the build's include folder: `crit_tuning.h` and the core headers they use); `structures`: the structures whose
  knobs the sources read from `crit_tuning.h` (the sweep compiles their builds on CPU workers and holds the GPU only to
  time a finished one); `variant`: each field's allowed values, passed as `-DCRIT_VARIANT_<field>=<value>`; `device`:
  variant fields filled from the GPU's properties (torch's names), so a library is built for the device it runs on;
  `check`: the variants `crit kernels build ID --arch ...` compiles for every architecture (the device fields left to
  the source's defaults); `flags`: extra nvcc flags.
- `key`: the shape fields the tuning table is keyed by (a GEMV: `N`, `K`; attention: head dim, heads, page size).
- `rows`: the row (token) counts the structure takes; `tune_rows`: the counts the sweep times (a timed count's pick
  serves the counts above the previous timed count up to it, and the last also serves every count above it);
  `tune_weights`, optional, one weight per timed count (in sorted order) when the order knobs must favour some
  counts, such as long prompt chunks over short ones.
- `alias`: a structure another kernel's code runs. `{"kernel": ID, "of": S}` (int-block-experts' rows of decode-gemv's
  rows-int-block): the same knobs as S, and the kernel's Python calls forward to ID's package through the generated
  `_crit_aliases.py` (`from ._crit_aliases import module`; `module("rows")` is ID's package). That package is built with
  this kernel's tuning table for the alias where the table names one, else with ID's own tuning
  (`CRIT_KERNEL_TUNING/ID.json`) or its defaults. A sweep of the alias (its own bench, calling this kernel's API) tunes
  the code that runs, and `select()` on the alias selects S there.
- `retired` (beside `structures`): `{old structure: {"into": S, "defaults": {...}, "key": {...}, "knobs": {...}}}` moves
  a tuning's table for a structure that left the kernel into the one that replaced it when the kernel is built
  (`crit_kernels.build.retire`; decode-gemv's per-format GEMVs into gemv-cuda and gemv-triton). A structure's own
  `retired_knobs` (`{name: why}`) drops a knob that left it.

## Knobs in code

CUDA: include `crit_tuning.h` (generated by the build). Per structure `S` (its id, `-` as `_`) it defines
`CRIT_CONFIGS_S(X)`, which expands `X(index, knob values in kernel.json order)` for every configuration the tuning uses
(index 0 is always the defaults), and `crit_lookup_S(key fields..., rows)`, the index for a call. Template the kernel
on its knobs and dispatch:

```cpp
switch (crit_lookup_gemv_cuda(WF, N, K, M)) {   // WF: the weight format, the key's first field
#define CASE(index, warps, rows, wpr, pref, stream) \
  case index: return dispatch_rows<warps, rows, wpr, pref, stream, X, O>(M, ...);
  CRIT_CONFIGS_gemv_cuda(CASE)
#undef CASE
  default: return false;
}
```

A sweep build defines `CRIT_SWEEP_BUILD`: instantiate only what the bench calls (its dtype, its `tune_rows`), so each of
the sweep's hundreds of builds compiles in seconds.

Triton: the package gets `_crit_tuning.py`; read a call's knobs with
`from ._crit_tuning import knobs; k = knobs("structure-id", {"N": n, "K": k}, rows)` and pass them as `tl.constexpr`
block sizes and `num_warps`/`num_stages`. A structure whose knobs follow the row count launches through
`_crit_tuning.launch(kernel, "structure-id", key, k, call)`, where `call(knobs)` gives the launch's
`(grid, arguments, options)` for a knob set: a compiled kernel's first launch then compiles the shape key's other knob
sets too (`variants("structure-id", key)`), so a request after load compiles nothing whatever its row count. A
structure whose row count is a constant of its kernel compiles per row count anyway: its caller warms the counts it
serves.

Triton also specializes a launch's runtime arguments: an integer equal to 1 becomes a constant, one divisible by 16 says
so, a pointer says it is 16-byte aligned, and each mix is a kernel of its own. So every launched kernel (a `@triton.jit`
function no other kernel of the package calls) states the runtime arguments that follow the request in
`do_not_specialize`: token and key counts, positions, split counts, the stride of a buffer made per call (`[]` where
none does), and a pointer to a slice at an offset the request sets (a slice of a request's token ends) in
`do_not_specialize_on_alignment`. What the model fixes (a head dim, a weight's stride, a pool's table width) stays
specialized, so the loads its divisibility allows stay vectorized. The build refuses a package whose launched kernel
does not say, or names an argument it does not have (`crit_kernels.specialization`), and Core's compile watch names the
argument whose specialization changed when a request compiles a kernel anyway (`crit_plugins.compiles`).

```python
@triton.jit(do_not_specialize=["T", "N"])   # tokens and keys follow the request; the strides are the model's
def score_kernel(q_ptr, k_ptr, out_ptr, T, N, stride_qt, stride_kn, BLOCK: tl.constexpr):
    ...
```

A Triton kernel with CUDA sources (kernel.json `cuda`): the package gets `_crit_cuda.py` too, and
`_crit_cuda.library(device, **variant)` returns the variant's library (ctypes, compiled into the build folder on first
use; call it on the caller's stream so CUDA graphs capture its launches). Its sources include `crit_tuning.h` and
dispatch on `CRIT_CONFIGS_S` and `crit_lookup_S` like a CUDA kernel's, for the structures in `cuda.structures`;
`select()` reaches every library of the build, loaded or not yet. Its bench gives `variants(shape)` (the variants a
call on that shape uses) so the sweep compiles them first. One library serves every GPU of its kind in the process:
call it inside `with torch.cuda.device(x.device)` (it launches on the thread's current device), and keep what it
remembers about a device (a kernel's shared-memory opt-in, the CTAs the device holds, its multiprocessors) in the
kernel core's `PerDevice` (`crit_kcore/device.cuh`), never in a static of the process. Ask which instructions the
device's code has with `instructions()` (`crit_kcore/instructions.cuh`), never with a launch: the first question may
come inside a graph's capture, where a launch is only recorded.

## bench.py

One class per tunable structure, the interface in `crit_kernels/sweep.py`'s docstring: `shapes(model)` (from
`crit_kernels.model.Model`: `matrices()` lists every linear weight with its format; `config`/`get()` the text config),
`inputs(shape, rows, device)` (row 0's input independent of `rows`; cache matrices across calls, the sweep calls it for
every configuration), `run(module, state)`, `reference(state)` (from the operation's reference, cached), `check(got,
want, state)`, `first_row(out)`, optional `bytes(shape, rows)`, `valid(knobs)` and `valid_for(knobs, shape)` (a
configuration that cannot run a shape, such as a split that does not divide K). A limit `valid()` checks is the
device's, never one GPU's figure: shared memory a block from `crit_kernels.gates.shared_memory_optin()` (it asks without
initializing CUDA, so the sweep can fork its builders). The sweep sets `bench.default` to the untuned build before
timing, for benches that compare bits with it (so a bench defines no method of that name).

For the gates (`crit kernels gates`), a bench may also give `scratch` (names in the state of buffers a call may
overwrite: workspaces), `restore` (names of buffers a call updates in place, as a residual it adds into: the gates put
them back before every call), `nan_rule = "contained"` (outputs that keep a stated rule for NaN inputs instead of
carrying them, as routing that ranks a NaN below every number) or `nan_rule = "causal"` (rows that are one sequence's
tokens, each seeing the ones before it, as a recurrent scan: the NaN goes into the last row and every earlier row keeps
its bytes; a chunked form that multiplies a chunk's triangular matrices densely adds `nan_block = B`, and then only the
chunks before the NaN's must keep theirs), and `integer_inputs(shape, rows, device)` with `integer_reference(state)`
(integer operands whose FP32 sums are exact in any order, None for a shape that has none). A structure whose bits may
differ between calls declares `"repeatable": false` in kernel.json: it is below every exactness level (the lowest,
`repeatable`, is what the repeat gate checks), and none of crit's kernels is.

## Gates

`crit kernels gates ID --model CHECKPOINT` (or `--shapes FILE`) runs six gates beyond the reference check on the
kernel's default build (or `--tuning FILE`), each proven by a planted control that must fail it
(`crit kernels gates --controls`, `crit_kernels/gates.py`):

| Gate | A structure passes when | Its control |
| --- | --- | --- |
| nonfinite | a NaN in row 0's inputs reaches row 0's output and leaves the other rows' bytes as they were | a row maximum that skips NaN |
| repeat | five calls give the same bytes and leave the inputs as they were | sums by atomic adds; a call that writes into its input |
| edges | the rows it serves pass the reference at 1, 2, 3 and at every power of two less one, itself and plus one | a tile loop that drops a partial last tile |
| sums | integer operands whose partial sums pass FP16's range give the exact sum rounded to the output | a dot product summed in FP16 |
| limits | every function built for every architecture in `capabilities` fits that architecture's registers a thread and static shared memory a block (`cuobjdump --dump-resource-usage`, no GPU; spills reported) | a record past each limit |
| pdl | every function of that build that waits on the kernel before it (`griddep_wait`, ACQBULK in SASS) writes no global memory before its wait, loads none before it unless `loads_before_wait` names it, and lets the launch after it in (`griddep_launch_dependents`, PREEXIT) (`cuobjdump -sass`, no GPU; a named function that loads nothing before its wait reported) | a store before the wait; an undeclared load before it; a function that never lets the next launch in; a declared name no function has |

A kernel's change runs its gates before it lands, beside its tests and an arch build. Code that orders memory across
threads also gets these looked at, since no gate catches them reliably: a wait on a flag another block or cluster
writes acquires at that scope; stores into another block's distributed shared memory wait for the cluster to sync
first; a TMA store follows a fence after the shared-memory writes it reads; tensor memory is released only after
every read from it (`tcgen05.ld`) has completed.

## Commands

```sh
crit kernels list
crit kernels build ID [--tuning FILE] [--arch 80 ...]
crit kernels rank --trace TRACE                                # which kernels an engine's time went to: sweep those first
crit kernels sweep ID --model CHECKPOINT --out TUNING_DIR      # or --shapes FILE {structure: [shape, ...]}
crit kernels gates ID --model CHECKPOINT [--tuning FILE]       # the gates beyond the reference check; --controls
```

A plugin loads a kernel by id (`crit_plugins.kernels.load_kernel`), built with the engine's tuning
(`CRIT_KERNEL_TUNING=TUNING_DIR`) or the default knobs, and falls back to its torch path when it cannot be built.
Builds are cached in `CRIT_KERNEL_CACHE` (default `kernels` under `CRIT_CACHE_HOME`, itself `~/.cache/crit` by default).
