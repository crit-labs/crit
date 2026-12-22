# crit Kernels

Kernels is built like crit itself: a **kernel core** of building blocks and **kernel techniques** made of them, the
way [Core](../inference/core/README.md) holds what every engine needs and [Inference](../inference/README.md) the techniques.

| Layer | What it holds | Where |
| --- | --- | --- |
| Kernel core | Building blocks with no algorithm in them: format decoders (NVFP4, MXFP4/8, FP8, integer groups), tensor-core multiply wrappers per GPU generation, loaders and multi-stage pipelines, reductions (online softmax, crit's fixed-order rule), epilogues | [core/](core/README.md) |
| Kernel techniques | Templates composed from the core: decode GEMVs, row tiles, prompt GEMMs, grouped experts, paged and tiled attention, chunked scans, fused norms. Each has structures (ways of computing its operation) and knobs | `kernels/techniques/<family>/<id>/` |
| On demand | A technique is built for the engine's device and tuned for its model by `crit kernels sweep`, which also times the best library at the same arithmetic beside it | `crit kernels build`, `sweep` |

<a id="salvage"></a>

**How the kernels get better.** Every engineered kernel crit looks at (a library's, a published engine's, one a run
wrote) is mined for mechanisms: a tiling, a pipeline, an MMA layout, a scan algorithm, a decoder trick. A mechanism
every technique can use becomes a core block, so every template that uses the block gains at once; a new way of
computing an operation becomes a structure of its technique, with knobs, so every engine's sweep can pick it. The
sweep's yardstick shows whether a gain is real: the template must match or beat the library it learned from, on the
engine's device and shapes. A new GPU generation or backend is a core addition, not a rewrite of every kernel.

Each technique's speed-only constants (warps, rows a warp owns, tiles, K splits,
pipeline stages, loads in flight) are knobs. They are source in this folder, one `kernels/techniques/<family>/<id>/` each,
built and tuned for the engine's device and model; nothing is downloaded and no binary is shipped. A
kernel is only ever fast for one GPU and one model's shapes, so crit ships the structure and lets the sweep find the
constants: the know-how that is the same on every GPU lives in the template, what differs per GPU and model is
measured there. What earlier sweeps measured may travel with a kernel as a [shipped tuning](#shipped-tunings): a
table per compute capability, used only on GPUs of that capability, so an engine there need not sweep the shapes it
covers again. Each template is checked against its operation's reference and measured against the best vendor
or open library at the same arithmetic (its README names the library; in a run, `crit eval status --kernels`). An
external engine takes a template into its own code: `crit kernels build ID --tuning FILE` builds it and prints the
package, which it loads with `crit_kernels.build.load`, and `crit kernels sweep` tunes it without any plugin. The
rest of an engine's arithmetic comes from the [libraries](#libraries) below or from the engine. [Core](../inference/core/README.md) supplies the runtime, [Inference](../inference/README.md) the techniques and
[Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md) the common checks for the integrated engine.

<a id="levels"></a>

## Which kernel to use

| Level | Where from | When |
| --- | --- | --- |
| 1 | [crit's kernels](#crits-kernels) | Always, where one covers the operation, swept for the model; a library is only its yardstick |
| 2 | [The libraries](#libraries) | Only where crit has no kernel for the operation |
| 3 | [The workbench](#write-or-adapt-a-kernel-the-workbench) | Where neither fits: the engine writes its own kernel, checked against FP64 and timed against a yardstick |

A level 2 or 3 kernel that holds beyond one model and GPU is a welcome contribution as a crit kernel, so it moves to
level 1 for every engine.

<a id="crits-kernels"></a>

## crit's kernels

| Family | Kernels |
| --- | --- |
| `projections` | [decode-gemv](techniques/projections/decode-gemv/README.md) (CUDA GEMVs and gemv-triton, one Triton GEMV for every weight format), [mma-rows](techniques/projections/mma-rows/README.md), [pinned-gemm](techniques/projections/pinned-gemm/README.md), [fixed-tile-gemm](techniques/projections/fixed-tile-gemm/README.md), [fp8-block-rows](techniques/projections/fp8-block-rows/README.md), [exl3-rows](techniques/projections/exl3-rows/README.md) (EXL3 checkpoints at their stored bits), [gguf-rows](techniques/projections/gguf-rows/README.md) (GGUF block formats at their stored bits) |
| `attention` | [paged-kv-attention](techniques/attention/paged-kv-attention/README.md), [latent-attention](techniques/attention/latent-attention/README.md) (latent (MLA) decode and verify windows over a paged cache of compressed rows), [sparse-indexer](techniques/attention/sparse-indexer/README.md) (a sparse attention's key selection: index heads' weighted ReLU scores, top k by radix select) |
| `recurrence` | [recurrent-scans](techniques/recurrence/recurrent-scans/README.md) |
| `experts` | [grouped-experts](techniques/experts/grouped-experts/README.md), [int-block-experts](techniques/experts/int-block-experts/README.md), [topk-routing](techniques/experts/topk-routing/README.md) |
| `norms` | [fused-norms](techniques/norms/fused-norms/README.md), [row-ops](techniques/norms/row-ops/README.md) (the row operations between a model technique's products: head clips, small products, sink-gated outputs, summary mixes, gated joins, span attention, grouped dynamic convolutions) |
| `starters` | [workbench-starter](starters/workbench-starter/README.md) (the workbench's starter matmul) |

```sh
crit kernels list                                        # every kernel: operations, structures, their exactness
crit kernels build ID                                    # build for this GPU with the default knobs (cached)
crit kernels sweep ID --model CHECKPOINT --out TUNING    # tune the knobs for a model on this GPU
crit kernels ship ID --tuning TUNING/ID.json             # merge a finished sweep into the kernel's shipped tuning
crit kernels gates ID --model CHECKPOINT                 # NaN, repeats, tile edges, FP32 sums, every arch's limits, PDL waits
crit kernels report --model A --model B --markdown R.md  # every kernel: gates and speed against its library
"kernel_tuning": "tuning" in configuration.json            # the package's plugins build with its tuning folder
CRIT_KERNEL_TUNING=TUNING crit serve ...                 # or, for a try, a folder no package carries
```

`crit kernels sweep` builds every knob configuration of each structure a kernel declares (many configurations a
build, picked at run time, the builds in a pool of CPU workers), and as each build finishes checks each against the operation's reference and, for a structure that is
[row-exact or higher](#exactness), against crit's row-invariance contract
(a row's bits never depend on the rows beside it), times it on the checkpoint's own shapes (and the stacked matrices engines load, such as q, k and v together) with a cold L2 (`--matrices` with a candidate's serve --check report: exactly the shapes its engine loaded,
from quantized-projections' `matrices` fact), and writes
`TUNING/<ID>.json` (the table per shape and row count) and a report against the default knobs. A knob that changes
the summation order keeps one value a shape for every row count. A sweep stopped part way (SIGTERM or Ctrl+C)
writes its table from what it measured, every structure's defaults first, and its report names what it did not measure
and how many builds were done; the builds still running are ended. The GPU lock is held while a finished build is timed
and given back while the sweep waits on the next build. A structure whose bench names knobs read at run time only
(`runtime`: a split's positions, not a template argument) is timed in two stages: every compiled configuration with
those knobs at their defaults, then every runtime value over the three compiled configurations of the lowest sum,
over the shapes, lengths and row counts, of their time relative to the fastest there (`crit_kernels.sweep.RUNTIME_TOP`,
and the defaults'), each stage in builds of its own, so the first
compiles each compiled configuration once and the second only the picked ones'; paged-kv-attention's cuda-window,
8,448 configurations as a full product in hundreds of builds, took hours that way. A Triton structure's configurations compile in the build pool before they are timed: their
bench calls run there with Triton's launches turned into compiles, so the timing process finds them compiled where a
cold sweep's timing used to wait on each first launch's compile with the GPU idle. The timing runs in a process of its own: a configuration
that leaves the device unusable (an illegal memory access is sticky: every later CUDA call of its process fails) is
dropped with the fault, its process is replaced and the sweep measures the rest, where it used to fail every later
configuration and end the sweep. A library plugin loads a kernel by id
(`crit_plugins.kernels.load_kernel`), built with the engine's tuning or with the default knobs, which reproduce the
kernel as it was hand-tuned, and falls back to its torch path when the kernel cannot be built here (no CUDA toolkit,
an architecture it does not cover). Builds need torch with CUDA, the CUDA toolkit (nvcc) and ninja; they are cached
in `CRIT_KERNEL_CACHE` (default `kernels` under `CRIT_CACHE_HOME`, itself `~/.cache/crit` by default).

<a id="shipped-tunings"></a>

**Shipped tunings.** A kernel folder may carry `tunings/<capability>.json` (`tunings/12.0.json`: swept on GPUs of
compute capability 12.0), the tables earlier sweeps wrote, keyed by each structure's shape key (`weights`, `N`, `K`),
never by a model, each entry naming the sweep it came from: the kernel source digest, the GPU, its capability and the
day ([crit_kernels/shipped.py](crit_kernels/shipped.py)). On a GPU of that capability every build takes, per
structure and shape, the engine's own tuning first (given, or its tuning folder), then the table, then the default
knobs: an engine whose tuning lacks a shape gets the table's entry for it, and a plugin's record says `tuned` with the
table under `shipped`. On any other GPU, or without a table, nothing changes. `crit kernels sweep` leaves out the
shapes the table covers (it says how many, and writes their entries and report rows into its tuning and report, so
the engine's tuning file stays complete; `--no-shipped` sweeps them too), and builds nothing where it covers every
shape. Tables come from sweeps only: `crit kernels ship ID --tuning TUNING/ID.json` merges a finished sweep (and the
report beside it) into the table for its capability, an entry swept on the current kernel source winning over one
from an earlier source, else the later sweep. A table outlives edits to its kernel as an engine's tuning does: a
retired structure's entries move (`retire`), a knob added since takes its default, and a knob or value removed since
fails the kernel tests' check of every table against its kernel.json (a build ignores such a table with a warning,
and `crit kernels ship` drops those entries).

**Contributing.** A kernel template is welcome where an operation lacks one, and so is a new structure in an
existing kernel (a faster tile shape, another split, a fused path) or a knob value the sweep should try, when it meets
the [contribution criteria](../docs/CONTRIBUTION_CRITERIA.md): every engine's next sweep can then pick it, on every
device it suits. A contribution never adds a constant chosen on one GPU; an engine's own kernel stays in the engine
until it does.
A mechanism mined from an engineered kernel is welcome as a core block or a structure ([how the kernels get
better](#salvage)), with the notice its license asks for where code is adapted.
[TEMPLATES.md](TEMPLATES.md) is the contract: the folder, kernel.json, knobs in CUDA and Triton code, the core, the
sweep's bench.

<a id="exactness"></a>

## Exactness and speed

The fastest way to compute a row is often not the most exact one: a GEMM that splits K by the row count fills a
narrow matrix's tiles, the tensor cores sum a tile in their own order, a prompt reader reduces a whole chunk at once.
So every structure states what the bits of a row may depend on, its `exactness` in kernel.json, and an engine
chooses between a kernel's structures by the level it asks for:

| Level | A row's bits | Examples |
| --- | --- | --- |
| `declared` | the kernel's declared order: the same on the CPU tier, in the decode rows and in a prompt GEMM of that order | int-block-experts' and fp8-block-rows' `rows`, `gemm` and `gemm-staged`, gguf-rows |
| `exact` | another structure's, named by `bits_of`: a prompt row has the bits of the same token decoded | mma-rows' `prompt-tile` (of `decode-tile`), paged-kv-attention's and latent-attention's `fused` (of `window`), grouped-experts' `prompt` (of `decode`) |
| `row-exact` | fixed by the shape and the tuning: never the rows beside it, the row count or a prompt chunk's length | decode-gemv's GEMVs, fixed-tile-gemm's `mm`, pinned-gemm, paged-kv-attention's `prefill`, fused-norms |
| `repeatable` | the same for the same call; they may follow the row count, the chunk's length or the tile | fixed-tile-gemm's `mm-split`, the `gemm-native` structures, paged-kv-attention's `flash-prefill`, recurrent-scans' chunked prefills |

A level keeps what the levels below it keep, and no structure is below `repeatable`. Of the 101 structures 17 are
declared, 18 exact, 53 row-exact and 13 repeatable; `crit kernels list` shows each one's level (`exactness`, and
`bits_of` for the exact ones). An engine asks for a level per phase, `decode` (its decode and verify rows) and
`prompt` (its prompt rows), and where it asks for none the run's exactness setting gives it: `relaxed` (the default)
asks `repeatable` for both, `strict` `row-exact` decode rows and `exact` prompt rows (Core's `crit_plugins.exactness`:
the levels, the settings, `setting()`, `label()` and `short_of()`; `crit_kernels.exactness` reads a kernel.json against
them, `choices()` giving the structures of a kernel a phase may then run). The quality mode gives no level: it sets the
precision and the drift budget, and a strict run refuses a candidate that asks less than strict. For the decode rows `exact` and `row-exact` are one level, the bits a
prompt row is compared with. An engine package states its levels in its configuration (`"exactness"`), Core tells
them to the plugins before any is made, the engine's facts say what was asked and what each plugin keeps, and an
engine that keeps less than it asks is refused ([plugins and exactness](../docs/PLUGINS.md#exactness)); a phase the
configuration states none for takes its exactness setting's level, which `crit run` writes into every candidate and
Core's loader asks wherever a package loads. A plugin that
can run a phase's rows through more than one structure chooses by the level where its option is left `auto`
(quantized-projections' and host-expert-arithmetic's `prompt_gemm`, the attention plugins' `prompt_reader`,
gguf-projections' `prompt`, projections-dense's `prompt`, the expert plugins' `prompt_arithmetic`, the recurrences'
`prompt_rows`), and every plugin in a slot that computes the rows' numbers states the level its loaded rows keep for
each phase: one that states none labels its engine `relaxed`, and a strict engine refuses it
([the table](../docs/PLUGINS.md#exactness)).

A structure's level is about the order of its sums: W4A4 or W8A8 activations, 8-bit KV pages and FP16 operands are its
arithmetic, which its `what` and its operation state. An engine's row is `exact` only when it also multiplies the
operands of the decode row of its token: a plugin whose prompt rows quantize what decode keeps in 16 bits (FP8 prompt
projections), or reassociate it (a chunked recurrence), states them `repeatable` whatever structure runs them
([precision](../docs/PLUGINS.md#precision)).

**Choosing by what was measured** (`crit_kernels/select.py`). A plugin that picks among structures by speed asks the
selector instead of keeping measurements in code: `fitting(operation, asked, rows)` gives the structures kernel.json
says compute the operation, keep the level and take the row count; `times(report, structure, key)` the times a sweep
measured at a shape (the `<id>.report.json` `crit kernels sweep` writes beside its tuning: each row's `tuned_us`, and
its yardstick's `library_us`); `fastest(options, rows, default)` the fastest of them at a row count or over every
count they share, ties to the earlier, and `default`, the plugin's own rule, where the reports do not cover the
shape. quantized-projections' `prompt_gemm auto` (crit's native GEMM or the provider's) and its `gemv crossover`
take it. The selector never measures: without a report on this device a plugin keeps its rule.

**Floors** (`crit_kernels/floors.py`). `crit kernels report` states each speed row's share of the device's limit
(`of_floor`: the floor's time over the call's): the floor is the call's bytes (the bench's `bytes()`) at the memory
bandwidth or its multiply-adds (the bench's `flops()`, with its arithmetic) at that format's tensor rate, whichever is
longer, the ceilings from a `crit eval probe` result (`--probe`) or measured at the report's start (a 1 GiB copy,
cuBLAS GEMMs). A yardstick says how a structure compares with a library at its arithmetic; the floor says how far it
is from what the GPU can do at all.

<a id="one-gpu"></a>

## Guarding against one GPU

crit's kernels are written, tuned and measured mostly on one GPU, an RTX 5090 (sm_120), the reference device of
crit's own tests and bounties. A kernel being faster there says nothing about another GPU: a tile, warp count or stage
count that wins on one GPU loses on another, an instruction one generation has is missing on the next, and a library
that is weak on one GPU is the best kernel on another. So the library keeps what is the same on every GPU and lets each
GPU decide the rest:

| What was found on one GPU | Where it goes | Never |
| --- | --- | --- |
| A faster warp count, tile, split or stage count | A knob value; the sweep picks it per GPU and shape, and a sweep's picks may ship as the table for its compute capability (`crit kernels ship`) | A constant, or a default other GPUs inherit as their tuning |
| A device limit (shared memory a block, registers, SMs) | Read from the device (`crit_kernels.gates.shared_memory_optin()`, the device's properties) | One GPU's figure written into a kernel or a bench's `valid()` |
| An instruction one GPU generation has (block-scaled FP4/FP8 MMA, TMA, hardware E2M1 conversion) | Behind a feature check (`crit_kcore/arch.cuh`'s `CRIT_KCORE_HAS_*`, or a probe), with the path for the other GPUs beside it | The only path; a dispatch on one GPU's name |
| A new way of computing an operation that wins | A new structure beside the ones it beat; the sweep chooses between them on every GPU | Rewriting or removing the structure it beat |
| A speedup | A number naming its device, model and workload | "Faster than library X" without the device |

What enforces it:

- **Tunings belong to the GPU they were swept on.** The sweep writes the GPU's name and compute capability into each
  tuning. A tuning found implicitly (an engine package's `kernel_tuning`, `CRIT_KERNEL_TUNING`) that was swept on
  another compute capability is not applied: the kernel builds with its default knobs, its record in the engine's
  facts says `built` with the reason, and stderr says so once. Given explicitly (`crit kernels build --tuning`,
  `gates --tuning`), it is used with a warning.
- **A shipped tuning is a measurement on one compute capability.** A kernel's `tunings/<capability>.json`
  ([shipped tunings](#shipped-tunings)) applies only on GPUs of the capability its file names, after the engine's own
  tuning; every other GPU builds with the default knobs and sweeps as before. It is written by `crit kernels ship`
  from sweeps, never by hand, and never becomes a knob's default in kernel.json or a constant in a kernel.
- **The fallback path is tested on the reference GPU.** A structure with an architecture-specific path proves the
  path the other GPUs run on the reference GPU too, against the same reference: a build for the plain target
  (decode-gemv's plain sm_120 variant without the hardware E2M1 conversion), a software decode beside the hardware one,
  or the generic path called directly.
- **Every architecture a kernel claims builds in CI.** The [kernels workflow](../.github/workflows/kernels.yml)
  compiles every CUDA kernel for every compute capability in its `kernel.json` and runs the `limits` and `pdl` gates,
  with the CUDA toolkit and no GPU. Compiling is not running: a capability whose kernels have not run on a GPU of it is
  compile-checked, and docs say so.
- **Structures leave only on evidence from more than one GPU.** A structure is removed only when it loses on every
  GPU and shape it was measured on, more than one GPU among them, and another structure covers every GPU it ran on.

Where the library stands today: every measurement in these folders is from one RTX 5090. sm_80 to sm_121 are
compile-checked; Kernel Core's wgmma (sm_90) and tcgen05 (sm_100) wrappers are compile-checked and no technique uses
them yet, so Hopper and datacenter Blackwell run the same `mma.sync` paths as Ampere. A gate or test run on another GPU
is a welcome contribution: its report names the device.

<a id="libraries"></a>

## Libraries

Libraries have two roles. Where crit has a kernel, a library is only its yardstick (`yardstick` in kernel.json),
never the default path: the library plugins run crit's kernels and keep a library only as an explicit yardstick
option (quantized-projections' `prompt_gemm: pinned_cublaslt` or `provider`, the attention plugins' `flashinfer:
auto`, sequential-recurrence's `fla`). Where crit has no kernel for an operation, an engine takes it from a library
(level 2); the [README](../README.md#kernels-libraries) lists more providers per backend. The yardsticks crit's
kernels are timed against:

| Library | Covers |
| --- | --- |
| [cuBLAS / cuBLASLt](https://docs.nvidia.com/cuda/cublas/) through torch (`matmul`, `_scaled_mm`) | Dense GEMMs in BF16/FP16, FP8 with tensor or row scales, block-scaled NVFP4 and MXFP8 |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Paged and ragged attention, FP8 KV, norms, fused MoE, sampling |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Chunked prefill and recurrent decode for gated delta and other linear attention |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention), [CUTLASS](https://github.com/NVIDIA/cutlass) | Prompt attention; GEMM templates for layouts and fusions cuBLASLt does not take |
| torch | Everything else, and the fallback where a kernel cannot build |

Start from the technique: its `operations.json` ([Inference](../inference/README.md#read-and-adapt-an-entry)) says
what each device operation computes, the CPU reference to check a kernel against and how (tolerance, invariance).
The same contract is executable in `crit_kernels/contracts.py`: each operation's FP64 reference and its tolerance
(`contracts.reference(op)`, `contracts.check(op, got, want)`), the one definition the kernels' benches, the sweep's
gates and their tests call; CI checks that every operation has one and that every structure of every kernel maps to
operations a technique defines (`contracts.problems()`). Take crit's kernel for the operation where one exists and sweep it for the model; else a library's; else write the
kernel in the workbench, with the library as its yardstick. Three checks catch most mismatches:

- **The actual device.** A datacenter build can lack the instructions for the target (for example consumer
  Blackwell, sm_120). A declared architecture list is a lead; run it on the device.
- **Exactness across column counts.** When speculative output must equal plain greedy, a kernel used for one-token
  decode and multi-column verify must reduce in the same order for every column count. Split counts or tiling that
  depend on column count or context length change greedy output; prefill-only kernels are judged by the quality
  budget. The same holds for the whole decode step even when the speculative match is only reported: Eval's honesty check
  compares a served reply's log-probabilities with the score call's replay of the same tokens, and a replay drafts and
  verifies at other widths than the reply did. Library GEMMs choose their kernel by shape, so a step whose width
  varies (plain steps, shorter verify passes near the end of a reply) gives the same token other arithmetic. Running
  every decode step at one width, the unused columns as padding, removes the dependence for every kernel in the step
  at once. crit's templates keep a row's bits independent of the row count by contract (order knobs).

The [kernel profile](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#kernel-profile) shows which
operations cost most.

## Write or adapt a kernel: the workbench

When the engine writes a kernel, or adapts one a provider has, give it a workbench folder:

```sh
crit kernels new down_gemv --op gemv --format fp8 --model MODEL_DIR --root work/kernels
crit eval workbench check work/kernels/down_gemv --python ENGINE_PYTHON
crit eval workbench bench work/kernels/down_gemv --device device.json
crit eval workbench profile work/kernels/down_gemv [--ncu NCU]
```

`new` writes `kernel.json` (the shapes, here every FP8 matrix of the checkpoint, the column counts, the tolerance,
whether the kernel must be column invariant, the yardstick), `kernel.py` (inputs, an FP64 reference, the candidate and
the yardstick: cuBLAS or cuBLASLt for gemv and gemm in bf16 or fp8), crit-eval's `harness.py` and `src/`. `--format
nvfp4` takes NVFP4 weights as compressed-tensors stores them (E2M1 pairs, E4M3 scales per 16 inputs, an FP32 global
divisor) against bf16 activations, the arithmetic of a decode GEMV on stored weights and of prompts that keep 16-bit
activations; its yardstick is cuBLAS on the weights widened to BF16 once. `src/` is a torch extension project:
`--from DIR` copies an existing one (one of crit's kernels in `kernels/techniques/<family>/<id>`, a provider's kernel source, a
library sample) with its license file, which it needs beside it, else `kernel-builder init` (on `PATH`, or the
executable `CRIT_KERNEL_BUILDER` names) starts it from kernel-builder's own template; a `torch-ext` binding gets the
`registration.h` its macros need. For gemv and gemm, `kernel.py` builds `src/` with torch's extension builder and calls
its op `run_<format>`: register it in `src/torch-ext/torch_binding.cpp` (bf16 `run_bf16(Tensor x, Tensor w) -> Tensor`;
fp8 `run_fp8(Tensor x, Tensor x_scale, Tensor w, Tensor w_scale) -> Tensor`; nvfp4 `run_nvfp4(Tensor x, Tensor w, Tensor
w_scale, Tensor w_global) -> Tensor`, FP32 out). Any other
operation (`--op attention`, `--op scan`, ...) gets the same harness with `kernel.py`'s functions to fill in. `--starter`
starts from crit's starter matmul, [workbench-starter](starters/workbench-starter/README.md) (bf16 and fp8: simple,
correct, a fixed per-column order, any NVIDIA GPU); in a run it is allowed from the fourth candidate on
(`--run RUN_FOLDER`), so the first three candidates find or write their kernels themselves. A workbench kernel that
proves out belongs in crit's templates: as a structure of the kernel for its operation, its speed constants as knobs
([TEMPLATES.md](TEMPLATES.md)).

crit-eval measures the folder ([workbench](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#kernel-workbench)):
`check` compares the kernel with the reference on every shape and column count and requires the same bits on a
repeat and, when declared, for each column alone (`--repeatable no` declares a kernel that may round differently on a
repeat, such as atomics or a split the workload chooses: its repeats are then judged within the tolerance, which
suits an engine in the exactness setting `relaxed`, where Eval passes output differences that part at near-ties); `bench` times it and the yardstick on inputs cycled past the L2,
against the floor; its `bench.json` is the evidence an `own` lever's `yardstick` cites.

## Integrate and verify

Keep shape-, format- or device-specific fast paths behind explicit applicability checks, and
fall back to another implementation when one does not apply; if none does, report the precise
gap. Loading success does not prove operation support, and parameterized dimensions do not make
device instructions portable. Kernels may be fused with Inference code, inside a slot's plugin
or across slots as one [fused plugin](../docs/PLUGINS.md#when-two-plugins-only-pay-together),
preserving the shared meaning, representations, ownership, stream ordering and state. A fusion
can change rounding and needs its own numerical and whole-model checks.

Pin library dependencies to exact versions in the candidate's package; a floating branch or mutable cache is not a
sealed dependency. Build before timing, and never let the loader fetch another build during a
benchmark or request. Third-party research and binaries stay outside published product folders.

Check each operator against a reference across its claimed shapes, formats, tails, strides and
aliases, plus completion ordering and buffer lifetimes. Then validate the complete engine with
[Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md), measuring prefill, decode and speculative verify separately. In
the handoff, say which operations come from crit's templates (and their tuning), libraries, adapted sources or new
kernels; an upstream benchmark is a lead, not a result. See
[Building engines](../docs/BUILDING_ENGINES.md) for the surrounding process.
