# Core for Python

`crit_core` is the Python side of Core: it reads model files by name, parses
their JSON strictly, types `config.json`, checks safetensors headers and indexes,
and turns chat messages into prompt ids and generated ids back into reply text
with Core's stop rules. It ships as the `crit-core` distribution (`pip install crit-core`;
`pip install crit` brings it along), and `crit_core.__version__` is crit's version. From a checkout, put
`inference/core/python` on `sys.path`.

`crit_plugins`, in the same distribution, is the contract every engine loads with, since every engine is Core plus
plugins ([below](#the-plugin-contract), [crit plugins](../../../docs/PLUGINS.md)). Core's loader, `crit_core.engine`,
assembles a package with it and runs the result.

## Modules

| Module | Contents | Native counterpart |
| --- | --- | --- |
| [files.py](crit_core/files.py) | `ModelFiles` sources (`DirectoryFiles`, `MappingFiles`, `CallableFiles`), `model_files`, `FileRecord`, `ModelFilesError` | `ReadOnlyFile` ([io](../src/io/README.md)) |
| [jsonfile.py](crit_core/jsonfile.py) | `loads`, `read`, `JsonError`: strict JSON | [crit/json.h](../include/crit/json.h) |
| [model](crit_core/model/README.md) | `load_model_config`, `ModelConfig`, crit eval's config rules, `open_model` (safetensors, GGUF, PyTorch and ONNX), `inspect_safetensors`, `inspect_model`, `TensorReader` (tensor bytes), `matrix_parts` (stored weight matrices) | |
| [text](crit_core/text/README.md) | `Tokenizer`, chat templates, `GenerationConfig`, `IncrementalDetokenizer`, `PromptTokenCache`, `StopMatcher`, `TextStream`, `ReasoningSplitter`, `ToolReply`, `load_model_text` | |
| [engine.py](crit_core/engine.py) | Core's engine loader, the one way an engine runs: `load` (a plugin package assembled as a whole engine and run on Core's concurrent runtime), `check_package`, `check_interface` (the part of it that needs no checkpoint), `capabilities`, `serving_problems`, `LoadContext`, and Core's adapters over it, `resident` (chat-resident-v1, crit serve) and `eval_v1` (eval-v1, crit-eval's `--package`, through [eval_adapter.py](crit_core/eval_adapter.py)) ([crit plugins](../../../docs/PLUGINS.md#the-engine)) | |
| [native.py](crit_core/native.py) | `StepEngine`: a model plugin's step model on Core's concurrent runtime, the `crit_core_steps` library ([step engines](../src/runtime/README.md#step-engines)), with `NativeRounds` for decode rounds Core launches itself | [crit/native_engine.h](../include/crit/native_engine.h), [crit/step_engine.h](../include/crit/step_engine.h) |
| [serving.py](crit_core/serving.py) | `ResidentChat`: the chat layer of Core's resident adapter (templates, sampling fields, streaming, reasoning, tool calls), and the capabilities a package declares ([serving](../../../docs/SERVING.md)) | |
| [spec.py](crit_core/spec.py) | `engine_spec`: every setting an engine loads with and where it comes from, resolved before a weight is read (`crit plugins resolve --spec`) | |
| [start.py](crit_core/start.py) | An engine's start, timed step by step, and what it added to the caches | |
| [machine.py](crit_core/machine.py) | `engine_lock`: one engine-loading process at a time on a machine, Windows and its WSL distributions together (`CRIT_ENGINE_LOCK`, `CRIT_ENGINE_LEASE`) | |
| [kept.py](crit_core/kept.py) | Host-side stores (packed experts, for example) kept between the engines one process builds for a model | |
| [registry.py](crit_core/registry.py) | `register`: GGUF config rules and chat templates of model families, given by the packages that know them | |
| [draws.py](crit_core/draws.py) | Core's random draws (Philox4x32-10) on the host and in torch, bit for bit the runtime's | [crit/sampling.h](../include/crit/sampling.h) |
| [canvas.py](crit_core/canvas.py) | The noised canvases a text is scored in, for a model that writes a canvas of tokens together | |
| [batch.py](crit_core/batch.py) | `StepLayout`, `step_item`, `row_pages`, `PageReservations`, `UsePages`: a batched step's rows for a model plugin ([batched steps](crit_core/batch.md)) | |
| [constraints](crit_core/constraints) | `compile_language`, `CompilerCache`, `PreparationService`, `byte_vocabulary`, `matches`, `json_object_matches` ([guide](../src/constraints/README.md)) | [crit/constraints.h](../include/crit/constraints.h) |

Importing any of these modules needs the standard library only. The text layer
needs `tokenizers` and `jinja2` (CI pins `tokenizers==0.23.3` and
`jinja2==3.1.6`) and imports them when a name that needs them is first used;
`torch` and `numpy` are imported where a call needs them (running an engine, draws
on a device, decoding GGUF blocks).

## The plugin contract

`crit_plugins` holds no technique and no arithmetic: the plugins are crit's [Inference](../../README.md) techniques and
an engine's own. What it gives them:

| Part | Modules |
| --- | --- |
| What a plugin is | `manifest` (`plugin.json`), `slots` (crit's slots and what each is called with), `device` (their device forms), `contracts` (the slots and facts plugins agree on) |
| Assembly | `assemble` (a selection checked as a whole engine, its plugins created in order, their memory measured), `policy` and `exactness` (what one load asks of its plugins), `decisions` (choices taken from a measurement), `fingerprint` (one digest of everything that decides an engine's bits) |
| Device work | `kernels` (crit's own kernels, built on this machine), `native` (C++ and CUDA built when first needed), `memory` (the device's memory), `rounds` (captured decode rounds), `prompt_graphs` (captured prompt chunks), `captures` (captured passes of a plugin's own), `steps` (a prompt step's budget) |
| Host work | [`host`](crit_plugins/host/README.md) (the process's cores, worker pool and handoffs), `files`, `disk_cache`, `load_reads` (a load's files, read ahead of it), `prepared` (tensors made from the checkpoint, kept for later starts) |
| Prompt cache | `prompt_cache`, `prompt_tiers` (its copies in host memory and on disk) |
| Plugins built on plugins | `compose`, `fused` (a projection that does its neighbour's element-wise work), `quantized` (rows handed over already quantized) |
| Checks and measurements | `testing` (`crit plugins test`), `ablation`, `audit` (`crit plugins memory`), `observe` (which slots an engine really calls), `lifetime` (a closed engine gives its memory back) |

## Model files

Loaders take a model directory path or a `ModelFiles` source; anything else
raises `TypeError`. Each read passes a size cap (16 MiB for `config.json` and
`generation_config.json`). A source records a
`FileRecord` (path, bytes, sha256) for each file read, in the shape of crit
run-record model manifests, and refuses a file whose bytes change between reads.
Names are relative `/` paths; absolute names, `.`/`..`, backslashes, NUL, `:` and
Windows device names are refused on every platform.

## Parity with the native parts

The same input gives the same values, or is refused, in both languages: strict
JSON follows the native reader (non-finite numbers only for the config readers).
Model files (`config.json`, safetensors, GGUF), the tokenizer, chat templates, stop
strings, streamed reply text, OpenAI message conversion and
`GenerationConfig.from_files` exist only in Python.

## Tests

[test_core_files.py](../../../tests/test_core_files.py),
[test_core_model.py](../../../tests/test_core_model.py) and
[test_core_text.py](../../../tests/test_core_text.py) run offline with the host
suite in `tests/`. The text tests build tiny tokenizers in-process
([core_text_fixtures.py](../../../tests/core_text_fixtures.py)) and need `tokenizers`
and `jinja2`; the model tests compare the config rules with a frozen, independent copy of them
([eval_v2_rules.py](../../../tests/eval_v2_rules.py)). `crit_core.native`'s `StepEngine` is
tested by Core's CTest with a toy step model on `crit_core_steps`
([step_engine_check.py](../../../tests/core/step_engine_check.py)), and `crit_core.engine` with the toy engine's
plugin package through Core's loader and adapters ([test_core_engine.py](../../../tests/test_core_engine.py));
[test_core_batch.py](../../../tests/test_core_batch.py) checks `crit_core.batch`.
