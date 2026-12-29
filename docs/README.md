# crit's documentation

crit is a toolkit an agent uses to build an inference engine for your GPU and the models you run on it, to measure every
change, and to serve the result. The guides for working with it are in this folder. What a technique, a kernel or a
model does is documented beside its code.

## How the parts fit together

1. An engine is [Core](../inference/core/README.md), the part every engine shares, plus one [plugin](PLUGINS.md) per
   slot: the model, attention, the KV cache, the sampler and so on.
2. Plugins come from three libraries: [Inference](../inference/README.md) techniques, the
   [Kernels](../kernels/README.md) they compute with, and [Models](../models/README.md) for the architecture.
3. A run builds candidate engines and measures each with
   [crit Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md), beside what the GPU could reach.
4. The best candidate becomes a [route](ROUTES.md) of an engine, one route per model, and
   [`crit serve`](SERVING.md) serves every route behind one address.

The [charter](CHARTER.md) says what crit is for and which rules it keeps.

## Find a guide

| To… | Read |
| --- | --- |
| Improve an engine you already have | [Improving an engine](IMPROVING_ENGINES.md) |
| Find a technique or a kernel by what you see | [The technique library](TECHNIQUES.md) |
| Set up a machine | [Setup](BUILDING_ENGINES.md#setup) |
| Have an agent build an engine | [Agent instructions](../AGENTS.md), then [Building engines](BUILDING_ENGINES.md) and [Run records](RUN_RECORDS.md) |
| Serve an engine to a client | [Serving](SERVING.md), and the [API](../api/README.md) behind it |
| Serve several models from one engine, or combine engines | [Routes](ROUTES.md), [serving one](SERVING.md#an-engine-of-routes) |
| Choose, write or test an engine plugin | [Plugins](PLUGINS.md), [Inference](../inference/README.md), [the plugin engine walkthrough](../inference/starters/plugin-engine/README.md) |
| Take or build a model plugin | [Models](../models/README.md), [a new model plugin](../models/core/model-template/README.md#a-new-model-plugin) |
| Find or write a kernel | [Kernels](../kernels/README.md), [kernel templates](../kernels/TEMPLATES.md) |
| See engines crit built, and how the builds went | [The README](../README.md#case-studies), [more case studies](CASE_STUDIES.md) |
| Check a served engine in minutes | [Smoke tests](../smoke/README.md) |
| Compare speed and quality | [crit Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md) |
| Find a `crit` command | [CLI](../cli/README.md), and [MCP](../mcp/README.md) for an agent's tools |
| Integrate the native runtime | [Core](../inference/core/README.md), [its contracts](../inference/core/contracts/README.md) |
| Change crit | [First-class systems](SYSTEMS.md), [What belongs in crit](CONTRIBUTION_CRITERIA.md), [Contributing](CONTRIBUTING.md), [Licensing](LICENSES.md) |
| See what changed | [Changelog](../CHANGELOG.md) |
