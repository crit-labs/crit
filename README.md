<!-- mcp-name: io.github.crit-labs/crit (the MCP Registry reads this line: mcp/server.json) -->
<div align="center">

<h1 align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/logo.png" width="88" alt="crit logo" /><br />
  crit
</h1>



### Agentic toolkit for building and optimizing high-performance inference engines tailored to your GPU and desired LLM.

<p align="center">
  <a href="https://github.com/crit-labs/crit#documentation"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-docs.svg" alt="Docs" height="34" /></a>
  <a href="https://crit-hub.dev"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-website.svg" alt="Website" height="34" /></a>
  <a href="https://huggingface.co/crit-labs"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-huggingface.svg" alt="Hugging Face" height="34" /></a>
  <a href="https://github.com/crit-labs/crit/releases"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-releases.svg" alt="Releases" height="34" /></a>
  <a href="https://github.com/crit-labs/crit/blob/main/LICENSE"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-license.svg" alt="License" height="34" /></a>
</p>


</div>

---

<br>

## Summary

**Your coding agent builds the engine; `crit` gives it the runtime, the techniques, the kernels and the measurements.**
> [!IMPORTANT]
> Combines a runtime foundation, reusable techniques as plugins, its own kernels built and tuned for your GPU
> and physics-based evaluation. 
>
> In our latest case study, a coding agent added Qwen4-35B-A3B to an engine that already served Muse Glimmer 1.5 30B, on
> one RTX 5090, and had it certified by Eval after 4h 57m. It reaches 466.4 tok/s sampled decode, 12,426 tok/s prefill
> and a 133 ms first token with 200,000 tokens of context.

---

## Quick start

Give one of these prompts to your coding agent and specify your target LLM or target engine:
```bash
Use github.com/crit-labs/crit to build an optimized inference engine for <huggingface_url>.
```

```bash
Use github.com/crit-labs/crit to optimize my own inference engine in <engine_reference>.
```

```bash
Use github.com/crit-labs/crit to build <huggingface_url> onto my crit engine <engine>.
```

The last one adds a model to an engine you already have: [one engine, many models](#one-engine-many-models).

---

## What `crit` solves

**The boring stuff has already been built ⏱️** 
> Requests, memory management and cleanup
> eat up development time before optimization even starts. `crit` supplies a clean
> foundation so you can get to the work that makes your engine fast.

**Curated high-impact inference strategies 📊** 
> Don't rebuild inference strategies from scratch. We studied established
> inference engines and distilled their core speedup strategies into reusable code, so you can
> apply what works to your model and hardware quickly. Each strategy is a plugin with its own tests,
> and an ablation switches each one off to measure what it adds to your engine.

**Its own kernels, tuned for your GPU and model ⚡** 
> A kernel is only ever fastest for one GPU and one model. To solve this, `crit` ships its kernels
> as templates built from a shared core and tunes them on your machine.

**Physics-based evaluation suite 🔬** 
> A benchmark score alone doesn't tell
> you what's still left on the table. `crit` measures your hardware's limits and shows
> how close your engine gets, with quality and correctness checks along the way.

---

## One engine, many models

**An engine can serve more than one model.** Each model it serves is a **route**: its own plugins, kernel tuning and
settings, the exact files its run measured. `crit serve` reads the `model` a request names and answers with that
model's route, so engines built one by one run behind one address.

```mermaid
flowchart LR
    request["<b>Request</b><br/><small>model: qwen4-35b</small>"] --> serve["<b>crit serve</b><br/><small>--engine you/my-engine</small>"]
    subgraph engine ["you/my-engine"]
        direction TB
        glimmer["<b>Route</b> muse-glimmer-30b<br/><small>its plugins, tuning, settings</small>"]
        qwen["<b>Route</b> qwen4-35b<br/><small>its plugins, tuning, settings</small>"]
    end
    serve -. "not named" .-> glimmer
    serve == "named: loaded and served" ==> qwen
```

| You want to… | Do this |
| --- | --- |
| Build a new model onto an engine you have | Tell your agent: `Use github.com/crit-labs/crit to build <huggingface_url> onto my crit engine <engine>.` The run starts from that engine's plugins, tuning and decisions instead of from zero (`crit run create --onto`) and its result joins the engine |
| Combine engines you built separately | `crit engine add you/my-engine --workspace RUNS --run RUN`, once per finished run. The first one creates the engine |
| Bring in an engine from another folder or from crit-hub | `crit engine export OTHER MODEL OUT`, then `crit engine add you/my-engine --package OUT --model CHECKPOINT --context TOKENS` |
| Serve engines side by side without merging them | List them in a [catalog](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#several-models-on-one-server): `crit serve --models models.json` |

```bash
crit engine show you/my-engine            # its routes, and where each one came from
crit serve --engine you/my-engine         # every route, behind one address
```

- **Adding a model never changes the others.** Every route pins its files by hash, so the speed and quality you
  measured for one model still hold after you add the next.
- **One model is loaded at a time.** A request for another model waits while `crit serve` switches: 14 to 15 s between
  two 30B-class models on an RTX 5090. Routing saves you from running a server per model; it does not run two models at once.
- **No silent stand-ins.** With several routes, a request for a model the engine has no route for gets a 404 that lists
  the routes, never another model's answer.
- **A model can have several routes,** such as `MODEL:fast` and `MODEL:exact`, and a version per GPU.
- **Improvements travel.** When a newer route tunes a plugin an older one shares, `crit engine status --fit` says so, and
  the older route can take it once it is measured there.

In the [engine of routes case study](#case-studies), Qwen4-35B-A3B built onto a Muse Glimmer engine came out faster than the
Qwen4 engine built from zero. The details: [an engine of routes](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md#an-engine-of-routes) and
[serving one](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#an-engine-of-routes).

---

## Case Studies

> [!NOTE]
> The engines of these case studies are plugin packages built with `crit`'s plugin architecture, with `crit` versions
> from 0.18 to 0.33. All but the engine of routes are on [`crit-hub`](https://github.com/crit-labs/crit-hub) as
> [`crit-labs/mtp5-nvfp4-drafts`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/mtp5-nvfp4-drafts),
> [`crit-labs/mtp3-exact-prompt-rows`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/mtp3-exact-prompt-rows),
> [`crit-labs/block-drafter-fp4-experts`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/block-drafter-fp4-experts),
> [`crit-labs/expert-cache-keep7-mtp3`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/expert-cache-keep7-mtp3),
> [`crit-labs/cpu-split-keep12`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/cpu-split-keep12),
> [`crit-labs/mtp-rate-captured-2k-chunks`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/mtp-rate-captured-2k-chunks),
> [`crit-labs/mtp-rate-expert-offload`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/mtp-rate-expert-offload) and
> [`crit-labs/dflash2-relaxed-prompt-rows`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/dflash2-relaxed-prompt-rows).

We gave `Claude Opus 5.5` a target LLM along with the `crit` repository and let it cook autonomously.

| What it shows | Evidence |
| --- | --- |
| **Fast engines** | Qwen3.8-27B on one RTX 5090: 199.5 tok/s sampled decode and 7,552 tok/s prefill with 200,000 tokens of context, +20% decode and +26% prefill over its first Eval-measured candidate |
| **Quality is your call** | The same model built once per quality mode: `speed` prefills 3.2x faster and decodes 13% faster, `preserve` drifts a fifth as far from the checkpoint (mean KL divergence 0.018 against 0.087) |
| **Hours, not weeks** | 5h 28m of active development and five candidates from the run's first command to the selected engine, $34 at API list prices |
| **New architectures** | crit had no model plugin for Qwen3.8's hybrid gated-delta layout; each agent wrote its own and ran it on crit's library plugins. Inkling-2-Mini's looped mixture-of-experts decoder went further: its model plugin, model techniques and kernels were built into crit's library first, for any model that has them |
| **Every step is evidence** | Each candidate is sealed with its exact source and its Eval result, so the tables below are a record, not a recollection |
| **Honest about what is left** | Decode runs at 65% of the ceiling Eval measures for it, prefill at 43%; Eval reports each gap next to the score |
| **Larger than VRAM** | Qwen3.8-Flash-Next's 117 GB checkpoint on the 32 GB GPU: 127.3 tok/s sampled decode at 200,000 tokens, its 66 GB of routed experts in host memory behind a device cache, misses over PCIe 4.0 at 94% of the link's rate, from crit's library plugins |
| **A holdout** | Nemotron 3.5 Super VL 120B, an architecture crit had never seen (Mamba-2, relu² latent experts): the agent wrote its model plugin and kernel support into crit's library and reached 43.0 tok/s sampled decode at 200,000 tokens, certified |
| **Fits VRAM, built for speed** | Qwen4-35B-A3B NVFP4 with exactness relaxed: 442.1 tok/s sampled decode, 9,824 tok/s prefill and a 161 ms first token (51 ms on a chat prompt) at 200,000 tokens, certified after 8h 19m and five candidates; 2,048-token prompt chunks captured as CUDA graphs and draft widths chosen by rate carried it |
| **Against llama.cpp** | The same Qwen4-35B-A3B NVFP4 checkpoint on the same GPU, measured by the same crit Eval run: crit decodes 1.89x faster than llama.cpp at its best setting (MTP drafts of 2), reaches a chat prompt's first token in 51 ms against 213, and uses 45% less energy a token; llama.cpp, with Q8_0 where crit runs FP8, stays closer to BF16 (58% of the drift budget against 79%, both pass) |
| **A second holdout** | NemoChonk-Nano-95B-A7B-Preview, with no transformers class (wide residual streams, DeltaProduct mixers, 512 latent experts): the agent ported it and wrote its model plugin: 85.5 tok/s sampled decode at 200,000 tokens, its experts in host memory, in 4h 23m; sealed as built, not certified, since Eval could not score a model without a transformers class at the time |
| **A companion drafter** | Muse Glimmer 1.5 30B NVFP4 with Meta's DFlash 2 drafter: 376.1 tok/s sampled decode, 8,113 tok/s prefill and a 207 ms first token at 200,000 tokens, certified; amending the same run from strict to relaxed exactness added 34% to decode and 45% to prefill over its strict engine |
| **An engine of routes** | Qwen4-35B-A3B built onto the Muse Glimmer engine as its second route, starting from Glimmer's plugins, tables and decisions: 466.4 tok/s sampled decode, 12,426 tok/s prefill and a 133.4 ms first token at 200,000 tokens with 8-bit KV pages, first certified in 4h 57m; +6% decode, +28% prefill and +58% held-out decode over the Qwen4 engine built from crit alone, its first qualifying candidate in about half the hours |
| **Next** | Gemma 4 31B (dense) |

> [!CAUTION]
> These engines were built with a limited candidate budget and a limited time budget. They show what crit reaches on
> a budget and where each one stops, with the gaps Eval reports next to every score. Give a run more candidates and
> more time and its engine gets better.

<details>
<summary><strong>Dev box details</strong></summary>

| Part | Spec |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090, 32 GB, 450 W power limit |
| PCIe | Gen 4 x16 (the card supports Gen 5; the board's slot is Gen 4) |
| CPU | AMD Ryzen 5 9600, 6 cores, 12 threads |
| RAM | 96 GB DDR5 (2x 48 GB) at 4,800 MT/s |
| OS | Windows 11 Home (build 26200), engines run in WSL 2 on Ubuntu 24.04 |
| Driver and CUDA | NVIDIA driver 596.49 (CUDA 13.2), CUDA toolkit 13.1 |

</details>

---

<details>
<summary><strong>📋 Quality modes comparison</strong></summary>

<br />

**Goal:** Show what each quality mode buys, on the same model, GPU and agent.
**Limit:** Five candidates per run.

The quality mode sets how much output drift from the checkpoint an engine may trade for speed. `speed`, the default,
lets the engine pick its precision (4-bit and 8-bit activations, a lower-precision KV cache or head) within a budget
that only keeps out a broken engine (mean KLD 0.4). `preserve` holds drift within 5% (mean KLD 0.05): prompt
activations stay in 16 bits and a served reply must score exactly as the same text scored as a prompt. We built
Qwen3.8-27B on one RTX 5090 once in each mode: `mtp5-nvfp4-drafts` (the dense Qwen case study below) and
`mtp3-exact-prompt-rows`, which drafts 3 tokens a round from FP8 copies of the MTP layer and an NVFP4 copy of the
output head, and runs prompt rows on the decode kernels' 16-bit arithmetic.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-quality-modes.svg" width="720" alt="Sampled decode and prefill of both runs' Eval-measured candidates over active development time: decode ends at 199.5 tok/s in speed and 177.2 in preserve; prefill at 7,552 tok/s in speed and 2,371 in preserve" />
</p>

| | `speed` | `preserve` |
| --- | ---: | ---: |
| Sampled decode | **199.5 tok/s** | 177.2 tok/s |
| Prefill | **7,552 tok/s** | 2,371 tok/s |
| TTFT | **204 ms** | 423 ms |
| Perplexity vs reference | +0.8% | **+0.6%** |
| Mean KL divergence, worst path | 0.087 | **0.018** |
| Share of its mode's drift budget | 44% | 37% |
| Development time, five candidates | 5h 28m | **3h 44m** |
| API equivalent | $33.98 | **$29.99** |

- **Prefill is where the modes split.** `speed` feeds 4-bit activations to the 4-bit tensor cores; `preserve` sums
  a prompt row exactly like a decode row, on 16-bit arithmetic. `speed` reaches 43% of its 17,577 tok/s ceiling,
  `preserve` 47% of 5,018 tok/s.
- **Decode is close.** Both read the same stored 4-bit and 8-bit weights. `speed` is 13% faster because it drafts
  5 tokens a round from NVFP4 copies; `preserve` measured widths 2, 4 and 5 and kept 3.
- **Quality follows the mode.** Both stay within 1% of the checkpoint's perplexity; `preserve` drifts a fifth as far
  by KL divergence.
- **Pick** `preserve` when answers must stay close to the checkpoint, `speed` when speed matters more, as with agents
  that send long prompts.

| `preserve` candidate | What changed | Sampled decode | Prefill | TTFT | Dev time, cumulative | Agent tokens, cumulative | API equivalent, cumulative |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Working engine: its own model plugin on crit's library plugins, the stored 4-bit and 8-bit weights with 16-bit activations, Core's captured rounds, no drafting (about 67 tok/s in process) | – | – | – | 0h 30m | 40.3M | $12.84 |
| 2 | Drafts 3 tokens a round with the model's MTP layer, from FP8 copies of its matrices (sealed not qualified: the model plugin's own test lacked an MTP layer) | 163 tok/s | 2,226 tok/s | 521 ms | 1h 08m | 55.2M | $16.55 |
| 3 | Captured prompt chunks, kernel tuning for the engine's shapes, neutral plugins pruned, the test fixed (missed the resources gate: no device memory left after the long-context curve) | 174 tok/s | 2,363 tok/s | 425 ms | 2h 44m | 86.0M | $24.27 |
| 4 | An NVFP4 copy of the output head for drafting, in 8 row slices; cached memory released after long prompts | 178 tok/s | 2,370 tok/s | 497 ms | 3h 03m | 94.0M | $26.23 |
| **5** | **FP8 KV pages for the MTP layer; certified, every gate passed** | **177 tok/s** | **2,371 tok/s** | **423 ms** | **3h 44m** | **108.3M** | **$29.99** |

Measured like the dense Qwen case study below; the `preserve` run had no idle stretch, so its 3h 44m is the whole run.

</details>

---

<details>
<summary><strong>📋 llama.cpp comparison</strong></summary>

<br />

**Goal:** Measure the Qwen4-35B-A3B speed engine ("MoE that fits VRAM, built for speed" below) against llama.cpp on the same checkpoint, GPU and crit Eval run.
**Limit:** One Eval round each on a quiet host; llama.cpp at its best setting from a tuning sweep, crit as certified.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

1.89x</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

1.28x</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

2.3x</strong>

Faster first token
    </td>
    <td align="center" width="16%">
      <strong>

2.1x</strong>

Decode at 200K
    </td>
    <td align="center" width="16%">
      <strong>

-45%</strong>

Energy a token
    </td>
    <td align="center" width="16%">
      <strong>

79% vs 58%</strong>

Drift budget used
    </td>
  </tr>
</table>
</div>

<br />

Both engines served Qwen4-35B-A3B from the same files (revision `b5e5f103`) on the same RTX 5090 and were measured by
the same `crit eval run --url` with 200,000 tokens of context, quality mode `speed`, exactness `relaxed` and
`--certify`. crit served that case study's candidate 12. llama.cpp was upstream `9f3bd2c` (CUDA 13.1, sm_120a) on a
GGUF from `convert_hf_to_gguf.py --outtype q8_0`, the closest GGUF to the NVFP4 engine: the routed experts stay NVFP4
bit for bit, the rest, the MTP layer included, is Q8_0, with a q8_0 KV cache and flash attention. Its tuning sweep
picked a 2,048-token ubatch and MTP drafts of 2.
llama.cpp was ready in 12 minutes; the crit engine took 8h 19m of autonomous agent work.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-crit-vs-llamacpp.svg" width="720" alt="Decode of crit and llama.cpp on the same Qwen4-35B-A3B NVFP4 checkpoint and RTX 5090, measured by the same crit Eval run: 440 against 233 tok/s, at 32K context 407 against 212, at 200K 380 against 184" />
</p>

| KPI | crit | llama.cpp + MTP (2) | crit vs llama.cpp |
| --- | ---: | ---: | --- |
| Sampled decode | 439.8 tok/s | 232.8 tok/s | 1.89x |
| Prefill | 9,680 tok/s | 7,587 tok/s | 1.28x |
| TTFT, geometric mean | 161 ms | 370 ms | 2.3x lower |
| TTFT, chat (98 tokens) | 51 ms | 213 ms | 4.2x lower |
| Decode at 32K / 200K (sampled) | 407 / 380 tok/s | 212 / 184 tok/s | 1.92x / 2.1x |
| TTFT at 32K / 200K | 3.0 s / 20.9 s | 3.1 s / 24.5 s | 1.0x / 1.2x lower |
| Held-out languages (sampled) | 209 tok/s | 164 tok/s | 1.27x |
| Energy per output token | 0.51 J | 0.93 J | 45% less |
| Build time | 8h 19m | 12 min | |

- **Decode:** crit's MTP layer drafts up to five tokens at widths chosen by rate and accepts 3.7 tokens a round, with
  drafted greedy replies equal to plain greedy decoding; llama.cpp accepts 57% to 85% of its drafts of two.
- **First token:** llama.cpp spends about 180 ms of fixed time on a request; crit reaches a 98-token chat prompt's first
  token in 51 ms from prompt chunks captured as CUDA graphs. The prefill gap narrows as prompts grow: 9,211 against
  6,047 tok/s on a 1.9K-token tool call, 9,565 against 8,596 on the 14K-token agent prompt.
- **Quality:** llama.cpp is closer to BF16. Its non-expert weights are Q8_0 where crit runs FP8 W8A8, an NVFP4 head and
  an FP8 KV cache: reply perplexity 2.627 against 2.655 (BF16 2.640), reply KL divergence 0.024 against 0.081, prompt KL
  divergence 0.379 against 0.445, reply top-1 agreement 95.6% against 92.4%. Both pass, llama.cpp at 58% of the drift
  budget and crit at 79%. llama.cpp's scores come from a small libllama program at the server's settings (llama-server
  has no fixed-text score call): development evidence, not a certified gate.
- **Noise:** crit's figures are a clean rerun on a quiet host (439.8 tok/s sampled, 442.1 certified; a disturbed first
  run measured 385.7). Sampled decode is one repetition of six cases and moves with the sampled tokens. Held-out
  prompts are cut anew each run, so that row is noisier still (crit's first run: 280 tok/s).
- **Not measured for llama.cpp:** concurrency and the lower-context gate (one server slot), follow-up turns (its prompt
  cache is off so every request times a full prefill), and drafts per round, so Eval's headroom lines price it at one
  token a pass.

Measured with `crit-eval` at `3c2b5e6` (`crit-eval-v0.10.0`, whose sampling check skips llama-server's refused
`logprobs` with tools and streaming). Decode is sampled at the model's own settings (temperature 1.0, top_p 0.95,
top_k 20), the geometric mean over Eval's speed cases.

</details>

---

<details>
<summary><strong>📋 [Qwen architecture] Dense, fits VRAM</strong></summary>

<br />

**Goal:** Get to a fast, working engine for a dense model as quickly as possible.
**Limit:** A fixed candidate budget.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

5h 28m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

199.5 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

7,552 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

204 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+0.8%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.087</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

`mtp5-nvfp4-drafts` runs Qwen3.8-27B in its stored NVFP4 and FP8 weights on one RTX 5090 with 200,000 tokens of
context, in the `speed` quality mode. One coding agent built it from `crit` and `crit-eval` alone: `crit`'s library
plugins (projections on the stored weights, FP8 attention pages, the gated-delta recurrence, fused norms, sampling)
plus a model plugin it wrote for the architecture, which `crit` did not have. The model's MTP layer drafts 5 tokens
a round in Core's captured rounds from NVFP4 copies of that layer and the output head; the verify pass keeps the
stored weights and samples with rejection sampling on the GPU. Prompts run the gated-delta layers as chunked
tensor-core scans.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-qwen-speed.svg" width="720" alt="Sampled decode and prefill of each Eval-measured candidate over the run's 5h 28m of active development: decode rises from 166 to 199.5 tok/s, prefill from 6,015 to 7,552 tok/s" />
</p>

| Candidate | What changed | Sampled decode | Prefill | TTFT | Dev time, cumulative | Agent tokens, cumulative | API equivalent, cumulative |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Working engine: its own model plugin on crit's library plugins, drafting 3 tokens with the model's MTP layer in captured rounds (two drafts before it failed checks: short prompt chunks took decode arithmetic, then short prompts' first tokens jittered) | – | – | – | 0h 59m | 41.4M | $12.60 |
| 2 | Plugin round: the ablation kept fused norms (+14% decode) and an NVFP4 copy of the MTP layer (+4%); six other library plugins measured neutral and were dropped | 166 tok/s | 6,015 tok/s | 264 ms | 2h 59m | 61.9M | $21.83 |
| 3 | Chunked tensor-core recurrence for prompts, an NVFP4 copy of the output head for drafting (a draft with crit's native prompt GEMMs failed smoke: it broke causality at 100 to 255 rows) | 173 tok/s | 7,620 tok/s | 202 ms | 4h 45m | 77.2M | $29.75 |
| 4 | Drafts 5 tokens a round, 4,096-token prompt chunks (missed two gates: no device memory left after the long-context curve, one Japanese prompt in generality) | 199 tok/s | 7,742 tok/s | 198 ms | 5h 09m | 85.4M | $31.91 |
| **5** | **2,048-token prompt chunks again for memory headroom; certified, every gate passed** | **199.5 tok/s** | **7,552 tok/s** | **204 ms** | **5h 28m** | **93.9M** | **$33.98** |

- **What shaped it:** the plugin round kept fused norms (+14% decode) and the NVFP4 MTP copy (+4%) and dropped six
  neutral plugins; chunked tensor-core scans lifted prefill to 7,620 tok/s; drafting 5 tokens a round took decode
  to 199 tok/s, and 2,048-token chunks won back the memory headroom 4,096 had cost.
- **The run:** nine sealed candidates on five rungs (a draft that fails a check is fixed as a new candidate of the
  same rung), 5h 28m of active development (two overnight offline stretches, 4h 01m, left out) and $33.98 at Anthropic's
  API list prices for Claude Opus 5.5 (`crit run cost`; 98% of the tokens are cache reads). The last three columns are
  running totals.

Measured with `crit-eval` (`crit-eval-v0.6.0`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top-p 0.95, top-k 20), the geometric mean over Eval's speed cases.

- **Long context:** a prompt that fills all 200,000 tokens gets its first token after 100 s. This version of Eval timed
  decode at long context, on held-out prompts and with several clients greedily, which is no speed, so those figures
  are left out here and on crit-hub.
- **Quality:** the worst path uses 44% of the `speed` drift budget, and drafting never changes the output: greedy
  replies are token for token what plain greedy decoding produces.
- **What is left:** a verify pass takes 42.9 ms against the 13.8 ms its weight reads need. The NVFP4 prompt GEMMs
  run at about 40% of the GPU's FP4 rate on every GEMM structure `crit` offers, and the long-context prompt reader
  takes 100 s at 200,000 tokens against a 26 s floor.

</details>

---

<details>
<summary><strong>📋 [Inkling architecture] Looped MoE, fits VRAM</strong></summary>

<br />

**Goal:** Take an architecture crit could not run to a fast engine: first the support in crit, then the engine.
**Limit:** A fixed candidate budget for the engine run.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

1.5 days</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

196.7 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

8,036 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

141 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+42%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.188</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

`block-drafter-fp4-experts` runs Inkling-2-Mini (26.4B parameters, 3.4B active) on one RTX 5090 with 200,000 tokens
of context, in the `speed` quality mode, from the vendor's checkpoint (NVFP4 experts, MXFP8 on the last four layers,
the rest in 16 bits). Its decoder is unlike the others: the middle 12 of its 24 layers run three times with the same
weights, so a token visits 48 layer applications; attention residuals join blocks of layers; relative attention adds
a per-token distance bias; 128 experts are routed top-8 with a capped SwiGLU; and a stored block drafter fills 8
drafts in one pass. The model reasons before it answers and writes tool calls in a syntax of its own.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-inkling-loop.svg" width="720" alt="Inkling-2-Mini: sampled decode and prefill of each Eval-measured candidate; candidates 12 and 15 missed a gate; candidate 19 decodes at 198.6 tok/s and prefills at 8,269, rebuilt from main 196.7 and 8,036" />
</p>

| Candidate | What changed | Sampled decode | Prefill | TTFT | Gates |
| --- | --- | ---: | ---: | ---: | --- |
| 1 to 11 | Device memory at 200,000 tokens, the causal check, a long-text score, prompt steps under the cancel grace | | | | serve check |
| 12 | The model's tool-call syntax | 204.0 | 9,357 | 129 | retrieval, lower context fail |
| 15 | Reasoning apart from the answer, retrieval with a reasoning budget | 199.1 | 9,154 | 132 | retrieval at 32K and 200K fails |
| 19 | 1,536-token prompt chunks, a thinking budget that holds for the whole reply | 198.6 | 8,269 | 135 | all pass |
| rebuilt | Candidate 19 built again from `crit` and `crit-eval` main | 196.7 | 8,036 | 141 | all pass |

- **Support first:** the agent built all of it into crit's library, for any model that has it: the model plugin
  `inkling2-loop-model`, the techniques `relative-attention`, `block-attention` and `block-drafter`, the capped
  SwiGLU, MXFP8 and NVFP4 (`fp4-row`, `fp4-tile`) experts in `grouped-experts`, the distance bias in
  `paged-kv-attention`, and model-owned tool-call and reasoning syntax. crit-eval learned to score looped layers and
  to judge an answer apart from its reasoning (`crit-eval-v0.8.1`). Each piece is tested against the reference
  implementation on a small random checkpoint.
- **The engine:** every weight on the device, trunk and head re-encoded to FP8, FP8 KV pages, experts on the FP4
  tensor cores for prompts, the block drafter drafting up to 7 tokens at widths chosen by rate, and 1,536-token prompt
  chunks so a step at 200,000 tokens ends inside the one-second cancel grace.
- **The run:** 1.5 days, the support and 19 candidates together, steered interactively, so agent tokens are not
  counted. It runs on a drift budget its owner approved for this model (perplexity ratio 1.6, KL p99 5.5, against
  the mode's 1.4 and 4.0): an open-track result, since the looped layers carry every rounding difference three times.

Measured with `crit-eval` (`crit-eval-v0.8.1`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, its `generation_config.json`), the geometric mean over Eval's speed cases.

- **Long context:** 192 tok/s decode at 32K and 129 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 68 s; held-out prompts in other languages decode at 187 tok/s
- **Quality:** the worst path (a 1,024-token text's served answer) uses 79% of the approved drift budget; drafted greedy replies match plain
  greedy decoding token for token.
- **Concurrency:** 180 tok/s with one client, 252 tok/s with two together, 230 tok/s with four
- **What is left:** a model pass takes 11.5 ms against its 3.1 ms bandwidth floor (the looped span runs 12 layers three times; 2.0x on decode); the CUDA prompt chunk with the distance bias, off while a prefix's rows follow the prompt's length in the plugin path, about 15% on prefill

</details>

---

<details>
<summary><strong>📋 [Qwen architecture] MoE larger than VRAM</strong></summary>

<br />

**Goal:** Serve a mixture-of-experts checkpoint almost four times larger than the GPU's memory, as fast as the run gets.
**Limit:** A candidate budget of five; quality mode `speed` with the [exactness setting](docs/PLUGINS.md#exactness) `relaxed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

6h 55m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

127.3 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

1,336 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

1.51 s</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+4.0%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.10</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

`expert-cache-keep7-mtp3` runs Qwen3.8-Flash-Next on one 32 GB RTX 5090 with 200,000 tokens of context, in quality
mode `speed` with exactness `relaxed`, from NVIDIA's 117 GB FP4-Local checkpoint (512 NVFP4 routed experts, 10 a
token; MXFP8 attention and gated-delta projections; an n-gram table; an MTP layer). Every plugin, `qwen4-exp-model`
included, comes from crit's library on main after the 0.29 release; the agent fixed one, the sparse indexer's select
workspace. The 66 GB of routed experts live in host memory behind an elastic device cache of about 8,800 experts
(`expert-offload`), misses copied over PCIe; each token keeps 7 of its router's 10 routes; the MTP layer drafts three
tokens a round. It replaces `ranked-expert-cache-mtp3`, the engine of this case study's earlier run (108.3 tok/s,
62% of the drift budget, measured with `crit-eval-v0.8.1`).

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-qwen-flash-next.svg" width="720" alt="Qwen3.8-Flash-Next: sampled decode and short-prompt prefill of each candidate measured by crit run ablate on Eval's speed cases: decode rises from 97.9 to 123.2 tok/s, prefill from 224 to 278" />
</p>

| Candidate | What changed | Sampled decode | Quality budget | Eval |
| --- | --- | ---: | ---: | --- |
| 1 | Experts in host memory behind the device cache, tables as file rows, MTP drafts, a fixed-size indexer workspace | about 88 | | serve check |
| 2 | The plugin round: recurrent-state recovery, chain verifier, draft width 4 | 97.9 | 32% | ablation |
| 3 | Draft width 3, 9 of 10 routes | 106.9 | 39% | ablation |
| 4 | 8 of 10 routes | 117.1 | 30% | ablation |
| 5 | 7 of 10 routes | 127.3 | 36% | certified, every gate that ran passes |

- **What shaped it:** the PCIe link. The experts don't fit the device, so a decode step takes 20 ms against a 4.7 ms
  all-device floor, and the gap is missed experts copied over the link at 104 us each (the CPU tier took 297). The
  GPU links at PCIe 4.0 x16, and the engine copies at 94% of a raw pinned copy's rate. Every lever that paid cut that
  traffic: draft width 3 instead of 4 (+6.2% decode), then 9, 8 and 7 of 10 routes (+15.5%, +9.9%, +5.2%). Six routes
  failed quality at 102% of the drift budget; the ranked cache policy and draft width 5 measured slower.
- **The run:** 6h 55m, nine sealed candidates on five rungs, $24 at API list prices. Candidate 1 took five builds:
  host memory overrun, a 4-bit head rule clash, a gap between decode and prefill, and step memory overrun, the last
  fixed by the indexer workspace. The decode figures of candidates 1 to 4 come from `crit run ablate` on Eval's speed
  cases (candidate 1's on other cases; candidate 5 read 123.2 there).
  Closed track: the mode's budget, one engine load, the checkpoint's own drafter.

Measured with `crit-eval` (`crit-eval-v0.10.0`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95, top_k 20), the geometric mean over Eval's speed cases.

- **By case:** chat 171 tok/s, code 120, math 116, tool calls 111, long summaries 107, long agent turns 131; a chat prompt reaches its first token in 0.47 s, and a follow-up turn served from the prompt cache in 0.37 to 0.49 s
- **Long context:** 105 tok/s decode at 32K and 78 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 113 s; held-out prompts in other languages and code decode at 92 tok/s
- **Quality:** the worst path (a 32,768-token text's prompt rows) uses 36% of the drift budget; drafted greedy replies match plain greedy decoding token for token
- **Concurrency:** 81 tok/s with one client, 88 tok/s with two, 76 tok/s with four: every client's rows add expert misses over the same link
- **What is left:** decode runs at 25% of the ceiling Eval prices for this drafter. A PCIe 5.0 x16 slot would double the link rate every figure here is bound by; a prompt of a few hundred tokens is bound by its distinct missed experts (512 tokens take 1.9 s, one sweep of the experts off the device)

</details>

---

<details>
<summary><strong>📋 [Nemotron architecture] Hybrid Mamba MoE larger than VRAM, a holdout</strong></summary>

<br />

**Goal:** Build an engine for an architecture crit had never seen, a holdout, from crit and crit-eval alone.
**Limit:** A fixed candidate budget of five, crit's own defaults for every term but the quality mode.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

12h 48m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

43.0 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

2,109 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

1.99 s</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+1.5%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.07</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

`cpu-split-keep12` runs Nemotron 3.5 Super VL 120B-A12B (the text path) on one 32 GB RTX 5090 with 200,000 tokens of
context, in the `speed` quality mode, from NVIDIA's NVFP4 checkpoint: 40 Mamba-2 layers, 40 latent MoE layers with 512
ungated relu² experts (22 a token), 8 attention layers without positions, and an MTP layer. crit had none of it: the
agent wrote `nemotron-h-model` and put what any model can use into crit's library, each piece tested (Mamba-2's scan
in recurrent-scans, relu² experts in grouped-experts, expert-offload and the CPU tier, single-block hybrids in
`model-template`). The 61 GB of routed experts live in host memory behind a device cache; a miss is computed on the
CPU or copied over PCIe, the two splitting the misses.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-nemotron-holdout.svg" width="720" alt="Nemotron 3.5 Super VL: sampled decode and prefill of each Eval-measured candidate: decode rises from 26.0 to 43.0 tok/s, prefill from 1,774 to 2,109" />
</p>

| Candidate | What changed | Sampled decode | Prefill | TTFT | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | The new model plugin and library pieces, experts in host memory behind the device cache, MTP drafts | | | | serve check |
| 2 | The plugin round: the CPU tier for relu² misses, fused norms, elastic states | 26.0 | 1,774 | 2,577 | small |
| 3 | Plain decode, misses split between the CPU and the link | 29.4 | 1,770 | 2,520 | medium |
| 4 | 12 of 22 routes | 44.5 | 1,816 | 2,053 | medium |
| 5 | 1,024-token prompt spans | 43.0 | 2,109 | 1,990 | certified, all gates pass |

- **What shaped it:** the MTP drafter made decode 8% slower (every verify column pays its own expert misses), so the
  engine decodes plain. Splitting misses between CPU and link paid 11.5%. 12 of 22 routes paid 51% at 32% of the
  drift budget; 8 fail crit smoke's decode-against-prefill check. 1,024-token prompt spans paid 16% prefill; 2,048
  failed the step-memory check.
- **The run:** 12h 48m, thirteen sealed candidates on five rungs, $69 at API list prices. Closed track.

Measured with `crit-eval` (`crit-eval-v0.9.0`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95), the geometric mean over Eval's speed cases.

- **Long context:** 41 tok/s decode at 32K and 29 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 81 s; held-out prompts in other languages and code decode at 44 tok/s
- **Quality:** the worst path (a 32,768-token text's prompt rows) uses 32% of the drift budget
- **Concurrency:** 35 tok/s with one client, 37 tok/s with two, 35 tok/s with four: the CPU tier bounds every client's misses
- **What is left:** a model pass takes 22.2 ms against a 12.1 ms floor priced from host memory at an 81% cache hit rate, the misses' CPU and link time; prompts sweep their layers' experts over the PCIe 4.0 link, which the compute ceiling does not price

</details>

---

<details>
<summary><strong>📋 [Qwen architecture] MoE that fits VRAM, built for speed</strong></summary>

<br />

**Goal:** Take a mixture-of-experts checkpoint that fits the GPU as far toward its physical limits as the run gets, for speed.
**Limit:** A candidate budget of five; quality mode `speed` with the [exactness setting](docs/PLUGINS.md#exactness) `relaxed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

8h 19m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

442.1 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

9,824 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

161 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+6.2%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.48</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

The engine runs Qwen4-35B-A3B on one 32 GB RTX 5090 with 200,000 tokens of context, in quality mode `speed` with
exactness `relaxed`, from RadixArk's NVFP4 checkpoint (revision `b5e5f103`): 256 NVFP4 routed experts, 8 a token; a
21.5 GB n-gram table; an MTP layer; 30 gated delta-rule and 10 sparse indexed-attention layers over four residual
streams. Everything fits on the device. The trunk runs FP8 (W8A8), the head NVFP4, the experts W4A4, the KV cache FP8;
the MTP layer drafts at widths chosen by rate (1 to 5) and accepts 3.72 tokens a round; prompts run in 2,048-token
chunks captured as CUDA graphs. The agent started from crit's main after the 0.28 release with the library's
model plugin for Qwen4 (`qwen4-exp-model` today).

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-qwen4-speed.svg" width="720" alt="Qwen4-35B-A3B: sampled decode and prefill of each Eval-measured candidate: decode from 400.0 to 442.1 tok/s, prefill from 4,754 to 9,824" />
</p>

| Candidate | What changed | Sampled decode | Prefill | TTFT | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 5 | The plugin round: grouped experts, fused norms, MTP drafts; the DFlash 2 drafter, a 32K draft vocabulary and fixed draft widths measured and dropped | 400.0 | 4,754 | 354 | small, passes |
| 10 | 2,048-token prompt chunks on the exact scan, draft widths chosen by rate | 443.4 | 9,280 | 252 | medium, passes |
| 11 | Prompt chunks captured as CUDA graphs with the MTP layer | 425.6 | 9,288 | 167 | medium, passes |
| 12 | Captured chunk sizes up to 2,048 tokens | 442.1 | 9,824 | 161 | certified, all gates pass |

- **What shaped it:** 2,048-token prompt chunks doubled prefill once the exact scan covered the whole chunk (4,096
  failed decode-matches-prefill and outgrew step memory). Capturing the chunks, after the agent made them return the
  residual streams the MTP layer reads, took the first token from 252 to 167 ms; captured sizes up to 2,048 gave long
  prompts another 9.5%. The DFlash 2 drafter (`162f0a55`) decoded 14.6% slower than the MTP layer; widths chosen by
  rate gained 1.5%.
- **The run:** 8h 19m, five budgeted candidates (candidate 3, the library's defaults, had no Eval), $29 at API list
  prices. Ablations ran two to three paired rounds, so differences under about 2% are noise.

Measured with `crit-eval` (`crit-eval-v0.10.0`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95, top_k 20), the geometric mean over Eval's speed cases.

- **By case:** tool calls and long agent turns decode at 620 and 589 tok/s with 4.8 and 5.7 tokens accepted a round, chat and long summaries at 312 and 332 with 2.4 and 2.7; chat and code prompts reach their first token in 51 and 50 ms, a long summary in 373 ms, a long agent prompt in 1.4 s, and a follow-up turn served from the prompt cache in 84 ms
- **Long context:** 487 tok/s decode at 32K and 380 tok/s at 200,000 tokens, 101% of the ceiling Eval measures for it; a full 200,000-token prompt reaches its first token in 21.3 s; held-out prompts in other languages and code decode at 290 tok/s
- **Quality:** the worst path (a 1,024-token text's served tokens) uses 79.5% of the drift budget, perplexity x1.062; drafted greedy replies match plain greedy decoding token for token
- **Concurrency:** 315 tok/s with one client, 444 tok/s with two, 540 tok/s with four, every reply equal to the serial one
- **What is left:** a model pass takes 6.29 ms against a 3.82 ms floor, and decode runs at 79% of the ceiling Eval measures for this drafter's acceptance, prefill at 41% (long prompts run about twice their matmul floor), the first token at 35% (a short prompt spends 44 to 52 ms in the engine against a 16 ms floor)

</details>

---

<details>
<summary><strong>📋 [NemoChonk architecture] Wide-stream DeltaProduct MoE larger than VRAM, a holdout</strong></summary>

<br />

**Goal:** Build an engine for an architecture crit had never seen, a holdout, from crit and crit-eval alone.
**Limit:** A fixed candidate budget of five, crit's own defaults for every term but the quality mode.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

4h 23m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

85.5 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

1,493 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

23.0 s</strong>

Warm start
    </td>
    <td align="center" width="16%">
      <strong>

+0.9%</strong>

Perplexity vs port
    </td>
    <td align="center" width="16%">
      <strong>

98%</strong>

Top-1 agreement
    </td>
  </tr>
</table>
</div>

<br />

`mtp-rate-expert-offload` runs NemoChonk-Nano-95B-A7B-Preview on one 32 GB RTX 5090 with 200,000 tokens of context, in
the `speed` quality mode, from sojufx's NVFP4 repack of Mistral's checkpoint (revision `2a7dd862`): 72 sublayers over
three wide residual streams, gated DeltaProduct mixers with three Householder updates a token, 8 sparse MQA sublayers
whose DSA indexer picks 2,048 positions, latent shortcut MoE layers with 512 experts (10 a token), clamped relu² MLPs
and a 3-deep MTP layer. crit had none of it and no transformers class existed: the agent ported the model to
transformers to have a reference, then wrote `nemochonk-model` and `householder-recurrence`, both in crit's library
since, over crit's library (model-template, expert-offload, quantized-projections, greedy-head-drafter). The 51 GB of NVFP4
experts live in host memory behind a device cache of about 41% of them; a miss is computed on the CPU or copied over
the link. The trunk runs FP8, the KV cache FP8.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-nemochonk-holdout.svg" width="720" alt="NemoChonk-Nano: sampled decode by crit Eval speed case at temperature 1.0, from 80.9 tok/s (chat) to 96.3 (math), geometric mean 85.5; prefill by prompt length, 597 tok/s at 1K, 1,493 at 8K and about 1,440 at 200K" />
</p>

| Candidate | What changed | serve --check | State |
| --- | --- | --- | --- |
| 1 | The new model plugin, FP8 trunk, NVFP4 experts through expert-offload, plain decode | plugin tests, step memory, start time | check failed |
| 2 | Plugin tests, the indexer's fixed-size score buffer, recorded decisions | start time (54.2 s) | check failed |
| 3 | The checkpoint's MTP layer drafting at width 3 | start time (53.1 s) | check failed |
| 4 | Draft width chosen per round by rate over 1, 2 and 3 | start time (50.6 s) | check failed |
| 5 | Candidate 4 unchanged, checked under crit's fixed serve --check | every check passes, warm start 23.0 s | built |

- **What shaped it:** a width-3 round costs about two plain steps (21 ms against 10.6 to 12.6), since each verify row
  routes 10 of 512 experts on 40 MoE sublayers and brings its own cache misses, so wide drafts barely pay; narrow
  rounds keep most of the acceptance at a fraction of the cost, and the engine chooses each round's width by rate over
  1, 2 and 3. The start-time failures of candidates 1 to 4 were crit's: serve --check
  judged a start crit serve never makes (graphs captured and every warm request run inside the load). crit fixed the
  check (`212792d2`) and candidate 5, the same engine, starts warm in 23.0 s, cold in 32.2 s.
- **The run:** 4h 23m from the build's first command to the sealed engine (the run record covers the last 3h 17m: the
  agent ported the model and wrote the first plugin pieces before it created the run), five candidates, $65 at API list
  prices. Open track.

Not certified by `crit-eval`: Eval scores its fixed texts through a transformers class and there was none for
`nemochonk`, so no candidate could be certified and candidate 5 is sealed `built`. Since `crit-eval` 0.10.3 the
reference can run the modeling code a checkpoint ships (`trust_remote_code`), so a NemoChonk engine built today can be
certified; this one has not been measured again. Its decode comes from crit Eval's
speed part against the served engine; its other figures from serve --check, crit smoke and measurement in process at
batch 1 against the agent's transformers port.

- **Speed:** 85.5 tok/s sampled decode at temperature 1.0 (the protocol's default; the checkpoint ships no generation
  config), crit Eval's speed part over the served engine at 200,000 tokens, 3 seeds a case: chat 80.9, code 81.2, math
  96.3, long-summary 84.7 (standard error 2.6%), 1.82 tokens a round, first token 1,023 ms. Four of the six speed
  cases: agent-long's document is too short under this tokenizer and tool-call needs tools the engine does not
  declare, so the result is partial. Prefill 597 tok/s at 1K tokens, 1,493 at 8K, about 1,440 over serve --check's
  199,973-token prompt
- **Quality:** on the port's fixed texts, NLL 1.858 against the port's 1.849 a token (perplexity x1.009), top-1 98%,
  mean |Δ logp| 0.11; the greedy chat reply is the BF16 trunk's token for token; crit smoke's fluent perplexity 3.40,
  decode-matches-prefill, causal, recall and concurrency pass at 200,000 and 49,152 tokens
- **Drafts:** the engine's first drafts are accepted exactly where the port's MTP layer predicts the next token in
  183 of 191 rounds (the other 8 within 1.5 logits of a tie); serve --check accepted 986 drafts over 1,058 rounds
- **What is left:** a wider drafter pays only once a verify row's expert misses cost less (a larger device cache, or
  verify rows that share routes)

</details>

---

<details>
<summary><strong>📋 [Muse Glimmer architecture] Dense with a companion drafter</strong></summary>

<br />

**Goal:** Build a complete engine for a dense checkpoint and its published companion drafter, then take the same
run on to relaxed exactness.
**Limit:** A candidate budget of five under exactness `strict`, then three more after the run was amended to
`relaxed`; quality mode `speed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

8h 12m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

376.1 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

8,113 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

207 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+1.5%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.21</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

The engine runs Muse Glimmer 1.5 30B on one 32 GB RTX 5090 with 200,000 tokens of context, in quality mode `speed`
with exactness `relaxed`, from Meta's NVFP4 checkpoint (revision `10be8b0a`): a dense 52-layer decoder of
sliding-window and global (NoPE) attention layers with gated attention, its MLP W4A4 and its attention, embedding and
head W4A16. Meta's DFlash 2 companion drafter (5 layers, also stored in NVFP4) drafts a block of 15 tokens a pass and
the target verifies them in captured rounds, 6.2 tokens a round sampled. The decode and verify rows run on mma-rows
tiles swept for the model's ten matrix shapes; under relaxed exactness the prompt rows take the native FP4 GEMM, FP8
rows for the weight-only matrices and the prefill attention reader; the KV cache is FP8. The agent started from
crit's main after the 0.31 release with the library's `muse-glimmer-model`, and fixed two things in crit's library
on the way: reading a companion drafter stored in W4A16 NVFP4 as stored, and multiplying a draft-only NVFP4 matrix
that has no activation scale.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-glimmer-relaxed.svg" width="720" alt="Muse Glimmer 1.5 30B: sampled decode and prefill of each Eval-measured candidate: decode from 239.8 to 376.1 tok/s, prefill from 3,592 to 8,113" />
</p>

| Candidate | What changed | Sampled decode | Prefill | TTFT | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 6 | The DFlash 2 drafter at a fixed width of 15, a race draw, NVFP4 KV pages (strict) | 239.8 | 3,592 | 441 | small, passes |
| 7 | mma-rows swept for the model's shapes, prompt chunks captured as CUDA graphs | 280.7 | 3,659 | 398 | medium, passes |
| 8 | The split-KV attention reader | 322.8 | 5,181 | 280 | medium, passes |
| 9 | FP8 KV rows, 1,024-token captured chunks | 281.4 | 5,611 | 278 | certified (strict), all gates pass |
| 10 | Relaxed prompt rows: native FP4 GEMMs, FP8 rows for the weight-only matrices, the prefill reader | 375.8 | 7,847 | 212 | certified, lower context missed |
| 12 | INT8 prompt attention | 364.0 | 7,703 | 210 | certified, all gates pass |
| 13 | Candidate 10 with 512 MiB of split-reader partials a launch | 376.1 | 8,113 | 207 | certified, generality flagged |

- **What shaped it:** the mma-rows sweep took the verify round from 22.3 to 17.7 ms and put the round's matmul at its
  weight floor; captured prompt chunks made short prompts twice as fast, and the split-KV reader added 31% to prefill.
  Under strict exactness every prompt row had the decode tile's bits, which held prefill at 15% of its ceiling;
  relaxing it added 40% to prefill and took a 200,000-token prompt's first token from 94 to 57 s. INT8 prompt
  attention passed its gates but made long-context first tokens 43% slower, and 2,048-token prompt chunks took 1.3 s a
  step at 200,000 tokens of depth, over crit serve's 1 s cancel bound (candidate 11 failed its checks on it).
- **The run:** 8h 12m over two segments, eight budgeted candidates, $29 at API list prices. Candidates 1 to 5 were
  the proof of concept and the plugin round (1 and 2 failed until the two library fixes landed). Open track: the
  drafter is a companion, not the checkpoint's own draft layers.

Measured with `crit-eval` (`crit-eval-v0.10.2`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95, top_k 64), the geometric mean over Eval's speed cases.

- **By case:** math and tool calls decode at 860 and 488 tok/s with 13.5 and 8.0 tokens accepted a round, chat and
  long summaries at 270 and 269 with 4.4 and 4.6; chat and code prompts reach their first token in 62 ms, a long
  agent prompt in 1.9 s, and a follow-up turn served from the prompt cache in 69 ms
- **Long context:** 202 tok/s decode at 32K and 140 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its
  first token in 56 s
- **Quality:** the worst path (a 32,768-token prompt) uses 70.5% of the drift budget; drafted greedy replies match
  plain greedy decoding token for token
- **Concurrency:** 321 tok/s with one client, 300 with two, 330 with four, every reply equal to the serial one
- **Generality:** flagged against candidate 10, whose decode rows are the same: one held-out set (SQL) drew a reply
  that decoded at 3.8 tokens a round against 12.8, while held-out decode overall moved 2.1%
- **What is left:** a model pass takes 16.25 ms against a 10.74 ms floor, prefill runs at 22% of its compute ceiling
  (the prompt matmul about 103 us a token), a 200,000-token prompt's first token at 24% of its floor, and drafted
  rounds serve one request at a time

</details>

---

<details>
<summary><strong>📋 [Engine of routes] Qwen4 built onto the Muse Glimmer engine</strong></summary>

<br />

**Goal:** Grow an existing engine by a second model instead of building one from crit alone, and see whether starting
from a measured engine pays.
**Limit:** A candidate budget of five; quality mode `speed` with exactness `relaxed`; the same RTX 5090.

<div align="center">
<table>
  <tr>
    <td align="center" width="20%">
      <strong>

4h 57m</strong>

Run time
    </td>
    <td align="center" width="20%">
      <strong>

466.4 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="20%">
      <strong>

12,426 tok/s</strong>

Prefill
    </td>
    <td align="center" width="20%">
      <strong>

133.4 ms</strong>

TTFT
    </td>
    <td align="center" width="20%">
      <strong>

328.7 tok/s</strong>

Held-out decode
    </td>
  </tr>
</table>
</div>

<br />

An [engine of routes](docs/PLUGINS.md#an-engine-of-routes) is one engine folder that serves several models: each
route pins its own plugin versions, kernel tables and decisions over a shared pool of plugin files, and requests go
to the route of the model they name. The agent started from `crit-labs/dflash2-relaxed-prompt-rows`, the Muse Glimmer
engine of the case study above, and built RadixArk's Qwen4-35B-A3B NVFP4 onto it with `crit run create --onto`: the
run's first candidate was Glimmer's route (its plugins, options, tables and decisions) with the model plugin swapped
for Qwen4's. Twelve candidates later the first qualifying one joined the engine as its second route (`crit engine add
--run`), 266 files, while Glimmer's route kept its bytes and its measurements; candidate 14, the same engine with 8-bit
KV pages (below), replaced it in the release check. The run used crit 0.33.0 before its release and `crit-eval-v0.10.3`.

| | `mtp-rate-captured-2k-chunks`, built from crit alone (crit 0.29) | Qwen4 route onto the Glimmer engine (crit 0.33) | Change |
| --- | ---: | ---: | ---: |
| Sampled decode | 439.8 tok/s | 466.4 tok/s | +6.0% |
| Prefill | 9,680 tok/s | 12,426 tok/s | +28.4% |
| TTFT | 161 ms | 133.4 ms | -17.1% |
| Held-out decode | 208.6 tok/s | 328.7 tok/s | +57.6% |
| Drift budget used | 79.5% | 63% | |
| KV pages | FP8 | FP8 (`fp8:row`) | |

The left column is that engine's crit-hub card (its run's own certified Eval measured 442.1 / 9,824 / 161 ms); the
right is candidate 14's certified Eval. Both ran 200,000 tokens of context. Every gate of the new route's Eval passed,
generality against candidate 12 among them.

- **What carried it from Glimmer:** the split-KV attention reader, FP8 prompt rows, fused norms, the race draw in
  sampling and the device placement came with the route and stayed. The run added what Qwen4 needs: its experts,
  router, recurrence and MTP drafter (drafting alone +75% decode), kernel tables swept on Qwen4's shapes, draft widths
  chosen by rate over 2 to 5 (3.89 tokens a round) and INT8 prompt attention.
- **What it cost** (`crit runs starts`, one run on each side, so one data point): 4.96 hours, $20.64 at API list
  prices and 12 candidates, the first qualifying one (candidate 12) after 4.88 hours and $19.33. The Qwen4 run of the
  case study above, from crit alone, reached its first qualifying candidate after 9.37 hours and $25.11 (10
  candidates) and ran 27.4 hours and $81.96 in all.
- **KV pages:** the run's first qualifying candidate (12) served 16-bit KV pages. The release check built candidate 14
  from it with `fp8:row` pages, the recurrence at its default and 64 sparse partitions: crit smoke passed 12 of 12, and
  its certified Eval measured sampled decode 6.3% below candidate 12's 498.0 tok/s, prefill +0.9%, TTFT and long-context
  decode within the noise and held-out decode +4.0%, with 63% of the drift budget used against 79%. It took about 40
  minutes of GPU time, outside the run's hours above.

**Feeding improvements back.** A later route often improves a plugin an older route shares, so each model an engine
gains can make its other routes better ([feeding an improvement back](docs/PLUGINS.md#feeding-an-improvement-back)).
On a copy of the grown engine, `crit engine status --fit` offers Glimmer's route two plugins from the Qwen4 route,
`speculation` and `_sources/experts`, both measured (by candidate 12's certified Eval) and both fitting Glimmer's
checkpoint and the GPU. `crit engine upgrade --from qwen4-35b-a3b@NVFP4 --plugin plugins/speculation` writes Glimmer's
upgraded package and says what it costs to measure again: the route's Evals and serving check and the swapped
plugin's tests; the other eleven plugins' tests still hold. The release check measured it as a candidate of the model's
own route: it qualified with every gate passed, at 367.1 tok/s sampled decode, 7,949 tok/s prefill and a 213 ms first
token against the route's own 376.1, 8,113 and 207 ms. Qwen4's speculation plugin, with its rate width policy, does not
pay on Glimmer's DFlash drafter, so Glimmer's route keeps its original pins. An upgrade that does pay joins the engine
with `crit engine upgrade --finish`.

</details>

---

## How `crit` works

An agent builds the engine as a series of candidates. Each candidate is a complete,
servable engine, measured the same way, and each next one is chosen from the last one's numbers.
A candidate is assembled from [plugins](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md), one per slot (attention, KV cache, drafter, ...).
Before Eval measures it, [crit smoke](https://github.com/crit-labs/crit/blob/main/smoke/README.md) checks its quality paths in minutes, and an ablation
serves it with each plugin switched off and alone to show what each one adds, costs or breaks.

```mermaid
flowchart LR
    recon["<b>Reconnaissance</b><br/><small>read model spec, hardware config, workload, crit guides and docs</small>"] --> limits["<b>Evaluation</b><br/><small>measure GPU<br/>limits per KPI</small>"]
    limits --> build
    subgraph loop ["Candidate loop"]
        direction LR
        build["<b>Build candidate</b><br/><small>Core foundation<br/>plus Inference plugins</small>"] --> check["<b>Checks</b><br/><small>crit smoke,<br/>ablation per plugin</small>"]
        check --> measure["<b>Evaluation</b><br/><small>scores vs limits,<br/>quality gates</small>"]
        measure --> decide{"<b>Decision<br/>algorithm</b><br/><small>prioritize biggest<br/>gap first</small>"}
        decide -- "decision:<br/>new candidate needed" --> build
    end
    decide -- "decision:<br/>exit condition met" --> final["<b>Final candidate</b><br/><small>sealed and served<br/>by crit serve</small>"]
```

> [!NOTE]
> Every step is recorded through the [CLI](https://github.com/crit-labs/crit/blob/main/cli/README.md): each candidate freezes its source by hash,
> each measurement points at that exact package, and the run's cost is counted from the agent's own
> transcripts ([run records](https://github.com/crit-labs/crit/blob/main/docs/RUN_RECORDS.md)).

A finished engine can take on more models later, each built the same way: [one engine, many models](#one-engine-many-models).

---

<details>
<summary><strong>📗 Inference</strong> → <a href="inference/README.md">Full guide</a></summary>

<br />

**Inference is the engine itself: a core every engine runs on, and a curated collection of high-performance
techniques built into it.**

**[Core](https://github.com/crit-labs/crit/blob/main/inference/core/README.md) is the plumbing every engine needs,
distilled by studying multiple inference engines.** We took apart how each engine handles requests, memory, text and
model files, kept the base features they all rebuild, and turned them into one native SDK. Your engine keeps what
makes it fast: the model, its kernels, its layouts and its execution strategy.

| Part | What it does |
| --- | --- |
| [Runtime](https://github.com/crit-labs/crit/blob/main/inference/core/src/runtime/README.md) | Admits, schedules, cancels and retires requests, and publishes their output |
| [Engine ABI](https://github.com/crit-labs/crit/blob/main/inference/core/src/runtime/README.md#engine-abi) | Core's engine C ABI, which `crit_core_steps` exports for the engines Core's loader assembles |
| [Memory](https://github.com/crit-labs/crit/blob/main/inference/core/src/memory/README.md) | Resource budgets and reservations |
| [Text](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_core/text/README.md) | Tokenizer and chat template loading, stop strings and streamed reply text |
| [Sampling](https://github.com/crit-labs/crit/blob/main/inference/core/src/sampling/README.md) | The seeded draw and the sampling rules every sampler follows |
| [Model files](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_core/model/README.md) | Safetensors and GGUF checkpoints, `config.json`, generation defaults and stop tokens |
| [Files](https://github.com/crit-labs/crit/blob/main/inference/core/src/io/README.md) | Strict JSON, read-only, chunked and mapped file reads |
| [Structured output](https://github.com/crit-labs/crit/blob/main/inference/core/src/constraints/README.md) | Token masks for choices, JSON schemas and grammars |
| [CUDA backend](https://github.com/crit-labs/crit/blob/main/inference/core/src/backends/cuda/README.md) | The launcher of an engine's captured decode rounds |
| [Contracts](https://github.com/crit-labs/crit/blob/main/inference/core/contracts/README.md) | Who owns what between Core and your engine |
| [Plugins](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md) | Slots and their interfaces, plugin manifests and the checked assembly an engine built from plugins loads with |

Try the [plugin engine walkthrough](https://github.com/crit-labs/crit/blob/main/inference/starters/plugin-engine/README.md).

**[Techniques](https://github.com/crit-labs/crit/blob/main/inference/README.md) are the strategies that make engines
fast.** We studied bespoke inference engines and turned every strategy that holds beyond one model or GPU into an
entry. Your agent picks the entries that match its engine's bottleneck and builds them into the engine on Core, each
in its slot as a plugin.

**Examples**:

| Bottleneck | Example entries |
| --- | --- |
| One token per pass | [Speculative decoding](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/mtp-decode/README.md), [draft trees](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/draft-trees/README.md), [device-side rounds](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/device-speculative-round/README.md), [EAGLE-3 and DFlash drafters](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/hidden-state-drafters/README.md), [self-drafting SoloSpec adapters](https://github.com/crit-labs/crit/blob/main/models/techniques/drafters/solospec-drafter/README.md) |
| Weight bytes per pass | [Quantized projections](https://github.com/crit-labs/crit/blob/main/inference/techniques/projections/quantized-projections/README.md), on crit's GEMM and GEMV [kernels](https://github.com/crit-labs/crit/blob/main/kernels/README.md) |
| Long context | [Attention state](https://github.com/crit-labs/crit/blob/main/inference/techniques/attention/attention-state/README.md), [prefix checkpoints](https://github.com/crit-labs/crit/blob/main/inference/techniques/memory/checkpoint-storage/README.md), [prompt-step budgets](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_plugins/steps.py) |
| Model larger than VRAM | Recon names the placement scenario. Sparse models: [expert-offload](https://github.com/crit-labs/crit/blob/main/inference/techniques/experts/expert-offload/README.md), which keeps the routed experts in host memory or a file, the ones routed last in a cache on the device, and has misses [computed on the CPU](https://github.com/crit-labs/crit/blob/main/inference/techniques/experts/host-expert-arithmetic/README.md) or copied over the link, whichever is measured sooner, with the checkpoint's drafter from the first candidate; dense models: [dense layer offload](https://github.com/crit-labs/crit/blob/main/inference/techniques/memory/dense-layer-offload/README.md) |
| Embedding and n-gram tables | [Lookup table rows](https://github.com/crit-labs/crit/blob/main/inference/techniques/memory/lookup-table-rows/README.md): rows read on demand from disk, no read-ahead |
| Hybrid recurrent layers | [Recurrent state recovery](https://github.com/crit-labs/crit/blob/main/inference/techniques/recurrence/recurrent-state-recovery/README.md), [DeltaProduct's Householder recurrence](https://github.com/crit-labs/crit/blob/main/inference/techniques/recurrence/householder-recurrence/README.md) |

All entries are in the [full guide](https://github.com/crit-labs/crit/blob/main/inference/README.md), or run `crit inference search <query>`.

**Every entry has the same layout:**

| Part | What it holds |
| --- | --- |
| `README.md` | When to use it, how it works, a worked example, how to adapt it, its costs and how to validate it |
| `code/` | Real implementation code, C++, CUDA or Python, with runnable examples |
| `entry.json` | When to use and avoid it, what the code provides, what the engine must supply and what it must preserve |
| `plugin.json`, `plugin.py`, `tests/` | For an entry that fills an engine slot: the entry as a [plugin](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md), a host reference with tests against the slot's plain plugin, which `crit plugins add` copies into an engine |

**What gets in: [contribution criteria](https://github.com/crit-labs/crit/blob/main/docs/CONTRIBUTION_CRITERIA.md)**

| Criterion | Means |
| --- | --- |
| Shown value | A measured gain, a reproduced and fixed bug, or a capability engines had to rebuild themselves |
| No overfitting | Nothing in it is true only for the model or GPU where it was found |
| Broad use | Dense, MoE, hybrid and multimodal models and other GPUs and backends use it unchanged or are unaffected |

</details>

---

<details>
<summary><strong>📕 Kernels</strong> → <a href="kernels/README.md">Full guide</a></summary>

<br />

**`crit` ships its own GPU kernels, built and tuned on your machine for your GPU and model.**

`crit`'s kernels cover the operations that decide an engine's speed: projections, attention, recurrent scans, experts,
norms and sampling. Each one is a template built from a shared kernel core; `crit kernels sweep` tunes its knobs on the
model's own shapes, checks every configuration against an FP64 reference and times it against the best library.
Nothing is downloaded or shipped prebuilt. Wherever one of these kernels covers an operation, your agent uses it.

| Family | Kernels |
| --- | --- |
| Projections | [decode-gemv](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/decode-gemv/README.md), [mma-rows](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/mma-rows/README.md), [pinned-gemm](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/pinned-gemm/README.md), [fixed-tile-gemm](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/fixed-tile-gemm/README.md), [fp8-block-rows](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/fp8-block-rows/README.md), [gguf-rows](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/gguf-rows/README.md), [exl3-rows](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/exl3-rows/README.md) |
| Attention | [paged-kv-attention](https://github.com/crit-labs/crit/blob/main/kernels/techniques/attention/paged-kv-attention/README.md), [latent-attention](https://github.com/crit-labs/crit/blob/main/kernels/techniques/attention/latent-attention/README.md), [sparse-indexer](https://github.com/crit-labs/crit/blob/main/kernels/techniques/attention/sparse-indexer/README.md) |
| Recurrence | [recurrent-scans](https://github.com/crit-labs/crit/blob/main/kernels/techniques/recurrence/recurrent-scans/README.md) |
| Experts | [grouped-experts](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/grouped-experts/README.md), [int-block-experts](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/int-block-experts/README.md), [topk-routing](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/topk-routing/README.md), [expert-directory](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/expert-directory/README.md), [cpu-routes](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/cpu-routes/README.md) |
| Norms | [fused-norms](https://github.com/crit-labs/crit/blob/main/kernels/techniques/norms/fused-norms/README.md), [row-ops](https://github.com/crit-labs/crit/blob/main/kernels/techniques/norms/row-ops/README.md) |
| Sampling | [token-sampling](https://github.com/crit-labs/crit/blob/main/kernels/techniques/sampling/token-sampling/README.md) |

**Every kernel has the same layout:**

| Part | What it holds |
| --- | --- |
| `kernel.json` | Operations, sources, GPU architectures, structures, knobs and the library yardstick |
| `bench.py` | The sweep's shapes, inputs, reference check and timing |
| `torch-ext/`, `<id>_cuda/` | The kernel's Triton and CUDA source, built from [the kernel core](https://github.com/crit-labs/crit/blob/main/kernels/core/README.md) |
| `tests/`, `README.md` | Tests against the FP64 reference; design, measured speed against the yardstick, what is left |

**If no `crit` kernel covers an operation, your agent takes it from one of these libraries:**

| Library | Covers |
| --- | --- |
| [Hugging Face Kernel Hub](https://huggingface.co/kernels) | Community kernels for attention, GEMMs, activations, normalization, MoE and more, built per framework version and backend (CUDA, ROCm, Metal, XPU, CPU) |
| [cuBLASLt](https://docs.nvidia.com/cuda/cublas/#using-the-cublaslt-api) | GEMMs in BF16/FP16, FP8 (per-tensor and per-row scales), block-scaled NVFP4 and MXFP8 on the GPUs that have them; epilogues |
| [CUTLASS](https://github.com/NVIDIA/cutlass) | GEMM and convolution templates for layouts and fusions cuBLASLt does not take, grouped GEMMs, mixed-input GEMMs |
| [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/) | Fused attention (SDPA), normalization |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Prompt and decode attention, paged KV, sliding windows, softcap |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Paged and ragged attention, FP8 KV, MLA, cascade attention, top-k / top-p / min-p sampling, some GEMMs |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Chunked prefill and recurrent decode for gated delta, Mamba-style, RWKV and other linear attention |
| [Marlin](https://github.com/IST-DASLab/marlin) | Mixed-input GEMMs: 4-bit weights (GPTQ-style groups) against 16-bit activations |
| [ggml](https://github.com/ggml-org/ggml) | GGUF block formats (Q4_0 .. Q8_0, K-quants, IQ) on CUDA, Metal, Vulkan, ROCm and CPU |
| [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS), oneDNN | CPU GEMMs and fused CPU operators |
| [Composable Kernel](https://github.com/ROCm/composable_kernel), [hipBLASLt](https://github.com/ROCm/hipBLASLt) | GEMMs and attention on AMD GPUs |
| [MLX](https://github.com/ml-explore/mlx), Metal Performance Shaders | GEMMs, attention and quantized matmuls on Apple GPUs |

**If no library fits either, your agent builds the kernel itself** in the
[kernel workbench](https://github.com/crit-labs/crit/blob/main/kernels/README.md#write-or-adapt-a-kernel-the-workbench):
`crit kernels new` scaffolds a folder with the checkpoint's own shapes, an FP64 reference and a library yardstick,
and `crit eval workbench check`, `bench` and `profile` check it, time it and break it down. A kernel that holds
beyond one model and GPU is a welcome contribution as a `crit` kernel.

</details>

---

<details>
<summary><strong>📘 Models</strong> → <a href="models/README.md">Full guide</a></summary>

<br />

**An engine's model plugin is composed from tested parts, and built once per architecture.**

A model plugin fills the engine's `model` slot: what one architecture computes, on the serving contracts every
engine keeps (exact rows, prompt spans within the cancel grace, captured rounds and prompt chunks, the prompt cache).
`crit` ships finished model plugins; `crit models inspect MODEL` names the one that serves a checkpoint and
`crit plugins add` puts it into the engine. For an architecture none serves, your agent builds one from the model
techniques: a layout that names the technique of each layer kind, and a class only for a layer part none computes.
It is checked on a tiny random checkpoint against the architecture's reference (`crit models tiny`,
`crit models diff`) and kept with `crit models cache add`, so the next engine for it takes it by its id.

| Finished model plugin | Model types |
| --- | --- |
| [llama-qwen3-model](https://github.com/crit-labs/crit/blob/main/models/cache/llama-qwen3-model/README.md) | Llama, Qwen2, Qwen3 and their mixtures of experts |
| [qwen3-5-model](https://github.com/crit-labs/crit/blob/main/models/cache/qwen3-5-model/README.md) | Qwen3-Next, Qwen3.5 dense and MoE (Qwen3.8-27B) |
| [qwen4-exp-model](https://github.com/crit-labs/crit/blob/main/models/cache/qwen4-exp-model/README.md) | Qwen4-Exp and Qwen4-MoE (Qwen3.8-Flash-Next, Qwen4-35B-A3B) |
| [deepseek-v3-model](https://github.com/crit-labs/crit/blob/main/models/cache/deepseek-v3-model/README.md) | DeepSeek V3 |
| [gemma4-model](https://github.com/crit-labs/crit/blob/main/models/cache/gemma4-model/README.md) | Gemma 4 |
| [diffusion-gemma-model](https://github.com/crit-labs/crit/blob/main/models/cache/diffusion-gemma-model/README.md) | DiffusionGemma (text; replies denoised a canvas at a time) |
| [inkling2-loop-model](https://github.com/crit-labs/crit/blob/main/models/cache/inkling2-loop-model/README.md) | Inkling 2 loop |
| [nanbeige-model](https://github.com/crit-labs/crit/blob/main/models/cache/nanbeige-model/README.md) | Nanbeige 4.2 (looped) |
| [ouro-model](https://github.com/crit-labs/crit/blob/main/models/cache/ouro-model/README.md) | Ouro (looped) |
| [iquest-loopcoder-model](https://github.com/crit-labs/crit/blob/main/models/cache/iquest-loopcoder-model/README.md) | IQuest-Coder Loop |
| [glm5-4-model](https://github.com/crit-labs/crit/blob/main/models/cache/glm5-4-model/README.md) | GLM-5.4 (looped, its text path) |
| [dory-model](https://github.com/crit-labs/crit/blob/main/models/cache/dory-model/README.md) | Dory 1.0 (looped) |
| [muse-glimmer-model](https://github.com/crit-labs/crit/blob/main/models/cache/muse-glimmer-model/README.md) | Muse Glimmer (Muse Glimmer 1.5 30B) |
| [nemotron-h-model](https://github.com/crit-labs/crit/blob/main/models/cache/nemotron-h-model/README.md) | Nemotron-H (Nemotron 3.5 Super VL, its text path) |
| [nemochonk-model](https://github.com/crit-labs/crit/blob/main/models/cache/nemochonk-model/README.md) | NemoChonk (NemoChonk-Nano-95B-A7B) |
| [glm5-next-model](https://github.com/crit-labs/crit/blob/main/models/cache/glm5-next-model/README.md) | GLM-5 Next (GLM-5.3-Flash) |

| Layer | What it holds |
| --- | --- |
| [Models core](https://github.com/crit-labs/crit/blob/main/models/core/README.md) | `model-template`, which every model plugin extends: the step model, the serving contracts, the layout format and the checkpoint readers; and `crit-models`, a decoder's mechanisms as its config.json states them |
| [Model techniques](https://github.com/crit-labs/crit/blob/main/models/techniques/README.md) | Attention kinds, recurrences, FFNs and experts, rows added into the residual, residual schemes, each with what it reads |
| [Cache](https://github.com/crit-labs/crit/blob/main/models/cache/README.md) | The finished model plugins, each with its manifest, layout and tests against the reference |

</details>

---

<details>
<summary><strong>📚 Eval</strong> → <a href="https://github.com/crit-labs/crit-eval">Full guide</a></summary>

<br />

[`crit-eval`](https://github.com/crit-labs/crit-eval) is a speed and quality measurement tool to compare inference engines honestly.

**There is no shared way to measure a bespoke inference engine.**
> Different bespoke inference engines report vastly different types of numbers. An honest comparison requires
> downloading and running the engines yourself. `crit-eval` finally makes apples-to-apples comparison possible.

**Physics-based evaluation lets you see what performance is left on the table.**
> `crit-eval` measures your GPU's memory bandwidth and matrix-multiply rates and turns them into a limit for each
> score. Its evaluation report can tell your coding agent how much performance can still be squeezed out of your
> inference engine.

**Speed that can't hide a quality loss.**
> Many inference engines push decode and prefill speed with no regard for quality. `crit-eval` treats quality
> as a first-class KPI. It measures not only inference speed but also quality regressions.

**A hardware report rounds out the evaluation.**
> The same model on the same inference engine but on two different machines can also lead to different inference
> speeds, even if the GPU is the same. We make this transparent by also reporting the runner's hardware configuration.

</details>

---

<details>
<summary><strong>🔌 API</strong> → <a href="api/README.md">Overview</a> · <a href="docs/SERVING.md">Full guide</a></summary>

<br />

`crit serve` loads a run's sealed candidate or an engine's route, keeps it resident and answers OpenAI-compatible
chat requests, including streaming, tool calls, stop strings and structured output. An engine of
[several models](#one-engine-many-models) picks the route by the request's `model`. The same engine
also speaks the [Anthropic Messages, OpenAI Responses and `/api/chat` APIs](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#other-api-dialects),
so Claude Code, Codex and local chat UIs need only a base URL, and `GET /metrics` serves
[Prometheus metrics](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#metrics). Eval measures every candidate through this same
server, so the numbers you read are the numbers you get. Engines implement the
[Core's resident adapter](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#cores-resident-adapter).

</details>

---

<details>
<summary><strong>📓 CLI</strong> → <a href="cli/README.md">Overview</a></summary>

<br />

One `crit` command drives everything: `crit run` keeps the run's records (plans, candidates,
measurements, ablations, selection, cost), `crit eval` runs the common suite, `crit smoke` checks a served
engine in minutes, `crit plugins` checks and tests an engine's plugins, and `crit serve` serves an engine.
`crit engine` adds models to an engine and keeps their plugins up to date, `crit fit` says what a checkpoint can reach
on your GPU before you build anything, and `crit runs` compares runs. `crit pull` installs a crit-hub engine, and
`crit bench` and `crit hub report` measure it on your machine and add the result to its card. `crit diff` and
`crit profile` show where an engine leaves its reference and where a token's time goes. `crit models`, `crit kernels`
and `crit inference` reach the other parts, and `crit core build` builds Core's runtime. Records are written only
through it, so each plan, candidate, Eval and seal is checked as it is recorded.

</details>

---

<details>
<summary><strong>🧩 MCP</strong> → <a href="mcp/README.md">Full guide</a></summary>

<br />

`crit mcp` offers `crit`'s command line to an agent as [MCP](https://modelcontextprotocol.io) tools, so an agent whose
harness speaks MCP (Claude Code, Codex, Cline and most others) drives a run through typed tools instead of shell
commands, and waits on builds and Eval through jobs the server owns. It runs on the official MCP Python SDK (`mcp`,
its `MCPServer`), which installs with `crit`.

```bash
claude mcp add crit -- crit mcp --root /path/to/runs
```

| Tool | What it does |
| --- | --- |
| `crit_run_*` | A run's records: next, create, plan, candidate, build, package, eval, serve, seal, ... |
| `crit_eval_*` | crit Eval: probe, prepare, reference, run, status, kernels, workbench, ab, ... |
| `crit_kernels_*` | List, build and sweep crit's kernels; scaffold a workbench |
| `crit_models_*` | Inspect a checkpoint, make tiny test checkpoints, diff and keep a model plugin |
| `crit_inference_*` | The Inference techniques |
| `crit_pull`, `crit_serve`, `crit_serve_status` | Install a crit-hub engine, serve it, check a running server |
| `crit_job_*`, `crit_jobs` | Wait on, read and stop the commands' jobs |

Every tool's inputs come from the command's own parser, and its annotations mark it read-only, destructive or
open-world, so a client can run the read-only ones without asking. See the [full guide](https://github.com/crit-labs/crit/blob/main/mcp/README.md) for hosts, jobs and
privacy.

</details>

---

## Miscellaneous

---

<details>
<summary><strong>🔭 crit-hub</strong> → <a href="https://github.com/crit-labs/crit-hub">Repository</a></summary>

<br />

[`crit-hub`](https://github.com/crit-labs/crit-hub) collects bespoke inference engines in one repository 
to make discovery super easy. Each engine pins its runnable source, the exact checkpoint it was built on, what 
was measured, its known limits and a link to the repository of whoever contributed it. 
Use them as jump-off point for further optimization.

`crit pull OWNER/NAME` installs one: it checks the card's requirements against your GPU and CUDA,
fetches the source at its pinned commit, builds it, fetches and checks the checkpoint, and then
`crit serve --engine OWNER/NAME` serves it ([Installed engines](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#installed-engines)).
An installed engine is an engine of routes like your own, so it can [take on more models](#one-engine-many-models).
`crit bench` measures it on your machine beside its card's numbers, and `crit hub report` adds your result to the
card for a pull request ([Benchmark your machine](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#benchmark-your-machine)).

</details>

---

<details>
<summary><strong>🚫 Limitations</strong></summary>

<br />

| Area | Current status |
| --- | --- |
| Multi-GPU setups | Core's device sets (peer access, copies, ordering, barrier), `crit eval probe --devices` and Eval's floors for weights split across GPUs are in; partitioning and collectives are the engine's. Tested on one GPU only, not end to end on two. |
| Windows | Native Windows and WSL2 both build, measure and serve engines; the choice is yours. Natively, kernels build with Visual Studio's C++ Build Tools and Triton comes from `triton-windows`. Kernel tracing (`crit run ... kernels`, `crit run ... profile`) needs Linux or WSL2. |
| macOS | Not yet tested. Current CI covers Windows and Linux. |
| AMD and Apple GPUs | No bundled ROCm or Metal backend. The current GPU backend uses CUDA. |
| Model formats | Hugging Face safetensors, PyTorch state dicts (`.bin`, `.pt`) and Optimum ONNX exports, unquantized or [quantized](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#other-weight-formats-and-quantization-schemes) as FP8, NVFP4, compressed-tensors int, AWQ, GPTQ, MLX, bitsandbytes or MatMulNBits, and [GGUF](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#gguf-models), a lone `.gguf` included: its config, tokenizer and chat template are derived from its metadata for the `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`, `deepseek4` and `qwen4exp` architectures (the config by the rules crit Eval gives Core) and byte-level BPE tokenizers (others need the base model's files beside it), and Eval's reference reads those architectures. A new format is one `ModelFormat` in `crit_core.model`. Core's C++ model library reads safetensors only; engines read a GGUF's tensors through `crit_core.model`'s offsets. |

</details>

---

## Documentation

[crit's documentation](https://github.com/crit-labs/crit/blob/main/docs/README.md) says how the parts fit together and where each guide is. The ones to
start with:

- [Agent instructions](https://github.com/crit-labs/crit/blob/main/AGENTS.md): how an agent builds an engine, step by step.
- [Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md): how to run an engine and connect a client.
- [Plugins](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md): what an engine is made of.
- [Changelog](https://github.com/crit-labs/crit/blob/main/CHANGELOG.md): what changed in each release.
