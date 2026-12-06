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
> In our latest case study, a coding agent built an engine for Qwen4-35B-A3B on one RTX 5090 that reaches 351.7 tok/s
> sampled decode and 9,326 tok/s prefill with 200,000 tokens of context, every Eval gate passing.

---

## Quick start

Give one of these prompts to your coding agent and specify your target LLM or target engine:
```bash
Use github.com/crit-labs/crit to build an optimized inference engine for <huggingface_url>.
```

```bash
Use github.com/crit-labs/crit to optimize my own inference engine in <engine_reference>.
```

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

## Case Studies

> [!NOTE]
> The engines of these case studies are plugin packages built with `crit`'s plugin architecture, on `crit`'s main after
> 0.18.0, and are on [`crit-hub`](https://github.com/crit-labs/crit-hub) as
> [`crit-labs/mtp5-nvfp4-drafts`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/mtp5-nvfp4-drafts),
> [`crit-labs/mtp3-exact-prompt-rows`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/mtp3-exact-prompt-rows),
> [`crit-labs/block-drafter-fp4-experts`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/block-drafter-fp4-experts),
> [`crit-labs/ranked-expert-cache-mtp3`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/ranked-expert-cache-mtp3) and
> [`crit-labs/cpu-split-keep12`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs/cpu-split-keep12). The Qwen4-35B-A3B
> engine is not on `crit-hub` yet.

We gave `Claude Opus 5.5` a target LLM along with the `crit` repository and let it cook autonomously.

| What it shows | Evidence |
| --- | --- |
| **Fast engines** | Qwen3.8-27B on one RTX 5090: 199.5 tok/s sampled decode and 7,552 tok/s prefill with 200,000 tokens of context, +20% decode and +26% prefill over its first Eval-measured candidate |
| **Quality is your call** | The same model built once per quality mode: `speed` prefills 3.2x faster and decodes 13% faster, `preserve` drifts a fifth as far from the checkpoint (mean KL divergence 0.018 against 0.087) |
| **Hours, not weeks** | 5h 28m of active development and five candidates from the run's first command to the selected engine, $34 at API list prices |
| **New architectures** | crit had no model plugin for Qwen3.8's hybrid gated-delta layout; each agent wrote its own and ran it on crit's library plugins. Inkling-2-Mini's looped mixture-of-experts decoder went further: its model plugin, model techniques and kernels were built into crit's library first, for any model that has them |
| **Every step is evidence** | Each candidate is sealed with its exact source and its Eval result, so the tables below are a record, not a recollection |
| **Honest about what is left** | Decode runs at 65% of the ceiling Eval measures for it, prefill at 43%; Eval reports each gap next to the score |
| **Larger than VRAM** | Qwen3.8-Flash-Next's 117 GB checkpoint on the 32 GB GPU: 108.3 tok/s sampled decode at 200,000 tokens, its 65 GB of routed experts in host memory behind a device cache, from crit's library as released |
| **A holdout** | Nemotron 3.5 Super VL 120B, an architecture crit had never seen (Mamba-2, relu² latent experts): the agent wrote its model plugin and kernel support into crit's library and reached 43.0 tok/s sampled decode at 200,000 tokens, certified |
| **Fits VRAM, built for speed** | Qwen4-35B-A3B NVFP4, a new checkpoint of a layout crit already composed: the agent retargeted the library's model plugin in about 20 minutes and spent the run on speed, reaching 351.7 tok/s sampled decode and 9,326 tok/s prefill at 200,000 tokens, certified |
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

`mtp5-nvfp4-drafts`
runs Qwen3.8-27B in its stored NVFP4 and FP8 weights on one RTX 5090 with 200,000 tokens of context, in the
`speed` quality mode: the engine may trade drift from the checkpoint for speed within a budget that only keeps
out a broken engine. One coding agent built it from `crit` and `crit-eval` alone, as a plugin package: `crit`'s
library plugins for the projections (the stored 4-bit and 8-bit weights on `crit`'s prompt GEMM and decode GEMV
kernels), FP8 attention pages, the gated-delta recurrence, fused norms and token sampling, plus a model plugin it
wrote for the checkpoint's architecture, which `crit`'s library did not have. Each round drafts 5 tokens with the
model's own MTP layer inside Core's captured rounds, from NVFP4 copies of that layer and of the output head that
only the drafter reads; the verify pass keeps the stored weights and samples with rejection sampling on the
GPU, so sampled requests draft too. Prompts run the gated-delta layers as chunked tensor-core scans.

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

Each rung's first candidate seals its source and code; a draft that fails a check is fixed as a new candidate of
the same rung, so the run sealed nine candidates on five rungs. Candidate 1 had no Eval, which the first rung
skips. The last three columns are running totals from the run's first command to each rung's last seal, and for
candidate 5 to the run's stop, so its row is the whole run. Development time counts only the time the build was
active: the agent working, or a job it started running while its session was up. The session went offline twice
overnight, from 02:32 to 05:18 and from 06:24 to 07:39 UTC, and those 4h 01m are left out, so the 9h 28m from the
first command to the stop count as 5h 28m. (Kernel sweeps the agent started before the first stretch kept running
in it, but nobody was there to use them, and their tuning later measured neutral.) Candidate 2 was sealed after
the first stretch; its Eval had finished at 1h 50m. Agent tokens and API equivalent count the agent's messages in
that span, from its Claude Code session transcript (`crit run cost`): Claude Opus 5.5 for every message, priced at
Anthropic's API list prices ($4/MTok input, $20/MTok output, $8/MTok 1-hour cache writes, $0.20/MTok cache reads;
98% of the tokens are cache reads).

Measured with `crit-eval` (crit-eval-v0.6.0) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top-p 0.95, top-k 20), the geometric mean over Eval's speed cases; Eval decodes each
engine's own output.

- **Long context:** decode runs at 172 tok/s at 32K tokens and 110 tok/s at 200,000; a prompt that fills all
  200,000 tokens gets its first token after 100 s. On held-out prompts in 10 languages it decodes at 135 tok/s.
- **Quality:** the worst path uses 44% of the `speed` drift budget, and drafting never changes the output: greedy
  replies are token for token what plain greedy decoding produces.
- **Concurrency:** four clients together reach 250 tok/s. Each row runs its full 5-token draft chain, so that is
  less than the 325 tok/s of candidate 2, which drafted 3.
- **What is left:** a verify pass takes 42.9 ms against the 13.8 ms its weight reads need. The NVFP4 prompt GEMMs
  run at about 40% of the GPU's FP4 rate on every GEMM structure `crit` offers, and the long-context prompt reader
  takes 100 s at 200,000 tokens against a 26 s floor.

</details>

---

<details>
<summary><strong>📋 Quality modes comparison</strong></summary>

<br />

**Goal:** Show what each quality mode buys, on the same model, GPU and agent.
**Limit:** Five candidates per run.

`crit` judges an engine's quality in one of two modes, chosen per run: how much output drift from the
checkpoint you select the engine may trade for speed, whatever format that checkpoint is stored in.
`speed`, the default: the engine picks its precision (4-bit and 8-bit
activations, a lower-precision KV cache or head) within a budget that only keeps out a broken engine
(mean KLD 0.4), and output differences that part at near-ties are allowed. `preserve` holds the output
close to the checkpoint's, within a 5% drift budget (mean KLD 0.05), so the prompt's activations stay in 16 bits,
and a served reply must score exactly as the same text scored as a prompt. Both modes judge against the same
exact reference. We built Qwen3.8-27B on one RTX 5090 once in each mode, each from `crit` and `crit-eval` alone:
`mtp5-nvfp4-drafts` from the case study above, and `mtp3-exact-prompt-rows`, which drafts 3 tokens a round from
FP8 copies of the MTP layer's matrices and an NVFP4 copy of the output head, and runs prompt rows on the decode
kernels' 16-bit arithmetic so that a prompt's tokens score exactly as the same tokens decoded.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-quality-modes.svg" width="720" alt="Sampled decode and prefill of both runs' Eval-measured candidates over active development time: decode ends at 199.5 tok/s in speed and 177.2 in preserve; prefill at 7,552 tok/s in speed and 2,371 in preserve" />
</p>

| | `speed` | `preserve` |
| --- | ---: | ---: |
| Sampled decode | **199.5 tok/s** | 177.2 tok/s |
| Prefill | **7,552 tok/s** | 2,371 tok/s |
| TTFT | **204 ms** | 423 ms |
| Decode at 200,000 tokens of context | 110 tok/s | **114 tok/s** |
| Four clients together | 250 tok/s | **310 tok/s** |
| Perplexity vs reference | +0.8% | **+0.6%** |
| Mean KL divergence, worst path | 0.087 | **0.018** |
| Share of its mode's drift budget | 44% | 37% |
| Development time, five candidates | 5h 28m | **3h 44m** |
| API equivalent | $33.98 | **$29.99** |

- **Prefill is where the modes split.** A long prompt is compute-bound. `speed` feeds 4-bit activations to the
  GPU's 4-bit tensor cores, as the checkpoint declares; `preserve` must sum a prompt row exactly like a decode row,
  so its prompts run on the decode kernels' 16-bit arithmetic. Eval prices each mode's ceiling accordingly:
  `speed` reaches 43% of its 17,577 tok/s, `preserve` 47% of the 5,018 tok/s that arithmetic allows.
- **Decode is close.** A decode pass reads every weight once, and both engines read the same stored 4-bit and
  8-bit weights. `speed` is 13% faster because it drafts 5 tokens a round from NVFP4 copies; `preserve` measured
  widths 2, 4 and 5 and kept 3. At 200,000 tokens and with four clients, `preserve`'s shorter chains come out ahead.
- **Quality follows the mode.** Both stay within 1% of the checkpoint's perplexity, but `preserve` drifts a fifth
  as far by KL divergence, and its served replies score exactly as the same text scored as a prompt.
- **Both runs were honest about failures.** `preserve`'s candidate 2 was sealed not qualified because its model
  plugin's own test lacked an MTP layer, and candidate 3 left no device memory after the long-context curve, as did
  `speed`'s candidate 4. Each fix became the next candidate.

Pick `preserve` when answers must stay close to the checkpoint you selected; keep `speed`, the
default, when speed matters more, as with agents that send long prompts.

| `preserve` candidate | What changed | Sampled decode | Prefill | TTFT | Dev time, cumulative | Agent tokens, cumulative | API equivalent, cumulative |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Working engine: its own model plugin on crit's library plugins, the stored 4-bit and 8-bit weights with 16-bit activations, Core's captured rounds, no drafting (about 67 tok/s in process) | – | – | – | 0h 30m | 40.3M | $12.84 |
| 2 | Drafts 3 tokens a round with the model's MTP layer, from FP8 copies of its matrices (sealed not qualified: the model plugin's own test lacked an MTP layer) | 163 tok/s | 2,226 tok/s | 521 ms | 1h 08m | 55.2M | $16.55 |
| 3 | Captured prompt chunks, kernel tuning for the engine's shapes, neutral plugins pruned, the test fixed (missed the resources gate: no device memory left after the long-context curve) | 174 tok/s | 2,363 tok/s | 425 ms | 2h 44m | 86.0M | $24.27 |
| 4 | An NVFP4 copy of the output head for drafting, in 8 row slices; cached memory released after long prompts | 178 tok/s | 2,370 tok/s | 497 ms | 3h 03m | 94.0M | $26.23 |
| **5** | **FP8 KV pages for the MTP layer; certified, every gate passed** | **177 tok/s** | **2,371 tok/s** | **423 ms** | **3h 44m** | **108.3M** | **$29.99** |

Measured like the case study above. The `preserve` run had no idle stretch: every pause of more than a few minutes
in its transcript ended with a job it had started, so its 3h 44m is the whole run from first command to stop.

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

`block-drafter-fp4-experts`
runs Inkling-2-Mini, a 26.4B-parameter mixture-of-experts model with 3.4B active per token, on one RTX 5090 with
200,000 tokens of context, in the `speed` quality mode, from the vendor's own checkpoint: NVFP4 experts on most
layers, MXFP8 experts on the last four, the rest in 16 bits. Its decoder is unlike the ones above: the middle 12 of
its 24 layers run three times with the same weights, each pass with its own KV and convolution windows and taking
messages from the pass before, so a token visits 48 layer applications; attention residuals join blocks of layers;
sliding-window (1,024 tokens) and full layers of relative attention add a bias each token computes for the positions
just behind it, with learned per-token sinks; 128 experts are routed top-8 by sigmoid scores, with a SwiGLU that caps
its gate; a block drafter stored beside the checkpoint fills 8 drafts in one pass of 3 bidirectional layers; and it reasons before it answers, at a thinking effort its template sets, and writes tool calls in a syntax of its own.

When the work started, crit had none of this. The same agent first built it into crit's library, each piece for any
model that has it rather than for this one, and all of it is on crit's main: the finished model plugin
`inkling2-loop-model` over crit's model core, with the model techniques `relative-attention` (mixer),
`block-attention` (residual) and `block-drafter` (drafter); in `grouped-experts`, the capped SwiGLU, MXFP8 expert
bundles, and NVFP4 experts on the FP4 tensor cores at each route's own row scale (`fp4-row`), since the checkpoint
stores no input scales, through a block tile that stages weights in shared memory (`fp4-tile`); the distance bias in
`paged-kv-attention`'s CUDA prompt chunk; captured prompt chunks for an engine with a block drafter, whose sliding-window
layers keep only their window in a ring; a model plugin's own tool-call and reasoning syntax, and a thinking budget
that holds for the whole reply. crit-eval's reference learned to score a forward that runs its layers more than once,
and its retrieval check judges a reasoning model's answer apart from its reasoning (protocol `crit-eval-v0.8.1`). Each
piece is engine-tested on a small random checkpoint of the architecture against the reference implementation.

The engine itself is a plugin package on crit's library plugins with that model plugin: every weight on the device,
the trunk and output head re-encoded to FP8 at load, as `speed` allows, FP8 KV pages, the experts on the FP4 tensor
cores for prompt rows, and the block drafter inside Core's captured rounds, drafting up to 7 tokens a round at
widths chosen by acceptance rate. Prompts run in 1,536-token chunks through captured buckets, short enough that a
step at 200,000 tokens of depth ends inside the one-second cancel grace, and attention's prompt rows take the decode
reader, which keeps a prompt row's bits whatever the prompt's length. Drafting never changes the output: drafted
greedy replies match plain greedy decoding token for token.

| Candidate | What changed | Sampled decode | Prefill | TTFT | Gates |
| --- | --- | ---: | ---: | ---: | --- |
| 1 to 11 | Device memory at 200,000 tokens, the causal check, a long-text score, prompt steps under the cancel grace | | | | serve check |
| 12 | The model's tool-call syntax | 204.0 | 9,357 | 129 | retrieval, lower context fail |
| 15 | Reasoning apart from the answer, retrieval with a reasoning budget | 199.1 | 9,154 | 132 | retrieval at 32K and 200K fails |
| 19 | 1,536-token prompt chunks, a thinking budget that holds for the whole reply | 198.6 | 8,269 | 135 | all pass |
| rebuilt | Candidate 19 built again from `crit` and `crit-eval` main | 196.7 | 8,036 | 141 | all pass |

The work took 1.5 days of development, the architecture's support in crit and the engine run of 19 candidates
together, waits on decisions left out. It was steered interactively rather than run autonomously: the toolkit fixes
it needed went into crit as general changes between candidates, so its development time is reported in days and its
agent tokens are not counted. The engine runs on a `speed` drift budget its owner approved for this model
(perplexity ratio 1.6, KL p99 5.5, against the mode's 1.4 and 4.0), which makes it an open-track result: one
looped set of layers carries every rounding difference three times.

Measured with `crit-eval` (`crit-eval-v0.8.1`) at 200,000 tokens of context. Decode is sampled at the model's
own settings (temperature 1.0, its `generation_config.json`), the geometric mean over Eval's speed cases; Eval decodes each engine's own
output.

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

**Goal:** Serve a mixture-of-experts checkpoint almost four times larger than the GPU's memory, fast, with crit as released.
**Limit:** A fixed candidate budget of five, crit's own defaults for every term but the quality mode.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

13h 7m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

108.3 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

1,487 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

1.56 s</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+9.5%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.18</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

`ranked-expert-cache-mtp3`
runs Qwen3.8-Flash-Next on one 32 GB RTX 5090 with 200,000 tokens of context, in the `speed` quality mode, from
NVIDIA's FP4-Local checkpoint: 117 GB on disk, with 512 routed experts of which 10 a token in NVFP4, MXFP8 attention
and gated-delta projections, a 30 GB NVFP4 n-gram table and an MTP layer. Its 48 layers mix gated-delta and sparse
attention, over gated residual streams.

The agent started from crit 0.23.0 and added no model support: the model plugin `qwen4-exp-model` and every other
plugin come from crit's library. The 65 GB of routed experts live in host memory behind an elastic device cache of
about 8,200 slots (`expert-offload`, ranked policy), started from a residency profile it recorded on a corpus it
wrote for the run, with misses copied over the PCIe link by a fill kernel on 128 blocks. The n-gram and embedding
tables are read as file rows off the device. The checkpoint's MTP layer drafts three tokens a round inside Core's
captured rounds, with rejection sampling on the device, and prompts run in 2,048-token chunks layer by layer.

Two findings shaped it. On the whole checkpoint, the library's default prompt rows drifted 0.60 nats from decode over
48 layers, which crit smoke caught; an ablation traced it to the projections' prompt GEMMs summing in another order
than their decode kernels, and the engine runs those prompt rows on the decode tile. Keeping fewer of each token's
routes was the largest decode lever, and it spends the quality budget: 6 of 10 routes use 62% of it.

| Candidate | What changed | Sampled decode | Prefill | TTFT | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | Experts in host memory behind the device cache, tables as file rows, MTP drafts | | | | serve check |
| 2 | The plugin round: fused norms, file-backed tables, elastic recurrent states | 64.7 | 819 | 2,684 | small |
| 3 | The ranked policy with a 128-block fill kernel, 2,048-token prompt chunks, kernel tuning | 80.4 | 1,481 | 1,846 | medium |
| 4 | 7 of 10 routes; only the projections' prompt rows on the decode tile | 96.8 | 1,636 | 1,545 | medium |
| 5 | 6 of 10 routes, the cache started from a residency profile | 108.3 | 1,487 | 1,556 | certified, all gates pass |

The run took 13h 7m from its first command to the selected engine, eleven sealed candidates for the five rungs
(rebuilds after fixes), $52 at API list prices. On the way it fixed three bugs in crit, each with a test: two in
library plugins, which the engine's own copies carry, so it runs on crit 0.23.0 as released, and one in a kernel's
sweep bench. Its result qualifies for the closed track: the mode's protocol budget, one engine load and the
checkpoint's own draft layer as the only drafter.

Measured with `crit-eval` (`crit-eval-v0.8.1`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95, top_k 20), the geometric mean over Eval's speed cases; Eval decodes each engine's own output.

- **Long context:** 91 tok/s decode at 32K and 70 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 78 s; held-out prompts in other languages and code decode at 73 tok/s
- **Quality:** the worst path (a 32,768-token text's prompt rows) uses 62% of the drift budget; drafted greedy replies match plain greedy decoding token for token
- **Concurrency:** 62 tok/s with one client, 77 tok/s with two, 83 tok/s with four: every client's rows add expert misses over the same link
- **What is left:** a model pass takes 25.7 ms against a 5.1 ms floor priced from host memory at a 91% cache hit rate; a freshly opened engine needs its first requests to settle (decode rises 18% to 103%); Eval projects +48% decode from a drafter whose later drafts hold their acceptance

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

`cpu-split-keep12`
runs Nemotron 3.5 Super VL 120B-A12B on one 32 GB RTX 5090 with 200,000 tokens of context, in the `speed` quality
mode, from NVIDIA's NVFP4 checkpoint (the text path). Its 88 layers are each a single block: 40 Mamba-2 layers, 40
latent mixture-of-experts layers with 512 ungated relu² experts of which 22 a token, and 8 attention layers without
positions, plus an MTP layer.

crit had none of it. The agent wrote the model plugin `nemotron-h-model` and put what any model can use into crit's
library, each piece with its tests: a linear rule in the recurrent-scans kernel and its pool rows, which runs
Mamba-2's state-space scan; ungated relu² experts in the grouped-experts kernels, expert-offload and the CPU tier; and
hybrids whose layers are a single block in `model-template`. Its model plugin is checked against transformers on tiny
Nemotron-H checkpoints in two spellings. The 61 GB of routed experts live in host memory behind an elastic device
cache, and a decode miss is computed on the CPU or copied over the PCIe link, the two splitting the misses.

The ablations decided the rest. The checkpoint's MTP drafter made decode 8% slower here, since every verify column
pays its own expert misses, so the engine decodes plain. Splitting misses between the CPU and the link paid 11.5%.
Keeping 12 of each token's 22 routes paid 51% at 32% of the drift budget; 8 routes decode faster still and fit the
budget, but fail crit smoke's decode-against-prefill check, so 12 is the floor. 1,024-token prompt spans paid 16%
prefill; 2,048-token spans paid more but failed the step-memory check.

| Candidate | What changed | Sampled decode | Prefill | TTFT | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | The new model plugin and library pieces, experts in host memory behind the device cache, MTP drafts | | | | serve check |
| 2 | The plugin round: the CPU tier for relu² misses, fused norms, elastic states | 26.0 | 1,774 | 2,577 | small |
| 3 | Plain decode, misses split between the CPU and the link | 29.4 | 1,770 | 2,520 | medium |
| 4 | 12 of 22 routes | 44.5 | 1,816 | 2,053 | medium |
| 5 | 1,024-token prompt spans | 43.0 | 2,109 | 1,990 | certified, all gates pass |

The run took 12h 48m from its first command to the selected engine, thirteen sealed candidates for the five rungs
(rebuilds after fixes), $69 at API list prices. Its result qualifies for the closed track: the mode's protocol
budget, one engine load and no drafter beyond the checkpoint's own.

Measured with `crit-eval` (`crit-eval-v0.9.0`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95), the geometric mean over Eval's speed cases; Eval decodes each engine's own output.

- **Long context:** 41 tok/s decode at 32K and 29 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 81 s; held-out prompts in other languages and code decode at 44 tok/s
- **Quality:** the worst path (a 32,768-token text's prompt rows) uses 32% of the drift budget
- **Concurrency:** 35 tok/s with one client, 37 tok/s with two, 35 tok/s with four: the CPU tier bounds every client's misses
- **What is left:** a model pass takes 22.2 ms against a 12.1 ms floor priced from host memory at an 81% cache hit rate, the misses' CPU and link time; prompts sweep their layers' experts over the PCIe 4.0 link, which the compute ceiling does not price

</details>

---

<details>
<summary><strong>📋 [Qwen architecture] MoE that fits VRAM, built for speed</strong></summary>

<br />

**Goal:** Take a mixture-of-experts checkpoint that fits the GPU as far toward the user's speed targets as the run gets.
**Limit:** A candidate budget of five, extended by the user twice with a decode target; crit's own defaults for every term but the quality mode.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

27h 26m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

351.7 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

9,326 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

235 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+18.5%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.47</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

The engine runs Qwen4-35B-A3B on one 32 GB RTX 5090 with 200,000 tokens of context, in the `speed` quality mode, from
RadixArk's NVFP4 checkpoint: 256 routed experts of which 8 a token in NVFP4 (W4A4), a 21.5 GB n-gram table and an MTP
layer. Its 40 layers are 30 gated delta-rule and 10 sparse indexed-attention layers over four gated residual streams.
Every weight fits on the device, so nothing is streamed from host memory and a decode round is bound by its kernels.

The name was new to crit, the blocks were not: the checkpoint's `qwen4_moe` is the layout crit has composed since
0.23.0 for Qwen3.8-Flash-Next. The agent started from crit 0.26.0, retargeted the library's `qwen4-exp-model` plugin
in about 20 minutes and matched transformers on a tiny checkpoint, then spent the run on speed. A preflight on a cut
checkpoint caught the MTP layer's BF16 experts beside the NVFP4 ones before the first full load.

Three findings shaped it. crit smoke failed the first candidate: its prompt rows differed from its decode rows, so
the engine runs exact prompt rows, which keeps the token-by-token delta-rule walk in prefill; a chunked form measured
10.4k to 11.2k tok/s on long prompts and failed the same check, so it was not shipped. The published DFlash 2
drafter accepted 1.6 to 2.7 tokens a round and was dropped, until a screen of tap readings showed why: a model with
four residual streams has no single row to tap, and the tapped layer's own mixed input gives 4.3 to 4.9 tokens a
round on code and math. And Eval's lower-context gate failed one candidate twice on a short prompt's first token,
which the agent traced to crit's recurrent-state pool mapping and unmapping 76 MB on every request; keeping the spare
unit backed took a 40-token prompt's first token from 127 to 91 ms.

| Candidate | What changed | Sampled decode | Prefill | TTFT | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 10 | The first budget's five rungs: the retargeted model plugin, exact prompt rows, fused norms, n-gram rows from host memory, MTP drafts of two, tuned kernels | 246 | 8,285 | 289 | certified, all gates pass |
| 11 | Fewer launches a round: joined projections, three engine kernels, a trimmed draft vocabulary, 16 sparse-attention partitions | 306 | 9,269 | 261 | certified; not selectable |
| 12 | A 200,000-id draft vocabulary, 64-row sparse prompt launches | 294 | 9,856 | 257 | certified, all gates pass |
| 13 | The published DFlash 2 drafter on the tapped layers' mixed input, draft widths chosen by rate | 345 | 8,824 | 266 | certified, all gates pass |
| 15 | The drafter's norms and convolutions as one launch each, the state pool's spare unit kept | 351.7 | 9,326 | 235 | certified, all gates pass |

The run took 27h 26m from its first command to the selected engine, the user's replies and one machine outage
included, fifteen sealed candidates, $82 at API list prices; its first budget ended after 9h 22m and $25 on candidate
10. Candidate 11 could not be selected: one plugin test it does not touch failed once under four test processes
sharing the GPU, and crit kept that failure on the candidate. The user's targets, 700 and then 500 tok/s decode and
10,000 tok/s prefill, were not reached on the suite.

Measured with `crit-eval` (`crit-eval-v0.9.1`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95, top_k 20), the geometric mean over Eval's speed cases; Eval decodes each engine's own output.

- **By case:** math and tool calls decode at 498 and 501 tok/s with 4.8 and 4.6 tokens accepted a round, chat and long summaries at 261 and 271 with 2.6; long prompts prefill at 8,500 to 10,300 tok/s, a short prompt reaches its first token in about 105 ms, most of it host launches
- **Long context:** 261 tok/s decode at 32K and 249 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 25 s; held-out prompts in other languages and code decode at 234 tok/s, where the MTP head of candidate 12 gave 265
- **Quality:** judged with the checkpoint's own W4A4 format as allowance, the worst path (a 4,096-token text's prompt rows) uses 61% of the drift budget; drafted greedy replies match plain greedy decoding token for token
- **Concurrency:** 296 tok/s with one client, 410 tok/s with two, 411 tok/s with four
- **What is left:** a model pass takes 7.7 ms against a 3.8 ms floor, and decode runs at 66% of the ceiling Eval measures for this drafter's acceptance, prefill at 39%; a traced round ran 2,825 kernels, and after the run crit's own kernels and plugins were reworked along that trace: on the crit release that followed, with rebuilt kernels, the same round, held at one draft width, is 15% to 17% shorter than before that work. The engine above was measured before it and has not been rebuilt, so its figures do not include it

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
| One token per pass | [Speculative decoding](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/mtp-decode/README.md), [draft trees](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/draft-trees/README.md), [device-side rounds](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/device-speculative-round/README.md), [EAGLE-3 and DFlash drafters](https://github.com/crit-labs/crit/blob/main/inference/techniques/speculation/hidden-state-drafters/README.md) |
| Weight bytes per pass | [Quantized projections](https://github.com/crit-labs/crit/blob/main/inference/techniques/projections/quantized-projections/README.md), on crit's GEMM and GEMV [kernels](https://github.com/crit-labs/crit/blob/main/kernels/README.md) |
| Long context | [Attention state](https://github.com/crit-labs/crit/blob/main/inference/techniques/attention/attention-state/README.md), [prefix checkpoints](https://github.com/crit-labs/crit/blob/main/inference/techniques/memory/checkpoint-storage/README.md), [prompt-step budgets](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_plugins/steps.py) |
| Model larger than VRAM | Recon names the placement scenario. Sparse models: a [device expert cache](https://github.com/crit-labs/crit/blob/main/inference/techniques/experts/device-expert-cache/README.md) with [expert residency](https://github.com/crit-labs/crit/blob/main/inference/techniques/experts/expert-residency/README.md) and the checkpoint's drafter from the first candidate, misses [computed on the CPU](https://github.com/crit-labs/crit/blob/main/inference/techniques/experts/host-expert-arithmetic/README.md) or copied by [measured dispatch](https://github.com/crit-labs/crit/blob/main/inference/techniques/experts/heterogeneous-expert-dispatch/README.md); dense models: [dense layer offload](https://github.com/crit-labs/crit/blob/main/inference/techniques/memory/dense-layer-offload/README.md) |
| Embedding and n-gram tables | [Lookup table rows](https://github.com/crit-labs/crit/blob/main/inference/techniques/memory/lookup-table-rows/README.md): rows read on demand from disk, no read-ahead |
| Hybrid recurrent layers | [Recurrent state recovery](https://github.com/crit-labs/crit/blob/main/inference/techniques/recurrence/recurrent-state-recovery/README.md) |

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

`crit`'s kernels cover the operations that decide an engine's speed: projections, attention, recurrent scans, experts
and norms. Each one is a template built from a shared kernel core; `crit kernels sweep` tunes its knobs on the
model's own shapes, checks every configuration against an FP64 reference and times it against the best library.
Nothing is downloaded or shipped prebuilt. Wherever one of these kernels covers an operation, your agent uses it.

| Family | Kernels |
| --- | --- |
| Projections | [decode-gemv](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/decode-gemv/README.md), [mma-rows](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/mma-rows/README.md), [pinned-gemm](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/pinned-gemm/README.md), [fixed-tile-gemm](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/fixed-tile-gemm/README.md), [fp8-block-rows](https://github.com/crit-labs/crit/blob/main/kernels/techniques/projections/fp8-block-rows/README.md) |
| Attention | [paged-kv-attention](https://github.com/crit-labs/crit/blob/main/kernels/techniques/attention/paged-kv-attention/README.md) |
| Recurrence | [recurrent-scans](https://github.com/crit-labs/crit/blob/main/kernels/techniques/recurrence/recurrent-scans/README.md) |
| Experts | [grouped-experts](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/grouped-experts/README.md), [int-block-experts](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/int-block-experts/README.md), [topk-routing](https://github.com/crit-labs/crit/blob/main/kernels/techniques/experts/topk-routing/README.md) |
| Norms | [fused-norms](https://github.com/crit-labs/crit/blob/main/kernels/techniques/norms/fused-norms/README.md), [row-ops](https://github.com/crit-labs/crit/blob/main/kernels/techniques/norms/row-ops/README.md) |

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
| [qwen4-exp-model](https://github.com/crit-labs/crit/blob/main/models/cache/qwen4-exp-model/README.md) | Qwen4-Exp (Qwen3.8-Flash-Next) |
| [deepseek-v3-model](https://github.com/crit-labs/crit/blob/main/models/cache/deepseek-v3-model/README.md) | DeepSeek V3 |
| [gemma4-model](https://github.com/crit-labs/crit/blob/main/models/cache/gemma4-model/README.md) | Gemma 4 |
| [inkling2-loop-model](https://github.com/crit-labs/crit/blob/main/models/cache/inkling2-loop-model/README.md) | Inkling 2 loop |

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

`crit serve` loads a sealed candidate, keeps it resident and answers OpenAI-compatible
chat requests, including streaming, tool calls, stop strings and structured output. The same engine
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
engine in minutes, `crit plugins` checks and tests an engine's plugins, `crit serve` serves an engine,
`crit pull` installs a crit-hub engine, `crit bench` and `crit hub report` measure it on your machine and add the
result to its card, and `crit kernels` and `crit inference` reach the other parts. Records are written only
through it, so each plan, candidate, Eval and seal is checked as it is recorded.

</details>

---

<details>
<summary><strong>🧩 MCP</strong> → <a href="mcp/README.md">Full guide</a></summary>

<br />

`crit mcp` offers `crit`'s command line to an agent as [MCP](https://modelcontextprotocol.io) tools, so an agent whose
harness speaks MCP (Claude Code, Codex, Cline and most others) drives a run through typed tools instead of shell
commands, and waits on builds and Eval through jobs the server owns.

```bash
claude mcp add crit -- crit mcp --root /path/to/runs
```

| Tool | What it does |
| --- | --- |
| `crit_run_*` | A run's records: next, create, plan, candidate, build, package, eval, serve, seal, ... |
| `crit_eval_*` | crit Eval: probe, prepare, reference, run, status, kernels, workbench, ab, ... |
| `crit_kernels_*` | List, build and sweep crit's kernels; scaffold a workbench |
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
| macOS | Not yet tested. Current CI covers Windows and Linux. |
| AMD and Apple GPUs | No bundled ROCm or Metal backend. The current GPU backend uses CUDA. |
| Model formats | Hugging Face safetensors, PyTorch state dicts (`.bin`, `.pt`) and Optimum ONNX exports, unquantized or [quantized](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#other-weight-formats-and-quantization-schemes) as FP8, NVFP4, compressed-tensors int, AWQ, GPTQ, MLX, bitsandbytes or MatMulNBits, and [GGUF](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#gguf-models), a lone `.gguf` included: its config, tokenizer and chat template are derived from its metadata for the `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`, `deepseek4` and `qwen4exp` architectures (the config by the rules crit Eval gives Core) and byte-level BPE tokenizers (others need the base model's files beside it), and Eval's reference reads those architectures. A new format is one `ModelFormat` in `crit_core.model`. Core's C++ model library reads safetensors only; engines read a GGUF's tensors through `crit_core.model`'s offsets. |

</details>

---

## Documentation

| To… | Read |
| --- | --- |
| Build and compare engines | [Building engines](https://github.com/crit-labs/crit/blob/main/docs/BUILDING_ENGINES.md) · [Agent instructions](https://github.com/crit-labs/crit/blob/main/AGENTS.md) · [Run records](https://github.com/crit-labs/crit/blob/main/docs/RUN_RECORDS.md) |
| Integrate the native runtime | [Core](https://github.com/crit-labs/crit/blob/main/inference/core/README.md) · [Contracts](https://github.com/crit-labs/crit/blob/main/inference/core/contracts/README.md) · [Plugin engine walkthrough](https://github.com/crit-labs/crit/blob/main/inference/starters/plugin-engine/README.md) |
| Choose or adapt a technique | [Inference](https://github.com/crit-labs/crit/blob/main/inference/README.md) |
| Build an engine from plugins and measure each one | [Plugins](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md) · [Smoke tests](https://github.com/crit-labs/crit/blob/main/smoke/README.md) |
| Take or build a model plugin | [Models](https://github.com/crit-labs/crit/blob/main/models/README.md) · [Build a new one](https://github.com/crit-labs/crit/blob/main/models/core/model-template/README.md#a-new-model-plugin) |
| Find and adapt kernels | [Kernels](https://github.com/crit-labs/crit/blob/main/kernels/README.md) |
| Compare speed, quality and speculative output | [Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md) |
| Serve an engine through the OpenAI, Anthropic or `/api/chat` API | [API](https://github.com/crit-labs/crit/blob/main/api/README.md) · [Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md) · [Core's resident adapter](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#cores-resident-adapter) |
| Find a `crit` command | [CLI](https://github.com/crit-labs/crit/blob/main/cli/README.md) |
| Change `crit` or run its tests | [What belongs in crit](https://github.com/crit-labs/crit/blob/main/docs/CONTRIBUTION_CRITERIA.md) · [Contributing](https://github.com/crit-labs/crit/blob/main/docs/CONTRIBUTING.md) · [Licensing](https://github.com/crit-labs/crit/blob/main/docs/LICENSES.md) |
| See release history | [Changelog](https://github.com/crit-labs/crit/blob/main/CHANGELOG.md) |
