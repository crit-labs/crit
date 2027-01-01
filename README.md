<!-- mcp-name: io.github.crit-labs/crit (the MCP Registry reads this line: mcp/server.json) -->
<div align="center">

<h1 align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/logo.png" width="88" alt="crit logo" /><br />
  crit
</h1>



### Own your inference engine.

<p align="center">
  <a href="https://github.com/crit-labs/crit#documentation"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-docs.svg" alt="Docs" height="34" /></a>
  <a href="https://github.com/crit-labs/crit#case-studies"><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/button-case-studies.svg" alt="Case studies" height="34" /></a>
  <a href="https://crit-hub.dev"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-website.svg" alt="Website" height="34" /></a>
  <a href="https://github.com/crit-labs/crit/releases"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-releases.svg" alt="Releases" height="34" /></a>
  <a href="https://github.com/crit-labs/crit/blob/main/LICENSE"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-license.svg" alt="License" height="34" /></a>
</p>


</div>

---

<br>

## Summary

**`crit` is an agentic toolkit for building an inference engine for your model, on your GPU.**

- **You decide what good enough means.** Set how far it may drift from the checkpoint you picked. A build that goes
  further doesn't qualify. [How quality works](#quality).
- **You decide what changes.** Its parts are pinned, so it stays as it is until you change it.
- **You keep improving it.** Have your agent tune it, fix it or add your next model.

> [!IMPORTANT]
> In one case study, Claude Opus built an engine for Qwen4-35B-A3B from scratch in 3 hours and 40 minutes. It reaches
> 568 tok/s on an RTX 5090, [2.4x llama.cpp](#llama-cpp) on the same checkpoint.

---

## Quick start

Give one of these prompts to your coding agent:
```bash
Use github.com/crit-labs/crit to build an optimized inference engine for <huggingface_url>.
```

```bash
Use github.com/crit-labs/crit to build <huggingface_url> onto my crit engine <engine>.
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

<a id="one-engine-many-models"></a>**All your engines in one runtime 🔀** 
> Every bespoke engine you build would normally be one more server to run. In `crit` each model is a route with its own
> plugins, tuning and settings: `crit serve` runs them all behind one address and loads the one a request names.
> [How routing works](https://github.com/crit-labs/crit/blob/main/docs/ROUTES.md).

**New models don't break the old ones 🧱** 
> In a shared codebase, a change made for one model can slow down or break another. In `crit` every model keeps the exact
> plugins and settings it was measured with, and `crit` refuses to add a model that would change any of them. Only
> `crit`'s own runtime and kernel templates are shared.

**Quality on your terms 🎯** 
> Speed usually costs some quality. In `crit` you set how much before the build starts, and every engine is measured
> against your limit before it's certified. [How quality works](#quality).

**Physics-based evaluation suite 🔬** 
> A benchmark score alone doesn't tell
> you what's still left on the table. `crit` measures your hardware's limits and shows
> how close your engine gets, with quality and correctness checks along the way.

---

<a id="quality"></a>
## Quality

Speed usually costs some quality. You set how much, your agent spends it on speed, and
[`crit-eval`](https://github.com/crit-labs/crit-eval) holds the engine to your limits.

**You make two choices:**

| | Default | Stricter |
| --- | --- | --- |
| 🎯 **How far may it drift?** | `speed`: only keeps out a broken engine | `preserve`: stays close to the checkpoint |
| 🧮 **How exact must it be?** | `relaxed`: the same request gives the same output | `strict`: a token gets the same bits, whether it was read or written |

**To change them, add a line to your prompt:**

```bash
Use quality mode preserve and exactness strict.
```

---

<details>
<summary><strong>🎯 Speed or preserve</strong> → <a href="docs/RUN_RECORDS.md#quality-modes">Full guide</a></summary>

<br />

| Up to | `speed` | `preserve` | What it tells you |
| --- | ---: | ---: | --- |
| **Perplexity ratio** | 1.4 | 1.05 | How much less likely the engine finds the right reply. 1.0 is the checkpoint itself |
| **Mean KL** | 0.4 | 0.05 | How far its predictions are from the checkpoint's on average. 0 is identical |
| **p99 KL** | 4.0 | 0.5 | The value 99% of tokens stay under. Catches rare big misses |

| | `speed` | `preserve` |
| --- | --- | --- |
| **Pick it when** | Speed matters most, as with agents that send long prompts | Answers must stay close to the checkpoint |
| **A build starts with** | 4-bit and 8-bit wherever the checkpoint allows it | Weights, KV cache and draft layers as stored |

> [!NOTE]
> **`speed` is loose on purpose.** 4-bit rounding alone can give large KL values, so for checkpoints that declare
> quantized activations, `speed` raises a limit to twice what the format itself costs when that is higher.
> `preserve` and your own limits are never raised.

</details>

---

<details>
<summary><strong>🧮 Relaxed or strict</strong> → <a href="docs/PLUGINS.md#exactness">Full guide</a></summary>

<br />

An engine reads a prompt many tokens at once and writes a reply step by step. The fastest way to do each rounds a
little differently.

| | `relaxed` | `strict` |
| --- | --- | --- |
| Same request, same output | ✅ | ✅ |
| Catches a stale cache, race or wrong prefix | ✅ | ✅ |
| Same bits, whether a token was read or written | ❌ | ✅ |
| Fastest ways to read a prompt | ✅ | ❌ |

**What it was worth on an earlier [Muse Glimmer](#muse-glimmer) engine:**

| | `strict` | `relaxed` |
| --- | ---: | ---: |
| First token of a 200,000-token prompt | 94 s | **57 s** |
| Prefill | baseline | **+40%** |

</details>

---

<details>
<summary><strong>🎚️ Set your own limits</strong></summary>

<br />

Give your agent a number for any of the three measures:

```bash
Use github.com/crit-labs/crit to build an optimized inference engine for <huggingface_url>.
Quality budget: perplexity ratio up to 1.1, mean KL up to 0.1, p99 KL up to 1.0.
```

| Your limits are | |
| --- | --- |
| 🔒 **Frozen with the run** | Changing them takes your approval, and the run records who gave it |
| 🔁 **Yours to change** | Start with `strict`, see what it costs, then relax it for the next candidates |
| ⚙️ **Saved as your default** | Set the mode with `quality_mode` in `settings.toml` |

</details>

---

<details>
<summary><strong>🛡️ How it is checked</strong> → <a href="https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#quality">Full guide</a></summary>

<br />

| Check | What it catches |
| --- | --- |
| **Prompts and replies are scored separately** | A good average that hides a bad path |
| **Scores come from the server you use** | An engine that is only good in the test |
| **Fresh speed prompts for each run** | Tuning for the benchmark |
| **Repeats, prompt cache and earlier requests** | Answers that change when they shouldn't |
| **Sampling** | Replies that don't follow the model's distribution |
| **Finding facts across the whole context** | An engine that loses track of long prompts |

> [!NOTE]
> This shows how close the engine is to the checkpoint you picked, not how good the model is. What a quantized
> checkpoint already lost doesn't show up.

</details>

---

## Case Studies

> [!NOTE]
> Each engine was built on its own, and all of them run together in one [showcase engine](#showcase-engine). The Qwen4 case
> study also tells how an earlier Qwen4 engine was added to an earlier Muse Glimmer engine. On
> [`crit-hub`](https://github.com/crit-labs/crit-hub/tree/main/engines/crit-labs) so far: an earlier build of
> Qwen3.8-Flash-Next.
> [More case studies](https://github.com/crit-labs/crit/blob/main/docs/CASE_STUDIES.md): Inkling-2-Mini, Qwen3.8-27B and
> Nemotron-Labs Dory 2.0, which are in the showcase engine too, and Nemotron 3.5 Super VL, which isn't.

We gave `Claude Opus` a target LLM along with the `crit` repository and let it cook autonomously.

| Question | What we measured on one RTX 5090 |
| --- | --- |
| **Is it fast?** | Qwen4-35B-A3B: 568.4 tok/s sampled decode, 24,206 tok/s prefill and an 85 ms first token, with 200,000 tokens of context |
| **Faster than llama.cpp?** | 2.4x its decode speed on the same checkpoint. Both stay within the drift budget, llama.cpp slightly closer to the checkpoint |
| **How long does a build take?** | Muse Glimmer 1.5 30B: 3h 28m from start to stop, Qwen4-35B-A3B 3h 40m, their prices not recorded. An earlier Muse Glimmer build, from 19 December 2026, took 8h 12m and $29 at API list prices |
| **Does quality hold?** | Muse Glimmer's replies stay within 0.7% of its checkpoint's perplexity. You choose [how much quality speed may cost](#quality), and Eval checks it before it certifies an engine |
| **Does it work for a new architecture?** | NemoChonk-Nano-95B-A7B, which crit had never seen and transformers has no code for: the agent ported it and built an engine in 4h 23m, 85.5 tok/s sampled decode |
| **What if the model is larger than VRAM?** | Qwen3.8-Flash-Next, a 117 GB checkpoint on a 32 GB GPU: 120.6 tok/s sampled decode |

> [!CAUTION]
> These engines were built with a limited candidate budget and a limited time budget. They show what crit reaches on
> a budget and where each one stops, with the gaps Eval reports next to every score. Give a run more candidates and
> more time and its engine gets better.

---

<a id="muse-glimmer"></a>
<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/meta.svg" width="16" height="16" alt="Meta" /> <strong>[Muse Glimmer architecture] A bespoke engine for a dense model</strong></summary>

<br />

**Goal:** Build a complete engine for a dense checkpoint and its published companion drafter.
**Limit:** A candidate budget of three; quality mode `speed` with exactness `relaxed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

3h 28m</strong>

Run time
    </td>
    <td align="center" width="16%">
      <strong>

325.5 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

10,803 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

168 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+0.7%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.23</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

The engine runs Muse Glimmer 1.5 30B on one 32 GB RTX 5090 with 200,000 tokens of context, from Meta's NVFP4 checkpoint: a
dense 52-layer decoder of sliding-window and global (NoPE) attention layers with gated attention. Meta's DFlash 2
companion drafter drafts a block of 15 tokens a pass and the target verifies them, 5.5 tokens a round sampled. Every
matrix reads prompts in NVFP4, the KV cache and the prompts' queries are INT8, and four kernels run on tables swept for
this model's shapes. It was built with crit 0.36.0 and fixes made since.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-glimmer-relaxed.svg" width="720" alt="Muse Glimmer 1.5 30B: sampled decode and prefill of each Eval-measured candidate: decode 316.7 and 325.5 tok/s, prefill 10,082 and 10,803" />
</p>

| Candidate | What changed | Sampled decode | Prefill | TTFT | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | The proof of concept | | | | serve check |
| 2 | The plugin round | 316.7 | 10,082 | 173 ms | small |
| 3 | INT8 prompt queries, the decode window's kernel tuned | 325.5 | 10,803 | 168 ms | certified, all gates pass |

**Against the earlier engine.** On 19 December 2026 an earlier crit built another engine for this model, whose certified Eval
read 376.1 tok/s. Run side by side, the new engine is the faster one:

| How it was measured | This engine | Earlier engine |
| --- | ---: | ---: |
| Each engine's certified Eval: one sampled reply to each of six speed cases, on the `crit` of its time | 325.5 tok/s | 376.1 tok/s |
| Side by side on one `crit`: loaded by turns for 12 rounds, 240 sampled replies an engine to ten held-out prompts | **361.4 tok/s** | 325.6 tok/s |

Side by side it is 11% faster (95% interval 5% to 17%), and ahead in 11 of the 12 rounds. How many drafts a single
sampled reply accepts varies widely, so one reply a case can favor either engine. The side-by-side run covers neither
the six speed cases nor long contexts.

- **What shaped it:** 15 drafts a pass decode about 30% faster than 7. INT8 prompt queries read a 190,000-token prompt at
  4,841 tok/s instead of 4,021. In an ablation, 16-bit activations in decode cost 22.5% of its speed.
- **The earlier build (19 December 2026):** 8h 12m, eight budgeted candidates and $29 at API list prices. It started under exactness
  `strict`; going to `relaxed` added 40% to its prefill and took a 200,000-token prompt's first token from 94 to 57 s.
- **This run:** 3h 28m from its creation to its stop; the price was not recorded. Open track: the drafter is a
  companion, not the checkpoint's own draft layers.

Measured with `crit-eval` (the development version after `crit-eval-v0.10.6`) at 200,000 tokens of context. Decode is
sampled at the model's own settings (temperature 1.0, top_p 0.95, top_k 64), the geometric mean over Eval's speed cases.

- **By case:** math 763 tok/s, tool calls 357, code 291, long agent turns 275, chat 266, long summaries 206; chat and code
  prompts reach their first token in 54 ms, a long agent prompt in 1.3 s, and a follow-up turn served from the prompt
  cache in 62 ms
- **Long context:** 184 tok/s decode at 32K and 149 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first
  token in 43 s; held-out prompts in other languages and code decode at 395 tok/s
- **Quality:** the worst path (a 32,768-token text's prompt rows) uses 75% of the drift budget
- **Concurrency:** 320 tok/s with one client, 432 with two, 537 with four, every reply equal to the serial one
- **What is left:** a model pass takes 16.8 ms against a 9.8 ms floor, prefill runs at 29% of its compute ceiling, and its
  first token after a 200,000-token prompt takes 43 s

</details>

---

<a id="qwen4"></a>
<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/qwen.svg" width="16" height="16" alt="Qwen" /> <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/meta.svg" width="16" height="16" alt="Meta" /> <strong>[Qwen architecture] MoE added to the Muse Glimmer engine, then built from scratch</strong></summary>

<br />

**Goal:** Add a second model to an engine you already have; later, build the same model's engine from scratch on a newer crit.
**Limit:** Candidate budgets of five and three; quality mode `speed` with exactness `relaxed`; the same RTX 5090.

These are two engines. The one from scratch is in the [showcase engine](#showcase-engine) today.

| | Built from scratch | Added to the Muse Glimmer engine |
| --- | ---: | ---: |
| Built | 31 December 2026, crit 0.36.0 | 21 December 2026, crit 0.33.0 |
| **Sampled decode** | **568.4 tok/s** | 466.4 tok/s |
| **Prefill** | **24,206 tok/s** | 12,426 tok/s |
| TTFT | 85 ms | 133 ms |
| Held-out decode | 433.9 tok/s | 328.7 tok/s |
| Decode at 32K / 200,000 tokens | 552 / 516 tok/s | 458 / 426 tok/s |
| First token of a 200,000-token prompt | 10.7 s | 17.5 s |
| One / two / four clients | 473 / 676 / 806 tok/s | 342 / 485 / 523 tok/s |
| Drift budget used | 62% | 63% |
| Run time | 3h 40m | 4h 57m, plus a 40-minute final tuning pass |
| Price at API list prices | not recorded | $20.64, without the final pass |

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-qwen4-speed.svg" width="720" alt="Qwen4-35B-A3B: sampled decode and prefill of two engines: added to the Muse Glimmer engine 466.4 and 12,426 tok/s, built from scratch 568.4 and 24,206 tok/s" />
</p>

Each column is that engine's certified Eval, on the `crit` and `crit-eval` of its time (`crit-eval-v0.10.3`, and the
development version after `crit-eval-v0.10.6`), at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95, top_k 20), the geometric mean over Eval's speed cases. The two were not run side
by side.

**Built from scratch**

The engine runs RadixArk's Qwen4-35B-A3B NVFP4 on crit's library plugins: the NVFP4 experts on the device, the other
layers in FP8, the n-gram table in host memory, the checkpoint's MTP layer drafting three tokens a round, and five
kernels on tables swept for this model's shapes.

- **By case:** long agent turns 671 tok/s, tool calls 660, math 642, code 546, long summaries 496, chat 439, at 3.2 tokens a
  round; a chat prompt reaches its first token in 33 ms, a long agent prompt in 0.59 s
- **What was tried:** three drafts a round beat 2, 4 and 5. Holding the other layers in NVFP4 too was slightly faster and
  used 136% of the drift budget, so it was refused.
- **Not measured:** the generality gate, which needs an earlier Eval-measured engine in the run. Every other gate passed.
- **What is left:** decode runs at 93% of the limit Eval prices for this drafter, prefill at 14% of its compute ceiling

**Added to the Muse Glimmer engine (21 December 2026)**

An [engine of routes](docs/ROUTES.md) is one engine folder that serves several models: each
route pins its own plugin versions, kernel tables and decisions over a shared pool of plugin files, and requests go
to the route of the model they name. The agent started from `crit-labs/dflash2-relaxed-prompt-rows`, the earlier Muse
Glimmer engine, and built RadixArk's Qwen4-35B-A3B NVFP4 onto it with `crit run create --onto`: the
run's first candidate was Glimmer's route (its plugins, options, tables and decisions) with the model plugin swapped
for Qwen4's. Twelve candidates later the first qualifying one joined the engine as its second route (`crit engine add
--run`), 266 files, while Glimmer's route kept its bytes and its measurements; candidate 14, the same engine with 8-bit
KV pages (below), replaced it in the release check. The run used crit 0.33.0 before its release and `crit-eval-v0.10.3`.

- **What carried it from Glimmer:** the split-KV attention reader, FP8 prompt rows, fused norms, the race draw in
  sampling and the device placement came with the route and stayed. The run added what Qwen4 needs: its experts,
  router, recurrence and MTP drafter (drafting alone +75% decode), kernel tables swept on Qwen4's shapes, draft widths
  chosen by rate over 2 to 5 (3.89 tokens a round) and INT8 prompt attention.
- **What it cost:** 4.96 hours, $20.64 at API list prices and 12 candidates.
- **KV pages:** the run's first qualifying candidate (12) served 16-bit KV pages. The release check built candidate 14
  from it with `fp8:row` pages, the recurrence at its default and 64 sparse partitions: crit smoke passed 12 of 12, and
  its certified Eval measured sampled decode 6.3% below candidate 12's 498.0 tok/s, prefill +0.9%, TTFT and long-context
  decode within the noise and held-out decode +4.0%, with 63% of the drift budget used against 79%. It took about 40
  minutes of GPU time, outside the run's hours above.

**Feeding improvements back.** A later route often improves a plugin that an older route shares, so each model you add can
make the others better. `crit engine status` lists such offers and `crit engine upgrade` tries one, but only a version that
passes Eval as that route's own candidate can replace the old one. Between these two earlier engines, Qwen4's drafting
plugin fitted Muse Glimmer and passed every gate, but it was slightly slower there (367 against 376 tok/s), so Glimmer kept
its own ([feeding an improvement back](docs/ROUTES.md#feeding-an-improvement-back)).

</details>

---

<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/qwen.svg" width="16" height="16" alt="Qwen" /> <strong>[Qwen architecture] MoE larger than VRAM</strong></summary>

<br />

**Goal:** Serve a mixture-of-experts checkpoint almost four times larger than the GPU's memory, as fast as the run gets.
**Limit:** Three runs with candidate budgets of five, three and one; quality mode `speed` with the [exactness setting](docs/PLUGINS.md#exactness) `relaxed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

21h 21m</strong>

Development time, three runs
    </td>
    <td align="center" width="16%">
      <strong>

120.6 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

2,207 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

1.24 s</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+5.2%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.19</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

`expert-cache-keep6-mtp3` runs Qwen3.8-Flash-Next on one 32 GB RTX 5090 with 200,000 tokens of context, in quality
mode `speed` with exactness `relaxed`, from NVIDIA's 117 GB FP4-Local checkpoint (512 NVFP4 routed experts, 10 a
token; MXFP8 attention and gated-delta projections; an n-gram table; an MTP layer). Every plugin, `qwen4-exp-model`
included, is an unchanged copy of crit's library. The 70 GB of routed experts live in host memory behind an elastic
device cache of about 9,400 experts (`expert-offload`), misses copied over PCIe; each token keeps 6 of its router's 10
routes; prompts run in 2,048-token chunks; the MTP layer drafts up to three tokens a round.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-qwen-flash-next.svg" width="720" alt="Qwen3.8-Flash-Next: sampled decode and prefill of each Eval-measured engine: decode 127.3, 80.6, 91.7 and 120.6 tok/s, prefill 1,336, 1,536, 2,215 and 2,207" />
</p>

| Engine | What changed | Sampled decode | Prefill | Quality budget | Eval |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | The first run's engine: 7 of 10 routes, 3 MTP drafts a round | 127.3 | 1,336 | 36% | certified |
| 2 | Rebuilt from a newer library, without the drafter | 80.6 | 1,536 | 30% | small |
| 3 | 6 of 10 routes, 2,048-token prompt chunks, misses replace the expert least likely to return | 91.7 | 2,215 | 61% | certified |
| 4 | The drafter again, weighed by the rounds it serves | 120.6 | 2,207 | 61% | certified |

- **What shaped it:** the PCIe link. The experts don't fit the device, and every one that is missing is copied over the
  link in about 105 us (the CPU tier took 297). What paid cut that traffic: fewer routes a token, draft width 3 instead
  of 4, and longer prompt chunks, which serve more tokens with each sweep of a layer's experts and took a 200,000-token
  prompt's first token from 113 s to 64 s.
- **What went wrong on the way:** the second run dropped the drafter, because it measured slower. The cause was a new
  default in crit: it timed drafting while the engine loaded, on repeated tokens, where a drafting round looked four
  times as dear as a plain one. Served text costs two, so the engine had stopped drafting for nothing. crit now weighs
  drafting by the rounds it serves. In an ablation on Eval's speed cases that gives 136.7 tok/s, against 137.8 with
  drafting always on and 92.5 without the drafter.
- **Against engine 1:** decode is about as fast. The certified Evals, on different versions, give 120.6 tok/s against
  127.3; side by side on one crit, on Eval's speed prompts, engine 4 averaged 114 and engine 1 110. Engine 4 reads
  prompts 65% faster and spends more of the quality budget for it.
- **The runs:** 6h 55m, 12h 12m and 2h 14m from start to stop, the last one restarted once.
  Closed track: the mode's budget, one engine load, the checkpoint's own drafter.

Measured with `crit-eval` (engine 1 with `crit-eval-v0.10.0`, the others with `crit-eval-v0.10.6`) at 200,000 tokens
of context. Decode is sampled at the model's own settings (temperature 1.0, top_p 0.95, top_k 20), the geometric mean
over Eval's speed cases.

- **By case:** chat 145 tok/s, math 125, code 123, long agent turns 118, tool calls 112, long summaries 105; a chat prompt reaches its first token in 0.51 s, and a follow-up turn served from the prompt cache in 0.32 and 0.71 s
- **Long context:** 109 tok/s decode at 32K and 76 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 64 s; held-out prompts in other languages and code decode at 92 tok/s
- **Quality:** the worst path (a 32,768-token text's prompt rows) uses 61% of the drift budget
- **Concurrency:** 77 tok/s with one client, 74 tok/s with two, 66 tok/s with four: every client's rows add expert misses over the same link, and drafting adds more. Without the drafter four clients got 82 tok/s
- **What is left:** decode runs at 30% of the ceiling Eval prices for this drafter. A PCIe 5.0 x16 slot would double the link rate every figure here is bound by; a prompt of a few hundred tokens is bound by its distinct missed experts (213 tokens take 0.71 s)

</details>

---

<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/mistral.svg" width="16" height="16" alt="Mistral" /> <strong>[NemoChonk architecture] Wide-stream DeltaProduct MoE larger than VRAM, a holdout</strong></summary>

<br />

**Goal:** Build an engine for an architecture crit had never seen, a holdout, from crit and crit-eval alone.
**Limit:** A fixed candidate budget of five, crit's own defaults for every term but the quality mode.

These are the figures of that first build, on 17 December 2026. The [showcase engine](#showcase-engine) runs a later rebuild
at 119.4 tok/s: that work also fixed `crit` for this model, so its numbers no longer show what `crit` does on a model it
has never seen.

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
`nemochonk`, so no candidate could be certified and candidate 5 is sealed `built`. `crit-eval` can score such a model
since 0.10.3, by running the modeling code its checkpoint ships; this engine was not measured again. Its decode comes from crit Eval's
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

<a id="showcase-engine"></a>
<details>
<summary><strong>📋 [Multiple architectures] All your models behind one address</strong></summary>

<br />

One `crit` engine that serves seven models, each through a **route** of its own. A route is a single engine joined
unchanged, with its own plugins, kernel tuning and settings.

| Route | What makes it different | Sampled decode | Prefill |
| --- | --- | ---: | ---: |
| `qwen4-35b-a3b@NVFP4` (default) | MoE in VRAM, its own MTP layer drafting three tokens a round | 568.4 tok/s | 24,206 tok/s |
| `muse-glimmer-1.5-30b@NVFP4` | Dense, with a companion drafter that drafts 15 tokens a pass | 325.5 tok/s | 10,803 tok/s |
| `qwen3.8-27b@NVFP4` | Dense, with a block drafter that drafts 7 tokens a pass | 263.8 tok/s | 8,812 tok/s |
| `inkling-2-mini@NVFP4` | Looped MoE in VRAM that runs its middle layers three times, four drafts a round | 260.1 tok/s | 8,207 tok/s |
| `nemotron-labs-dory2.0-4b@BF16` | A looped model that drafts for itself with one loop instead of four | 211.9 tok/s | 17,435 tok/s |
| `qwen3.8-flash-next@FP4-Local` | MoE larger than VRAM, its experts in host memory behind a device cache | 120.6 tok/s | 2,207 tok/s |
| `nemochonk-nano-95b-a7b-preview@NVFP4` | MoE larger than VRAM, its own MTP layer drafting up to two tokens a round | 119.4 tok/s | 2,190 tok/s |

The figures are each engine's own certified Eval, measured with the `crit` and `crit-eval` of its time.

**How it works**

- **One address, the model picks the route.** A request that names another model finishes the running requests, unloads
  the engine and loads the other one. One model is loaded at a time.
- **A switch takes seconds, a first load longer.** From Qwen4 to Muse Glimmer it took 14 s. A route's first load on a new
  `crit` took 22 to 35 s for three others. The first load of a route larger than VRAM also packs its experts for the host, which took NemoChonk 3 minutes and Flash-Next 5.
- **Shared where it is the same.** A file that several routes use unchanged is stored once: the seven routes use
  2,038 plugin, tuning and settings files, stored as 578. That is 10 MB, plus 411 MB of compiled kernels. The checkpoints
  are separate and stay where they were downloaded.
- **No route changes another.** Every route pins its own versions, and `crit` refuses to add one that would change a byte
  of the others.

**Build it from the single engines**

`crit pull` installs an engine from `crit-hub` with its checkpoint, and `crit engine add` makes it a route. An engine you
built yourself joins from its run. The Qwen3.8-Flash-Next on `crit-hub` is an earlier build than the one in the showcase
engine:

```sh
crit pull crit-labs/expert-cache-keep7-mtp3                             # Qwen3.8-Flash-Next
crit engine add you/showcase --from crit-labs/expert-cache-keep7-mtp3
crit engine add you/showcase --workspace RUNS --run RUN                 # an engine you built
crit engine show you/showcase
crit serve --engine you/showcase
```

Either way the route keeps the digest the engine had, so joining changes nothing in it.
[How routing works](https://github.com/crit-labs/crit/blob/main/docs/ROUTES.md) has the rest.

</details>

---

<a id="llama-cpp"></a>
<details>
<summary><strong>📋 llama.cpp comparison</strong></summary>

<br />

**Goal:** Measure the Qwen4-35B-A3B engine built from scratch in [its case study](#qwen4) against llama.cpp on the same checkpoint and GPU.
**Limit:** One Eval run each, on different days; llama.cpp at its best setting from a tuning sweep.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

2.4x</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

3.2x</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

4.3x</strong>

Faster first token
    </td>
    <td align="center" width="16%">
      <strong>

2.8x</strong>

Decode at 200K
    </td>
    <td align="center" width="16%">
      <strong>

-36%</strong>

Energy a token
    </td>
    <td align="center" width="16%">
      <strong>

62% vs 58%</strong>

Drift budget used
    </td>
  </tr>
</table>
</div>

<br />

Both engines served Qwen4-35B-A3B from the same files (revision `b5e5f103`) on the same RTX 5090, with 200,000 tokens of
context, quality mode `speed` and exactness `relaxed`. llama.cpp was upstream `9f3bd2c` (CUDA 13.1, sm_120a) on a
GGUF from `convert_hf_to_gguf.py --outtype q8_0`, the closest GGUF to the NVFP4 engine: the routed experts stay NVFP4
bit for bit, the rest, the MTP layer included, is Q8_0, with a q8_0 KV cache and flash attention. Its tuning sweep
picked a 2,048-token ubatch and MTP drafts of 2.
llama.cpp was ready in 12 minutes; the crit engine took 3 hours and 40 minutes.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-crit-vs-llamacpp.svg" width="720" alt="Decode of crit and llama.cpp on the same Qwen4-35B-A3B NVFP4 checkpoint and RTX 5090: 568 against 233 tok/s, at 32K context 552 against 212, at 200K 516 against 184" />
</p>

| KPI | crit | llama.cpp + MTP (2) | crit vs llama.cpp |
| --- | ---: | ---: | --- |
| Sampled decode | 568.4 tok/s | 232.8 tok/s | 2.4x |
| Prefill | 24,206 tok/s | 7,587 tok/s | 3.2x |
| TTFT, geometric mean | 85 ms | 370 ms | 4.3x lower |
| TTFT, chat (98 tokens) | 33 ms | 213 ms | 6.4x lower |
| Decode at 32K / 200K (sampled) | 552 / 516 tok/s | 212 / 184 tok/s | 2.6x / 2.8x |
| TTFT at 200K | 10.7 s | 24.5 s | 2.3x lower |
| Held-out prompts (sampled) | 434 tok/s | 164 tok/s | 2.6x |
| Energy per output token (sampled) | 0.57 J | 0.88 J | 36% less |
| Build time | 3h 40m | 12 min | |

- **Decode:** crit's MTP layer drafts three tokens a round, 3.2 tokens a round with the model's own; llama.cpp drafts two and
  accepts 57% to 85% of them.
- **First token:** llama.cpp spends about 180 ms of fixed time on a request; crit reaches a 98-token chat prompt's first
  token in 33 ms from prompt chunks captured as CUDA graphs. Longer prompts: 20,507 against 6,047 tok/s on a 1.9K-token
  tool call, 24,437 against 8,596 on the 14K-token agent prompt.
- **Quality:** llama.cpp is slightly closer to the checkpoint and uses 58% of the drift budget, crit 62%. On replies the
  gap is wider: a mean KL divergence of 0.024 against 0.072. llama.cpp's non-expert weights are Q8_0, where crit
  runs lower precision. llama.cpp's scores come from a small libllama program at the server's settings (llama-server has
  no fixed-text score call): development evidence, not a certified gate.
- **Two separate runs:** the crit run came 22 days later, and the GPU's memory bandwidth measured 7% higher that day
  (1,488 against 1,393 GB/s). llama.cpp's Eval also predates `crit-eval` 0.10.6, when WSL's clock could make speeds read 3
  to 6% low; whether it did that day is not known. Both may account for a small part of the lead. Each run also draws its
  own held-out prompts.
- **Not measured for llama.cpp:** concurrency and the lower-context gate (one server slot), and follow-up turns (its prompt
  cache is off so every request times a full prefill).

Measured with `crit-eval-v0.10.0` (llama.cpp) and the development version after `crit-eval-v0.10.6` (crit), whose results compare within one exactness
setting. Decode is sampled at the model's own settings (temperature 1.0, top_p 0.95, top_k 20), the geometric mean over
Eval's speed cases.

</details>

---

<details>
<summary><strong>📋 Dev box details</strong></summary>

<br />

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

A finished engine can take on more models later, each built the same way: [routes](https://github.com/crit-labs/crit/blob/main/docs/ROUTES.md).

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
| [dory2-model](https://github.com/crit-labs/crit/blob/main/models/cache/dory2-model/README.md) | Nemotron-Labs Dory 2.0 (looped) |
| [muse-glimmer-model](https://github.com/crit-labs/crit/blob/main/models/cache/muse-glimmer-model/README.md) | Muse Glimmer (Muse Glimmer 1.5 30B) |
| [nemotron-h-model](https://github.com/crit-labs/crit/blob/main/models/cache/nemotron-h-model/README.md) | Nemotron-H (Nemotron 3.5 Super VL, its text path) |
| [nemochonk-model](https://github.com/crit-labs/crit/blob/main/models/cache/nemochonk-model/README.md) | NemoChonk (NemoChonk-Nano-95B-A7B) |
| [glm5-next-model](https://github.com/crit-labs/crit/blob/main/models/cache/glm5-next-model/README.md) | GLM-5 Next (GLM-5.3-Flash) |
| [hy4-flash-model](https://github.com/crit-labs/crit/blob/main/models/cache/hy4-flash-model/README.md) | Hy4.1-flash (its text path) |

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
[several models](https://github.com/crit-labs/crit/blob/main/docs/ROUTES.md) picks the route by the request's `model`. The same engine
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
An installed engine is an engine of routes like your own, so it can [take on more models](https://github.com/crit-labs/crit/blob/main/docs/ROUTES.md#combining-engines).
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
- [Improving an engine](https://github.com/crit-labs/crit/blob/main/docs/IMPROVING_ENGINES.md): measure the engine you have, port a technique, keep it only if it helps.
- [The technique library](https://github.com/crit-labs/crit/blob/main/docs/TECHNIQUES.md): techniques and kernels by what you see in your engine.
- [Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md): how to run an engine and connect a client.
- [Plugins](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md): what an engine is made of.
- [More case studies](https://github.com/crit-labs/crit/blob/main/docs/CASE_STUDIES.md): Qwen3.8-27B, Inkling-2-Mini, Dory 2.0 and Nemotron 3.5 Super VL.
- [Routes](https://github.com/crit-labs/crit/blob/main/docs/ROUTES.md): how one engine serves many models.
- [Changelog](https://github.com/crit-labs/crit/blob/main/CHANGELOG.md): what changed in each release.
